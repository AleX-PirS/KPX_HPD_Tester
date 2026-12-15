"""Offline replay of captured v2.00 semantics using socketpairs only."""
from contextlib import contextmanager
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import socket, time
import numpy as np
import pytest
from test_v063 import WORKING, WorkingMatrix, BenchPeer, fixture
from test_sequence import _SPI
from mgpd_direct.matrix import WIN205_CFG_TRAILER
from mgpd_direct.protocol import SafetyError, ProtocolError
from mgpd_direct.kpx import Controls
from kpx_v063.session import QuickOwner, FULL_COMPAT, FULL_FAST
from kpx_v063.spatial import run_spatial
from calibration_campaign.settings import Settings, Limits, prepare

class CapturedPeer(BenchPeer):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.rearms=0
        self.applies=0
        self.pending=None

    def serve(self):
        try:
            while True:
                h = bytearray()
                while not h.endswith(b'\r\n'):
                    octet = self.ctl.recv(1)
                    if not octet:
                        return
                    h.extend(octet)
                line = bytes(h)
                self.rx.append(line)
                if line == b'STATUS\r\n':
                    self.reply(b'STATUS\nFIRMWARE VERSION: v2.00 2026.07.30 17:30\nDEMO MODE: OFF\nADAPTER BOARD: PRESENT V.01\r\n')
                elif line == b'GET_PINS\r\n':
                    self.reply(f'GET_PINS BP=1 VD=1 VA=1 SS=1 PCB=1 SHTR=0 CTRL={self.ctrl} POL={self.pol}\r\n'.encode())
                elif line in (b'SET_PINS CTRL 0\r\n', b'SET_PINS CTRL 1 F=100 W=5000\r\n'):
                    self.ctrl = int(line.startswith(b'SET_PINS CTRL 1'))
                    self.reply(line)
                elif line in (b'SET_PINS POLARITY 0\r\n',b'SET_PINS POLARITY 1\r\n'):
                    assert self.icr in (0x01550200,0x01550000)
                    self.pol = int(line.split()[-1])
                    self.reply(line)
                elif line.startswith(b'SET_PINS SHUTTER 0 TIME '):
                    assert self.icr == 0x01550200
                    self.shots.append((self.ctrl, bytes(self.kipix)))
                    self.icr = 0x04400200
                    self.reply(line)
                elif line == b'CRW STOP\r\n':
                    self.reply(line)
                elif line.startswith(b'I2C WRITE ADDR 96 SIZE '):
                    self.i2c.append(self.exact(int(line.split()[-1])))
                    if self.fault == 'group_nack' and len(self.i2c[-1]) > 2:
                        self.reply(line[:-2] + b' I2C TRANSFER FAILURE socket read\r\n')
                        continue
                    self.reply(line)
                else:
                    command = _SPI.fullmatch(line)
                    assert command is not None, line
                    direction, op, address, count, hz = command.groups()
                    if direction == b'READ':
                        body = self._read(int(op), int(address))
                        assert len(body) == int(count)
                        self.reply(line+body)
                    else:
                        body = self.exact(int(count))
                        if self._write(int(op), int(address), body) is False:
                            return
                        response = WIN205_CFG_TRAILER+line[4:] if int(op)==120 else line
                        if int(op)==120 and self.fault=='bad_cfg_echo':response=response[:-3]+b'X\r\n'
                        self.reply(response)
        except (BrokenPipeError, ConnectionResetError) as error:
            if not self.fault:
                self.err = error
        except BaseException as error:
            self.err = error
        finally:
            self.ctl.close()
            self.data.close()

    def _read(self,op,addr):
        result=super()._read(op,addr)
        if op==87:self.icr=0x01550000
        return result
    def _write(self,op,addr,body):
        if op==120:
            assert addr==4660 and self.icr==0x17550000 and len(body)==4100 and body[-4:]==WIN205_CFG_TRAILER
            words=[0]*1024
            for row in range(32):
                for bit in range(31,-1,-1):
                    off=4*(row*32+31-bit);v=int.from_bytes(body[off:off+4],'little')
                    for col in range(32):words[row*32+col]|=((v>>col)&1)<<bit
            assert all(words[i]==v for i,v in enumerate(WORKING.words) if i%32<16)
            self.pending=tuple(words);self.cfg.append(body)
            if self.fault!='empty_cfg':self.icr=0x17950000
        elif op==18:
            if addr==0x803c:
                assert body==b"\xa5" and self.icr in (0x01550200,0x01550000)
                self.kipix_writes.append((addr,body[0]))
            else:
                assert 0x8014<=addr<=0x802f;self.kipix[addr-32768]=body[0];self.kipix_writes.append((addr,body[0]))
        elif addr==0:
            w=int.from_bytes(body,'little')
            if w==0x37950000:
                assert self.icr==0x17950000;self.matrix=self.pending;self.applies+=1
            if w==0x01550400:self.rearms+=1
            self.icr={0x01550201:0x07550000,0x01550001:0x07550000,0x07550000:0x07550000,0x07550100:0x07550000,0x17550000:0x17550000,0x37950000:0x0B550000,0x0B550200:0x01550200,0x01550400:0x0B550400,0x44400200:0x05400200}[w]
        else:fixture.SequencePeer._write(self,op,addr,body)

@contextmanager
def replay(tmp_path,fault=''):
    a,b=socket.socketpair();c,d=socket.socketpair()
    peer=CapturedPeer(b,d,fault);thread=Thread(target=peer.serve,daemon=True);thread.start()
    clock=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
    owner=QuickOwner(ipv4='10.3.69.106',working=WorkingMatrix(WORKING,{}),logs=tmp_path/'logs',leases=tmp_path/'state',clock=clock,enable_stock_cfg=True)
    try:
        ctl=fixture.FragmentedControl(a);ctl.family=socket.AF_INET
        with patch('socket.create_connection',side_effect=[ctl,c]) as dial,patch('mgpd_direct.sequence.time',clock):
            owner.connect();yield owner,peer,dial
    finally:
        if owner._thread and not owner.failed:owner.close()
        a.close();c.close();thread.join(3)
        assert not thread.is_alive() and not peer.err,peer.err
        assert b'GOODBYE\r\n' not in peer.rx

@pytest.mark.parametrize('options',[FULL_COMPAT,FULL_FAST])
def test_full_route(tmp_path,options):
    with replay(tmp_path) as (owner,peer,dial):
        owner.apply(Controls(),options)
        assert peer.cfg and peer.applies==len(peer.cfg)
        cfg_count=len(peer.cfg)
        for i in range(3):owner.control_frame()
        assert len(peer.cfg)==cfg_count and peer.rearms==2
        assert peer.icr==0x01550000
        owner.close();assert peer.matrix==WORKING.words and bytes(peer.kipix)==peer.original_kipix
        assert dial.call_count==2
        assert (owner._out/'cfg_echo.jsonl').is_file()

@pytest.mark.parametrize('fault',['bad_cfg_echo','empty_cfg'])
def test_bad_cfg_not_applied(tmp_path,fault):
    with replay(tmp_path,fault) as (owner,peer,dial):
        with pytest.raises((ProtocolError,SafetyError,TimeoutError)):owner.apply(Controls(),FULL_COMPAT)
        assert owner.failed and peer.applies==0 and len(peer.cfg)==1
        assert tuple((tmp_path/'state').glob('*.unverified.json'))


def test_spatial_patterns_and_scientific_point(tmp_path):
    settings=replace(Settings(),enable_pipeline=False,enable_live_gui=False,generate_plots=False)
    with replay(tmp_path) as (owner,peer,dial):
        report=run_spatial(owner,settings,Controls(),FULL_FAST)
        assert report['state']=='complete' and report['analysis']['status']=='functional_match',report
        assert len(report['tests'])==8 and sum(len(x['frames']) for x in report['tests'])==24
        assert report['restored'] and peer.matrix==WORKING.words
        owner.apply(Controls(),FULL_FAST)
        limits=Limits(pixels=((16,0),(17,0)))
        prep=prepare(settings,limits)
        with owner.backend().open(prep,settings,limits) as stand:
            mode=('CMP_D',300); upper=prep['upper']['CMP_D'];pixels=limits.pixels
            for signal,trim,code in [(False,16,575),(True,20,576)]:
                frame=stand.acquire(mode,upper,(trim,trim),code,pixels,signal=signal,amplitude=0 if signal else None,tile=pixels if signal else ())
                assert len(frame.count)==2 and np.any(frame.count>0)
        assert any(s[0] for s in peer.shots)
        assert peer.kipix_writes.count((0x803c,0xa5))==1
        owner.close();assert dial.call_count==2


def test_scientific_comparison_provider_uses_real_direct_adapter(tmp_path):
    from kpx_v063.full_comparison import PhysicalStudy
    from backend_benchmark.timing import Timing
    from backend_benchmark.acquire import profile_check
    from threading import Event
    with replay(tmp_path) as (owner,peer,dial):
        stock=owner.stock_reference()
        settings=replace(Settings(),enable_pipeline=False,enable_live_gui=False,generate_plots=False)
        limits=Limits(pixels=((16,0),(17,0)))
        prep=prepare(settings,limits)
        with patch.object(owner,'connect',return_value=owner.status()):
            provider=PhysicalStudy(stock=stock,legacy=lambda:pytest.fail('DIRECT fallback'),
                direct=lambda:owner,handoff=lambda _:None,stop=Event())
            with provider.open(dict(backend='DIRECT_FAST'),settings,limits,prep,Timing()) as (stand,profile):
                assert profile['backend']=='DIRECT_FAST'
                for signal,trim,code in [(False,16,575),(True,20,576)]:
                    frame=stand.acquire(('CMP_B',300),prep['upper']['CMP_B'],(trim,trim),code,limits.pixels,
                                        signal=signal,amplitude=0 if signal else None,tile=limits.pixels if signal else ())
                    assert not frame.details.get('config_mismatch'),frame.details
                    common=dict(shutter_us=10000,counter='high',nominal_pulses=1000)
                    verdict=profile_check(frame,common,dict(id='test',signal=signal),2,False)
                    assert not verdict['technical'],verdict
        assert peer.matrix==WORKING.words and dial.call_count==2
