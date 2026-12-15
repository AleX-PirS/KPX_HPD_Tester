"""Production profile replay: no physical connection, socketpairs only."""
from contextlib import contextmanager
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import socket,time
import numpy as np
import pytest
from test_v72c import CapturedPeer,fixture
from kpx_v063.production import ProductionOwner,controls,STANDARD_FAST,STANDARD_COMPAT,working_matrix,standard_kipix
from calibration_campaign.settings import Settings,Limits,prepare
from mgpd_direct.matrix import WIN205_CFG_TRAILER,unpack_config
from pixel_matrix import PixelConfigCodec
from mgpd_direct.protocol import SafetyError

class ProductionPeer(CapturedPeer):
    def _write(self,op,addr,body):
        if op==120:
            assert addr==4660 and self.icr==0x17550000 and len(body)==4100 and body[-4:]==WIN205_CFG_TRAILER
            self.pending=unpack_config(body[:-4]); assert all(v==0 for i,v in enumerate(self.pending) if i%32<16)
            self.cfg.append(body)
            if self.fault!='empty_cfg':self.icr=0x17950000
            return
        if op==18 and addr!=0x803c:
            assert 0x8000<=addr<=0x803b
            self.kipix[addr-32768]=body[0];self.kipix_writes.append((addr,body[0]));return
        return super()._write(op,addr,body)

@contextmanager
def replay(tmp_path,*,old_marker=False):
    a,b=socket.socketpair();c,d=socket.socketpair()
    peer=ProductionPeer(b,d,'');thread=Thread(target=peer.serve,daemon=True);thread.start()
    clock=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
    owner=ProductionOwner(ipv4='10.3.69.106',logs=tmp_path/'logs',leases=tmp_path/'state',clock=clock)
    if old_marker:
        owner.leases.mkdir();(owner.leases/'10.3.69.106.unverified.json').write_text('{"old":true}')
    try:
        ctl=fixture.FragmentedControl(a);ctl.family=socket.AF_INET
        with patch('socket.create_connection',side_effect=[ctl,c]) as dial,patch('mgpd_direct.sequence.time',clock):
            owner.connect();yield owner,peer,dial
    finally:
        if owner._thread and not owner.failed:owner.close()
        a.close();c.close();thread.join(3)
        assert not thread.is_alive() and not peer.err,peer.err

@pytest.mark.parametrize('plan',[STANDARD_FAST,STANDARD_COMPAT])
def test_production_session(tmp_path,plan):
    with replay(tmp_path,old_marker=True) as (owner,peer,dial):
        profile=owner.apply(controls(),plan)
        assert peer.matrix==working_matrix().matrix.words
        assert bytes(peer.kipix)==standard_kipix(peer.original_kipix)
        assert peer.dcr[3]&63==63
        assert profile['noise_shutter_us']==2000
        assert (owner._out/'previous_uncertain.json').is_file()
        for i in range(2):owner.control_frame()
        settings=replace(Settings(),fixed_clock_profile=True,noise_exposure_s=.002,voltage_model='local_linear_21')
        limits=Limits(pixels=((16,0),(17,0)))
        prep=prepare(settings,limits)
        with owner.backend().open(prep,settings,limits) as stand:
            for signal,amp,trim in [(False,None,16),(True,0,20),(False,0,20),(False,None,31)]:
                f=stand.acquire(('CMP_D',300),prep['upper']['CMP_D'],(trim,trim),575,limits.pixels,signal=signal,amplitude=amp,tile=limits.pixels if amp is not None else ())
                assert f.details['exposure_s']==(.002 if amp is None else .010)
                if signal: assert f.details['nominal_injections']==1000
        owner.close()
        assert len(peer.i2c)==30
        assert all(b'FRQ 5 MHz' in x for x in peer.rx if x.startswith(b'SPI '))
        assert b'SET_PINS SHUTTER 0 TIME 2000000\r\n' in peer.rx
        assert b'SET_PINS SHUTTER 0 TIME 10000000\r\n' in peer.rx
        assert bytes(peer.kipix)==standard_kipix(peer.original_kipix)
        assert peer.matrix==working_matrix().matrix.words
        assert not list(owner.leases.glob('*.unverified.json'))
        assert dial.call_count==2

def test_voltage_scale_and_defaults():
    s=replace(Settings(),fixed_clock_profile=True,noise_exposure_s=.002,voltage_model='local_linear_21')
    p=prepare(s,Limits()); s.validate()
    for c,values in p['voltage'].items():
        valid=np.isfinite(values);assert np.all(np.diff(values[valid])>0)
        assert np.allclose(p['voltage_raw'][c][valid]-values[valid],p['voltage_residual'][c][valid])
    fields=PixelConfigCodec().unpack(working_matrix().matrix.words[16]);assert fields['PX_MASK']==1
    assert all(fields[f'PX_CMP{x}_TR']==16 for x in 'ABCD')


def test_profile_only_literal_edits(tmp_path):
    from calibration_campaign.release import profile_structure_hash
    from pathlib import Path
    original=Path('EO_cfg.py')
    changed=tmp_path/original.name
    text=original.read_text()
    changed.write_text(text.replace('"DAC_CSA_VB1": 800','"DAC_CSA_VB1": 801'))
    assert profile_structure_hash(original)==profile_structure_hash(changed)
    changed.write_text(text.replace('(0x8002, 0, 8)','(0x8004, 0, 8)'))
    assert profile_structure_hash(original)!=profile_structure_hash(changed)


def test_successful_diagnostics(tmp_path):
    from kpx_v063.diagnostics import DiagnosticRun
    from calibration_campaign.settings import ROOT
    from zipfile import ZipFile
    run=DiagnosticRun(tmp_path,profile=dict(version='v7.5c',interface='DIRECT_FAST',mode='fast'),working=working_matrix())
    path,report=run.archive(None,ROOT)
    assert report['state']=='complete'
    with ZipFile(path) as z:
        assert any(n.endswith('/operation_result.json') for n in z.namelist())
        assert not any(n.endswith('/error.json') for n in z.namelist())
