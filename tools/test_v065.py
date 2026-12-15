"""v2.05 captured FIFO replay and one-frame defensive transport tests."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kpx_v063.preconfigured import SingleFrameWire, capture_background
from mgpd_direct.matrix import decode_lfsr, pack_config, pack_counter, unpack_config, unpack_counter
from mgpd_direct.protocol import ProtocolError, SafetyError

import test_v063 as old


FIXTURES=Path(__file__).resolve().parents[1]/"calibration_campaign_tests/data/capture_v065"
FIFO={op:(FIXTURES/f"fifo_{op}.bin").read_bytes() for op in (85,86,87)}


def test_transpose_cfg_reference_from_issue_26():
    rng=Random(6205)
    for trial in range(12):
        words=tuple(rng.getrandbits(32) for _ in range(1024))
        reference=bytearray()
        for row in range(32):
            for bit in range(31,-1,-1):
                plane=0
                for col in range(32):
                    pixel=words[row*32+col]
                    plane|=(pixel>>bit&1)<<col
                reference.extend(plane.to_bytes(4,"little"))
        packed=pack_config(words)
        assert packed==reference
        output=unpack_config(packed)
        assert output==words
        assert all(output[i]==words[i] for i in range(1024) if i%32<16)


def original_counter(raw,row,col):
    value=0
    for bit in range(16):
        n=(31-col)+(15-bit)*32+row*32*16
        value|=((raw[n//8]>>(7-n%8))&1)<<bit
    return value


def test_captured_fifos_and_original_gui_coordinates():
    manifest=json.loads((FIXTURES/"recorded.json").read_text())
    assert manifest["source_packet_count"]==602
    vectors=[r for r in manifest["recorded_operations"] if r["index"] in (105,106,107)]
    known=manifest["recorded_operations"][0]
    assert known["request_first_frame"]==358 and known["response_last_frame"]==362
    assert not known["echo_matches"] and known["echo_suffix_matches"] and known["overwritten_bytes_match_tail"]
    decoded=[]
    for (op,raw),metadata in zip(FIFO.items(),vectors):
        assert len(raw)==2048 and sha256(raw).hexdigest()==metadata["body_sha256"]
        words=unpack_counter(raw)
        assert words==tuple(original_counter(raw,r,c) for r in range(32) for c in range(32))
        assert pack_counter(words)==raw
        decoded.append(sum(decode_lfsr(v)[0]>0 for v in words))
    assert decoded==[1,8,98]
    # The published conversion table has this prefix for the valid 16-bit words.
    vendor_prefix=(0xc1ba,0xc1bb,0x8375,0xc1bc,0x4530,0x8376,
                   0x8289,0xc1bd,0x4444,0x4531,0xc8b1,0x8377)
    assert tuple(decode_lfsr(i)[0] for i in range(1,13))==vendor_prefix
    assert decode_lfsr(0)[0] is None


def test_gate_rejects_power_commands_configuration_and_non_readout_icr():
    gate=SingleFrameWire(5)
    for payload in (b"GOODBYE\r\n", b"SET_PINS CTRL 1 F=100 W=5000\r\n",
                    b"SPI WRITE CMD 120 ADDR 4660 SIZE 4096 FRQ 5 MHz\r\n",
                    b"SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ 5 MHz\r\n"+bytes.fromhex("01005501"),
                    b"SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ 5 MHz\r\n"+bytes.fromhex("00005541")):
        gate.expect(payload)
        assert not gate.permits(payload)


@contextmanager
def captured_owner(tmp_path, *, fault="",init=True,repeat=False,stop=None,sticky=False):
    class ObservedPeer(old.BenchPeer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.icr=0x01550200 if init else 0x01550000
            self.read_order=[]
            self.tx_writes=[]
            self.shutters=0
            self.crw_stops=0
            self.icr_settling=[]

        def _read(self,op,addr):
            if (op,addr)==(3,0) and self.icr_settling:
                return self.icr_settling.pop(0).to_bytes(4,"little")
            return super()._read(op,addr)

        def serve(self):
            try:
                fd=self.ctl.makefile("rb")
                with fd:
                    while line:=fd.readline():
                        self.rx.append(line)
                        if line==b"STATUS\r\n":
                            self.reply(b"STATUS\nFIRMWARE VERSION: v2.00 2026.07.30 17:30\nDEMO MODE: OFF\nADAPTER BOARD: PRESENT V.01\r\n")
                        elif line==b"GET_PINS\r\n":
                            self.reply(line)
                        elif line==b"SET_PINS SHUTTER 0 TIME 10000000\r\n":
                            assert self.icr==0x01550200 and (repeat or not self.shutters)
                            self.shutters+=1
                            self.icr=0x04400000 if fault=="wrong_state" else 0x04400200
                            self.reply(line if fault!="bad_echo" else b"unexpected shutter reply\r\n")
                        elif line==b"CRW STOP\r\n":
                            assert self.shutters==self.crw_stops+1
                            self.crw_stops+=1
                            self.reply(line)
                        else:
                            direction,opcode,address,count,hz=old.fixture._SPI.fullmatch(line).groups()
                            op,addr,n,frequency=map(int,(opcode,address,count,hz))
                            if direction==b"WRITE":
                                body=fd.read(n)
                                self.tx_writes.append((op,addr,body))
                                assert (op,addr)==(2,0) and frequency in (1,5)
                                if self.icr==0x01550000 and repeat:
                                    assert body==bytes.fromhex("00045501")
                                    self.icr=0x0B550000 if fault!="stuck_rearm" else 0x0A550000
                                    if sticky and fault!="stuck_rearm":
                                        self.icr=0x0B550400
                                        self.icr_settling=[0x01550400]
                                elif self.icr in (0x0B550000,0x0B550400) and repeat:
                                    assert body==bytes.fromhex("0002550b")
                                    self.icr=0x01550200
                                    if sticky:
                                        self.icr_settling=[0x0B550200]
                                else:
                                    assert self.crw_stops==self.shutters and self.icr==0x04400200
                                    assert body==bytes.fromhex("00024044")
                                    self.icr=0x05400200
                                self.reply(line)
                            elif op in FIFO:
                                assert self.icr==0x05400200 and op==85+len(self.read_order)%3
                                self.read_order.append(op)
                                if fault=="short_fifo" and op==86:
                                    self.reply(line+FIFO[op][:179])
                                    return
                                self.reply(line+FIFO[op])
                                if op==87 and fault!="stuck_post":
                                    self.icr=0x01550000
                            else:
                                data=self._read(op,addr)
                                assert len(data)==n
                                self.reply(line+data)
            except BaseException as error:
                self.err=error
            finally:
                self.ctl.close()
                self.data.close()

    with patch.object(old,"BenchPeer",ObservedPeer), \
         patch.object(old.fixture.FragmentedControl,"family",socket.AF_INET,create=True), \
         old.local_owner(tmp_path,fault=fault,stop=stop) as items:
        owner=items[0]
        moment=0
        def monotonic():
            nonlocal moment
            moment+=.001
            return moment
        def sleep(seconds):
            nonlocal moment
            moment+=seconds
        owner.clock=SimpleNamespace(monotonic=monotonic,sleep=sleep)
        yield items


@pytest.mark.parametrize("sclk",[1,5])
def test_preconfigured_background_uses_capture_order_and_never_touches_cfg(tmp_path,sclk):
    with captured_owner(tmp_path) as (owner,peer,dial):
        state=owner.connect()
        assert state["preconfigured_background_available"] and not state["cfg_transfer_available"]
        result=capture_background(owner,sclk)
        assert result["completed_frames"]==1 and not result["full_direct_check_passed"]
        assert result["icr_after"]=="0x01550000" and set(result["channels"])=={"AB","BC","CD"}
        assert peer.read_order==[85,86,87] and peer.crw_stops==peer.shutters==1
        assert peer.tx_writes==[(2,0,bytes.fromhex("00024044"))]
        assert dial.call_count==2 and not owner._marker.exists()
        assert peer.matrix==old.WORKING.words
        assert len(list(owner._out.glob("*.frame")))==1
        assert not owner.status()["preconfigured_background_available"]
        with pytest.raises(SafetyError,match="новый сеанс"):
            capture_background(owner,sclk)
        assert peer.shutters==1


@pytest.mark.parametrize("fault,phase,etype",[
    ("wrong_state","Ожидание FIFO",TimeoutError),
    ("bad_echo","SHUTTER",ProtocolError),
    ("short_fifo","Чтение FIFO MID",ConnectionError),
    ("stuck_post","Завершение кадра",TimeoutError),
])
def test_preconfigured_background_stops_on_bad_state_or_incomplete_read(tmp_path,fault,phase,etype):
    with captured_owner(tmp_path,fault=fault) as (owner,peer,dial):
        owner.connect()
        with pytest.raises((etype,EOFError)):
            capture_background(owner,5)
        assert peer.shutters==1 and dial.call_count==2
        assert owner.failed and owner._marker.exists()
        assert owner.diagnostics["operation"]==phase
        assert owner.diagnostics["completed_frames"]==0
        assert "expected_echo" in owner.diagnostics["exchange"]
        assert not list(owner._out.glob("*.frame"))


def test_init_zero_is_valid_diagnosis_but_does_not_open_shutter(tmp_path):
    with captured_owner(tmp_path,init=False) as (owner,peer,dial):
        state=owner.connect()
        assert state["status_icr"]["icr"]=="0x01550000"
        assert not state["preconfigured_background_available"]
        with pytest.raises(SafetyError,match="настроенная матрица"):
            capture_background(owner,5)
        assert peer.shutters==0 and not peer.tx_writes
        assert not owner._marker.exists()


def test_pcap_stream_reorders_fragments_and_deduplicates_retransmits():
    from analyze_mgpdlab_capture import Packet, reassemble
    client=("127.0.0.1",30000)
    server=("127.0.0.2",7756)
    def packet(n,seq,body,flags=16):
        return Packet(n,n*1000,client,server,seq,flags,body)
    fragments=[packet(1,100,b"",flags=2),packet(2,104,b"DE"),packet(3,101,b"ABC"),packet(4,103,b"CDE")]
    payload,positions,dupe=reassemble(fragments)
    assert payload==b"ABCDE" and [p.number for p in positions]==[3,3,3,2,2] and dupe==3
    with pytest.raises(ValueError,match="overlap"):
        reassemble(fragments+[packet(5,104,b"Z")])
    with pytest.raises(ValueError,match="gap"):
        reassemble(fragments[:2])


def test_main_window_can_request_one_preconfigured_background(tmp_path,monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QInputDialog
    from kpx_v063 import gui
    import time
    app=old.operator_test_app()
    monkeypatch.setattr(gui,"app_home",lambda:tmp_path/"gui")
    monkeypatch.setattr(gui,"QSettings",lambda *_:QSettings(str(tmp_path/"window.ini"),QSettings.Format.IniFormat))
    monkeypatch.setattr(QInputDialog,"getItem",lambda *args:("5",True))

    def wait_ui(window):
        until=time.monotonic()+15
        while window.future is not None and time.monotonic()<until:
            app.processEvents()
            window.poll()
            time.sleep(.007)
        assert window.future is None

    with captured_owner(tmp_path) as (owner,peer,_):
        window=gui.HardwareWindowV063()
        window.working=owner.working
        owner.stop=window.stop_event
        monkeypatch.setattr(window,"_new_owner",lambda:owner)
        window.show()
        window.connect_button.click()
        wait_ui(window)
        assert window.background_button.isEnabled() and window.start_button.isEnabled()
        window.background_button.click()
        wait_ui(window)
        assert "1 фоновый кадр" in window.message.text()
        assert "INIT_COMPLETE=0" in window.fsm.text()
        assert not window.background_button.isEnabled()
        assert window.start_button.isEnabled() and "MGPDLab" in window.start_button.text()
        assert peer.shutters==1
        window.close_button.click()
        wait_ui(window)
        window.close()
