"""Hardware-log state fixtures and fail-closed regression cases for v06.4."""

from contextlib import contextmanager
import socket
from unittest.mock import patch

import pytest

from calibration_campaign.storage import read_json
from kpx_v063.check import run_check
from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import BagetTransport, ProtocolError, SafetyError
from mgpd_direct.registers import Action, Status

import test_v063 as prior
from kpx_v063.session import require_working_idle


QUIESCENT_AFTER_READOUT = 0x01550000
CONFIG_INITIALIZED = 0x01550200
WHILE_CONFIGURED = 0x17950000
CLEAR_COMPLETE = 0x0B550000
PENDING_READOUT = 0x04400200


@contextmanager
def recorded_owner(tmp_path, *, initial=QUIESCENT_AFTER_READOUT, fault="", tcp=False, working=True):
    class StatePeer(prior.BenchPeer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.icr=initial
            self.icr_seen=[]

        def _write(self,opcode,address,data):
            if (opcode,address)==(2,0) and int.from_bytes(data,"little")==0x01550001:
                self.icr=0x07550000
                return
            result=super()._write(opcode,address,data)
            if opcode==120 and self.fault=="missing_cfg_transition":
                self.icr=0x17550000
            return result

        def _read(self,opcode,address):
            result=super()._read(opcode,address)
            if opcode==87:
                self.icr=0x05400200 if self.fault=="stuck_readout" else QUIESCENT_AFTER_READOUT
            if (opcode,address)==(3,0):
                self.icr_seen.append(self.icr)
            return result

    wraps=patch.object(prior.fixture.FragmentedControl,"family",socket.AF_INET,create=True) if tcp else None
    with patch.object(prior,"BenchPeer",StatePeer):
        if wraps is None:
            with prior.local_owner(tmp_path,fault=fault,working=working) as pair:
                yield pair
        else:
            with wraps, prior.local_owner(tmp_path,fault=fault,working=working) as pair:
                yield pair


def test_recorded_state_fields_are_phase_specific():
    after=Status(QUIESCENT_AFTER_READOUT)
    configured=Status(CONFIG_INITIALIZED)
    assert after.shutter_wait_empty and configured.shutter_wait_empty
    assert configured.idle_ready and not after.idle_ready
    assert after.permits(Action.FSM_RESET)
    filled=Status(WHILE_CONFIGURED)
    assert filled.config_payload_pending and filled.buffers & 0x3f==0x15
    assert filled.describe()["fifo"]==dict(CD="empty",BC="empty",AB="empty",CFG="full")
    assert not Status(0x17550000).permits(Action.CONFIG_APPLY)
    assert Status(CLEAR_COMPLETE).permits(Action.INIT_FINISH)
    assert Status(PENDING_READOUT).readout_pending
    assert not Status(0x04400000).readout_pending


@pytest.mark.parametrize("initial",[QUIESCENT_AFTER_READOUT,CONFIG_INITIALIZED])
def test_configure_and_repeat_frames_using_recorded_readout_transition(tmp_path,initial):
    with recorded_owner(tmp_path,initial=initial) as (owner,peer,dial):
        state=owner.connect()
        assert state["status_icr"]["icr"]==f"0x{initial:08X}"
        assert run_check(owner)["status"]=="passed"
        owner.apply(Controls())
        controller=owner.control_frame()
        assert set(controller["channels"])=={"AB","BC","CD"}
        assert len(peer.shots)>=5 and dial.call_count==2
        expected={QUIESCENT_AFTER_READOUT,CONFIG_INITIALIZED,WHILE_CONFIGURED,CLEAR_COMPLETE,PENDING_READOUT}
        assert expected.issubset(peer.icr_seen)
        owner.close()
        assert peer.matrix==prior.WORKING.words
        assert bytes(peer.kipix)==peer.original_kipix
        assert all(w==prior.WORKING.words[i] for packet in peer.cfg
                   for i,w in enumerate(prior.unpack_config(packet[:-4])) if i%32<16)


class RecordedReply:
    """Hand back a captured response without sending a packet or modelling server memory."""
    def __init__(self,response):
        self.response=response
        self.closed=False
        self.calls=0

    def send(self,*_):
        self.calls+=1

    def recv(self,*_):
        chunk,self.response=self.response[:5],self.response[5:]
        return chunk

    def close(self):
        self.closed=True


@pytest.mark.parametrize("reply",[
    b"\r\x90\r\x90WRITE CMD 120 ADDR 4660 SIZE 4100 FRQ 1 MHz\r\n",
    b"SPI WRITE CMD 120 ADDR 4660 SIZE 4100 FRQ 5 MHz\r\n",
    b"SPI WRITE CMD 121 ADDR 4660 SIZE 4100 FRQ 1 MHz\r\n",
])
def test_captured_echo_and_other_corruptions_fail_closed(reply):
    trace=RecordedReply(reply)
    adapter=BagetTransport(trace)
    # The request line is used only as the reference for the parser. No binary body is sent.
    expected=b"SPI WRITE CMD 120 ADDR 4660 SIZE 4100 FRQ 1 MHz\r\n"
    with pytest.raises(ProtocolError,match="command echo differs"):
        adapter._exchange(expected)
    assert trace.closed and trace.calls==1


def test_physical_transport_denies_cfg_before_any_write_and_preserves_legacy_reference(tmp_path):
    with recorded_owner(tmp_path,tcp=True,working=False) as (owner,peer,dial):
        state=owner.connect()
        assert not state["cfg_transfer_available"]
        work=prior.WorkingMatrix(prior.WORKING,{"applied_state_verified":False})
        updated=owner.adopt_matrix(work)
        assert updated["working_matrix"]==work.matrix.digest
        stock=owner.stock_reference()
        assert stock["matrix_sha256"]==work.matrix.digest
        with pytest.raises(SafetyError,match="Прямая запись CFG"):
            run_check(owner)
        assert not peer.cfg and not peer.kipix_writes and not peer.shots and not peer.i2c
        assert not tuple((tmp_path/"state").glob("*.unverified.json"))
        assert owner.diagnostics["operation"]=="Запись CFG"
        assert owner.diagnostics["init_complete"]==0
        assert owner.diagnostics["exchange"]["command"].startswith("SPI READ")
        assert "LEGACY" in owner.diagnostics["next_action"]
        assert dial.call_count==2


@pytest.mark.parametrize("fault,phase",[("missing_cfg_transition","stock_config_buffer_filled"),
                                        ("stuck_readout","post_readout")])
def test_failed_transition_produces_actionable_diagnostics_and_no_retries(tmp_path,fault,phase):
    class Clock:
        def __init__(self):
            self.tick=0
        def monotonic(self):
            self.tick+=.0002
            return self.tick
        def sleep(self,elapsed):
            self.tick+=elapsed

    with recorded_owner(tmp_path,fault=fault) as (owner,peer,dial):
        owner.clock=Clock()
        owner.connect()
        with pytest.raises(TimeoutError,match=phase):
            run_check(owner)
        data=owner.diagnostics
        assert owner.failed and data["operation"]==phase
        assert data["fsm"] in ("CONFIG_WAIT","RDOUT_RUN")
        assert data["exchange"]["response_bytes"]>0
        expected_shots=0 if fault=="missing_cfg_transition" else 1
        assert len(peer.shots)==expected_shots
        assert tuple((tmp_path/"state").glob("*.unverified.json")) and dial.call_count==2


@pytest.mark.parametrize("mismatch",[False,True])
def test_recovery_after_partial_frame_accepts_init_zero_and_checks_registers(tmp_path,mismatch):
    with recorded_owner(tmp_path,initial=CONFIG_INITIALIZED,fault="partial_fifo") as (failed,_,_):
        failed.connect()
        with pytest.raises((EOFError,ConnectionError,OSError)):
            run_check(failed)
        failed._thread.join(timeout=3)
    with recorded_owner(tmp_path,tcp=True) as (owner,peer,dial):
        if mismatch:
            peer.kipix[0]^=1
        state=owner.connect()
        assert state["recovery_required"] and state["status_icr"]["init_complete"]==0
        if mismatch:
            with pytest.raises(SafetyError,match="DCR или KIPIX"):
                owner.recover()
            assert owner._marker.is_file()
        else:
            recovered=owner.recover()
            assert not recovered["recovery_required"]
            report=read_json(owner._out/"recovery.json")
            assert report["current_icr"]=="01550000"
        assert not peer.cfg and not peer.kipix_writes and not peer.shots and dial.call_count==2


def test_gui_displays_and_copies_failure_and_offers_legacy(tmp_path,monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtGui import QDesktopServices
    from PyQt6.QtWidgets import QApplication
    from kpx_v063 import gui
    import time
    app=prior.operator_test_app()
    monkeypatch.setattr(gui,"app_home",lambda:tmp_path/"gui")
    monkeypatch.setattr(gui,"QSettings",lambda *_:QSettings(str(tmp_path/"window.ini"),QSettings.Format.IniFormat))

    def wait_ui(window):
        until=time.monotonic()+15
        while window.future is not None and time.monotonic()<until:
            app.processEvents()
            window.poll()
            time.sleep(.007)
        assert window.future is None

    with recorded_owner(tmp_path,tcp=True) as (owner,peer,dial):
        w=gui.HardwareWindowV063()
        w.working=owner.working
        owner.stop=w.stop_event
        monkeypatch.setattr(w,"_new_owner",lambda:owner)
        w.show()
        w.connect_button.click()
        wait_ui(w)
        assert "INIT_COMPLETE=0" in w.fsm.text()
        w.check_button.click()
        wait_ui(w)
        assert w.details["status"]=="diagnostic"
        assert not owner.failed
        w.submit(lambda:run_check(owner))
        wait_ui(w)
        assert "Запись CFG" in w.diagnostic_text.toPlainText()
        assert "ICR: 0x01550000" in w.diagnostic_text.toPlainText()
        w.copy_button.click()
        assert "Последняя команда:" in QApplication.clipboard().text()
        targets=[]
        monkeypatch.setattr(QDesktopServices,"openUrl",lambda url:targets.append(url.toLocalFile()))
        w.folder_button.click()
        assert targets==[str(owner._out)]
        assert not w.start_button.isEnabled() and not peer.cfg
        w.close_button.click()
        wait_ui(w)
        w.backend.setCurrentIndex(w.backend.findData("LEGACY"))
        assert w.connect_button.isEnabled()
        w.close()


def test_empty_fifos_do_not_override_unexpected_icr_bits_or_gpio():
    pins=dict(PCB=1,VA=1,VD=1,SS=1,POR=1,RST=1,SHTR=1,CTRL=0,CSEL=0,M1=0,POL=0,BP=0)
    with pytest.raises(SafetyError,match="неожиданные биты ICR"):
        require_working_idle(dict(icr="01550001",pins=pins))
    with pytest.raises(SafetyError,match="CTRL=1"):
        require_working_idle(dict(icr="01550000",pins=dict(pins,CTRL=1)))
