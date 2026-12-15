"""Offline v06.3 regression using fragmented Baget wire traffic."""

from contextlib import contextmanager
from pathlib import Path
import socket
from threading import Event, Thread
from types import SimpleNamespace
import time
from unittest.mock import patch

import pytest

from kpx_v063.check import run_check
from kpx_v063.session import QuickOwner, WorkingMatrix
from mgpd_direct.kpx import Controls
from mgpd_direct.probes import probe_options
from mgpd_direct.matrix import MatrixSnapshot, unpack_config
from mgpd_direct.protocol import SafetyError
from test_adaptive_r04 import AdaptivePeer, fixture


WORKING=MatrixSnapshot(tuple(0xa0110000+i if i%32<16 else word
                              for i,word in enumerate(fixture.MAP.words)),
                       "synthetic standalone fixture with 512 distinct NIISI words",False)


class FastTimeoutControl(fixture.FragmentedControl):
    def settimeout(self,seconds):
        self.sock.settimeout(min(.25,seconds))


class BenchPeer(AdaptivePeer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.kipix[0x16:0x18]=bytes.fromhex('00a3')  # exported VB5=512, TR/reserved bits
        self.original_kipix=bytes(self.kipix)
        self.matrix=WORKING.words
        dcr=bytes.fromhex("10171e103300ae022802d7016601")
        self.dcr=dcr

    def reply(self, body):
        if body.startswith(b"GET_PINS"):
            body=(f"GET_PINS BP=0 VD=1 VA=1 SS=1 PCB=1 SHTR=1 CTRL={self.ctrl} POL={self.pol} "
                  "CSEL=0 M1=0 POR=1 RST=1\r\n").encode()
        elif body.startswith(b"SPI READ CMD 3 ADDR 64204") and self.fault=="wrong_chip":
            body=body[:-4]+bytes.fromhex("03eeffc0")
        elif body.startswith(b"SPI READ CMD 86") and self.fault=="invalid_decode":
            body=body[:-2048]+bytes(2048)
        elif body.startswith(b"SPI READ CMD 85") and self.fault in ("timeout","disconnect"):
            self.dropped=True
            if self.fault=="disconnect":
                self.ctl.shutdown(socket.SHUT_WR)
            return
        return super().reply(body)

    def _write(self, opcode, address, data):
        if opcode==120:
            assert data.endswith(b"\x0d\x90\x0d\x90")
            self.matrix=unpack_config(data[:-4])
            assert self.matrix==tuple(word if i%32<16 else self.matrix[i] for i,word in enumerate(WORKING.words))
            self.cfg.append(data)
            self.icr=0x17950000
            return
        if opcode==18 and address in (0x8016,0x8017):
            self.kipix_writes.append((address,data[0]))
            self.kipix[address-0x8000]=data[0]
            return
        return super()._write(opcode,address,data)


@contextmanager
def local_owner(tmp_path, *, fault="", stop=None, working=True):
    a,b=socket.socketpair()
    c,d=socket.socketpair()
    peer=BenchPeer(b,d,fault,positive=fault!="zero_signal")
    thread=Thread(target=peer.serve,daemon=True)
    thread.start()
    clock=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
    owner=QuickOwner(ipv4="10.3.69.106",working=WorkingMatrix(WORKING, {"applied_state_verified":False})
                     if working else None,logs=tmp_path/"logs",leases=tmp_path/"state",clock=clock,stop=stop)
    control=(FastTimeoutControl if fault=="timeout" else fixture.FragmentedControl)(a)
    try:
        with patch("socket.create_connection",side_effect=[control,c]) as dial, \
             patch("mgpd_direct.sequence.time",clock):
            yield owner,peer,dial
    finally:
        if owner._thread and not owner.failed:
            owner.close()
        a.close()
        c.close()
        thread.join(timeout=3)
        assert not thread.is_alive() and not peer.err, peer.err
        assert not any(b"GOODBYE" in line for line in peer.rx)


def test_real_check_flow_with_no_acceptance_and_all_niisi_words(tmp_path):
    with local_owner(tmp_path) as (owner,peer,dial):
        state=owner.connect()
        assert state["chip_id"]=="C0FFEE02" and not peer.cfg
        assert "v2.00" in state["server"]
        assert not (tmp_path/"acceptance").exists()
        report=run_check(owner)
        assert report["status"]=="passed", report
        assert all(row["status"]=="passed" for row in report["steps"])
        assert set(report["steps"][4]["channels"])=={"AB","BC","CD"}
        owner.apply(Controls())
        assert not owner.backend().hardware_profile["active_matrix_readback"]
        with pytest.raises(SafetyError,match="ускорения"):
            owner.apply(Controls(),probe_options("skip_reload"))
        owner.close()
        assert dial.call_count==2
        assert bytes(peer.kipix)==peer.original_kipix and peer.matrix==WORKING.words
        all_niisi=lambda words:tuple(word for i,word in enumerate(words) if i%32<16)
        original=all_niisi(WORKING.words)
        assert len(original)==512 and all(original)
        assert all(all_niisi(unpack_config(packet[:-4]))==original for packet in peer.cfg)
        assert b'SPI READ CMD 85 ADDR 4660 SIZE 2048 FRQ 1 MHz\r\n' in peer.rx
        assert not tuple((tmp_path/"state").glob("*.unverified.json"))


def test_identification_without_profile_is_read_only(tmp_path):
    with local_owner(tmp_path,working=False) as (owner,peer,dial):
        owner.connect()
        with pytest.raises(ValueError,match="stock.cfg"):
            run_check(owner)
        assert not peer.cfg and not peer.i2c and not peer.shots
        assert dial.call_count==2


def test_stop_after_first_frame_restores(tmp_path):
    stop=Event()
    def notify(row):
        if row.get("frames")==1:
            stop.set()
    with local_owner(tmp_path,stop=stop) as (owner,peer,dial):
        owner.connect()
        report=run_check(owner,notify=notify)
        assert report["status"]=="stopped"
        assert len(peer.shots)==1
        assert bytes(peer.kipix)==peer.original_kipix and peer.matrix==WORKING.words
        assert report["steps"][-1]["status"]=="passed"
        owner.close()
        assert dial.call_count==2


@pytest.mark.parametrize("fault",["partial_fifo","disconnect","timeout"])
def test_failed_capture_is_not_retried_or_restored_on_ambiguous_link(tmp_path,fault):
    with local_owner(tmp_path,fault=fault) as (owner,peer,dial):
        owner.connect()
        with pytest.raises((EOFError,ConnectionError,OSError)):
            run_check(owner)
        assert owner.failed and peer.dropped
        assert dial.call_count==2
        with pytest.raises(SafetyError):
            owner.control_frame()
        assert tuple((tmp_path/"state").glob("*.unverified.json"))


def test_qualified_profile_enabled_only_after_paired_response(tmp_path):
    from kpx_v063.qualification import candidate, qualify
    with local_owner(tmp_path) as (owner,peer,dial):
        owner.connect()
        assert run_check(owner)["status"]=="passed"
        options=candidate("skip_reload")
        with pytest.raises(SafetyError,match="ускорения"):
            owner.apply(Controls(),options)
        result=qualify(owner,"skip_reload")
        assert result["status"]=="passed", result
        assert len(result["frames"])==16
        assert owner.apply(Controls(),options)["backend"]=="DIRECT_FAST"
        assert dial.call_count==2


def test_legacy_config_and_restore_preserve_512_nonzero_words(tmp_path):
    from hashlib import sha256
    from kpx_v063.legacy import initialize_native, restore_native
    from mgpd_direct.registers import CHIP_ID, DCR, ICR, KIPIX, OMR
    from pixel_matrix import PixelMatrixConfiguration
    from test_adaptive_r04 import KIPIX as original

    class VirtualClient:
        def __init__(self):
            dcr=bytes.fromhex("10171e103300ae022802d7016601")
            self.mem={}
            for register,raw in ((CHIP_ID,bytes.fromhex("02eeffc0")), (DCR,dcr),
                                (ICR,bytes.fromhex("00025501")),(OMR,bytes.fromhex("400000000800")),
                                (KIPIX,original)):
                self.mem.update({register.address+i:b for i,b in enumerate(raw)})
            self.virtual={}
            self.snapshots=[]
            self.stock=dict(dcr_sha256=sha256(dcr).hexdigest(),kipix_image=original.hex(),pol=0)
        def read_byte(self,address):
            return self.mem[address]
        def write_byte(self,value,address):
            self.mem[address]=value
            return True
        def set_pixel_cfg(self,row,col,value):
            self.virtual[(row,col)]=value
            return True
        def write_pixel_cfg_to_chip(self):
            self.snapshots.append(tuple(self.virtual[(r,c)] for r in range(32) for c in range(32)))
            return True
        def set_fclk(self,mhz):
            return mhz==100

    from configuration import Configuration
    import EO_cfg
    client=VirtualClient()
    eo=Configuration(client,EO_cfg.DEFAULT_REGISTERS,EO_cfg.AMUX_SIGNALS,EO_cfg.REGS_FIELDS,EO_cfg.AMUX_MAP)
    foreign=PixelMatrixConfiguration(client,owned_columns=range(16))
    owned=PixelMatrixConfiguration(client)
    def commit(request,**opts):
        owned.set_pixels({(r,c):value for (c,r),value in request.items()})
        assert client.write_pixel_cfg_to_chip()
    native=SimpleNamespace(client=client,cfg=eo,_zeroed_matrix=foreign,matrix=owned,
                           validate_pixels=lambda _:None,_base_pixel_configs={(16,0):0x5555},
                           restore_pixel_configs=commit,_global_field_state={},safe_for_pixel_cleanup=True,
                           shot_executor=SimpleNamespace(return_to_idle=lambda _:None))
    proof=initialize_native(native,WORKING,((16,0),),fclk_mhz=100,measurement_fclk_mhz=5,
               eo_overrides={"DAC_CMP_VB5":700,"DAC_CMP_BIAS_LSB":400,"DAC_CMP_BIAS_LSB_TR":3})
    assert proof["preserved_niisi_words"]==512
    restore_native(native,WORKING,client.stock)
    assert len(client.snapshots)==2 and client.snapshots[-1]==WORKING.words
    assert all(all(words[i]==word for i,word in enumerate(WORKING.words) if i%32<16)
               for words in client.snapshots)


def test_automatic_compare_no_handoff_files_full_pilot_and_arm_order(tmp_path,monkeypatch):
    from backend_benchmark.demo import Synthetic
    from backend_benchmark.acquire import Study
    from calibration_campaign.storage import read_json
    from kpx_v063 import comparison
    from test_v05_adapter import RAW
    import numpy as np

    entered=[]
    prompted=[]
    provider=comparison.Provider(receipt=({"matrix_sha256":WORKING.digest},None,()),
        working=None,stop=Event(),handoff=lambda name:prompted.append(name) or True)

    @contextmanager
    def open_model(block,cfg,limits,prep,timing):
        provider.switch(block["backend"])
        entered.append(block["id"])
        with Synthetic().open(prep,cfg,limits) as generator:
            class Stand:
                def acquire(self,*args,**kwargs):
                    frame=generator.acquire(*args,**kwargs)
                    frame.raw[:]=np.array([RAW[int(count)] for count in frame.count],dtype="<u2")
                    return frame
            yield Stand(),{"backend":block["backend"],"test_fixture":True}

    provider.open=open_model
    # Keep the real pilot and storage pipeline, and abbreviate only the frozen measurement rounds.
    build_plan=comparison.build
    def brief_plan(*args,**kwargs):
        plan=build_plan(*args,**kwargs)
        plan["rounds"]=[arm[:6] for arm in plan["rounds"]]
        return plan
    monkeypatch.setattr(comparison,"build",brief_plan)
    monkeypatch.setattr(comparison,"render",lambda study:study.path)
    from backend_benchmark import acquire
    monkeypatch.setattr(acquire,"stock_profile",lambda *_:pytest.fail("old acceptance consulted"))
    monkeypatch.setattr(acquire,"validate_handoff",lambda *_:pytest.fail("manual note consulted"))
    assert comparison.compare(tmp_path/"study","QUICK",("DIRECT_COMPAT",),provider,lambda *_:None)==tmp_path/"study"
    assert entered==["PILOT","A1","B1","B2","A2"]
    assert prompted==["LEGACY","DIRECT","LEGACY"]
    assert Study(tmp_path/"study").next_block() is None
    assert read_json(tmp_path/"study"/"plan.json")["criteria"]["accepted"]
    assert read_json(tmp_path/"study_pilot"/"pilot.json")["handoff"] is None
    assert not list(tmp_path.rglob("acceptance"))


_operator_qt_app = None


def operator_test_app():
    # Keep one QApplication alive across the operator tests and their clipboard checks.
    global _operator_qt_app
    from PyQt6.QtWidgets import QApplication
    if _operator_qt_app is None:
        _operator_qt_app = QApplication.instance() or QApplication([])
    return _operator_qt_app


def test_main_window_physical_buttons_on_local_peer(tmp_path,monkeypatch):
    from kpx_v063 import gui
    from PyQt6.QtCore import QSettings
    app=operator_test_app()
    monkeypatch.setattr(gui,"app_home",lambda:tmp_path/"gui")
    monkeypatch.setattr(gui,"QSettings",lambda *_:QSettings(str(tmp_path/"ui.ini"),QSettings.Format.IniFormat))

    def wait_ui(window):
        until=time.monotonic()+15
        while window.future is not None and time.monotonic()<until:
            window.poll()
            app.processEvents()
            time.sleep(.007)
        assert window.future is None,window.message.text()

    with local_owner(tmp_path,stop=Event()) as (owner,peer,dial):
        w=gui.HardwareWindowV063()
        w.working=owner.working
        owner.stop=w.stop_event
        monkeypatch.setattr(w,"_new_owner",lambda:owner)
        w.update()
        assert w.connect_button.isEnabled() and w.check_button.isEnabled()
        assert w.start_button.isEnabled() and "MGPDLab" in w.start_button.text()
        w.connect_button.click()
        wait_ui(w)
        assert "v2.00" in w.connection.text()
        w.check_button.click()
        wait_ui(w)
        assert w.details["status"]=="passed", w.message.text()
        assert w.compare_button.isEnabled() and w.start_button.isEnabled()
        w.shutter.setValue(11000)
        assert not w.start_button.isEnabled()
        w.apply_button.click()
        wait_ui(w)
        assert w.capture_button.isEnabled()
        w.capture_button.click()
        wait_ui(w)
        assert set(w.details["channels"])=={"AB","BC","CD"}
        w.close_button.click()
        wait_ui(w)
        assert w.owner is None and dial.call_count==2
        w.close()


def test_readable_but_silent_asic_stays_unconfirmed(tmp_path):
    with local_owner(tmp_path,fault="zero_signal") as (owner,peer,dial):
        owner.connect()
        result=run_check(owner)
        assert result["status"]=="inconclusive"
        assert result["steps"][4]["status"]=="unconfirmed"
        assert result["steps"][5]["status"]=="not_run"
        assert result["steps"][7]["status"]=="passed"
        with pytest.raises(SafetyError,match="успешная"):
            owner.backend()
        owner.close()
        assert peer.matrix==WORKING.words and not tuple((tmp_path/"state").glob("*.unverified.json"))


def test_invalid_lfsr_does_not_count_as_zero(tmp_path):
    with local_owner(tmp_path,fault="invalid_decode") as (owner,peer,dial):
        owner.connect()
        with pytest.raises(SafetyError,match="LFSR"):
            run_check(owner)
        assert len(peer.shots)==1
        assert tuple((tmp_path/"state").glob("*.unverified.json"))


def test_quick_backend_uses_existing_stand_acquire(tmp_path):
    from dataclasses import replace
    from calibration_campaign.settings import Limits, Settings, prepare

    with local_owner(tmp_path) as (owner,peer,dial):
        owner.connect()
        assert run_check(owner)["status"]=="passed"
        settings=replace(Settings(),enable_live_gui=False,enable_pipeline=False)
        limits=Limits(pixels=((16,0),(17,0)))
        prepared=prepare(settings,limits)
        amp=settings.scurve_amplitudes_mv.index(80)
        with owner.backend().open(prepared,settings,limits) as stand:
            first=stand.acquire(("CMP_B",300),prepared["upper"]["CMP_B"],(16,16),560,limits.pixels,
                                amplitude=amp,signal=True,tile=limits.pixels)
            assert first.count.sum()>0
            next_code=750 if first.count.sum()>0 else 590
            second=stand.acquire(("CMP_B",300),prepared["upper"]["CMP_B"],(16,16),next_code,limits.pixels,
                                 amplitude=amp,signal=True,tile=limits.pixels)
            assert second.count.sum()==0
        owner.close()
        assert bytes(peer.kipix)==peer.original_kipix and peer.matrix==WORKING.words and dial.call_count==2


def test_wrong_asic_stops_at_identification(tmp_path):
    with local_owner(tmp_path,fault="wrong_chip") as (owner,peer,dial):
        with pytest.raises(SafetyError,match="CHIP_ID"):
            owner.connect()
        assert not peer.cfg and not peer.kipix_writes and not peer.shots
        assert dial.call_count==2
        assert not tuple((tmp_path/"state").glob("*.unverified.json"))
