"""Operational tests of the fixed-matrix series and background comparison."""

from contextlib import contextmanager
import json
from pathlib import Path
from threading import Event

import pytest

from calibration_campaign.storage import read_json
from kpx_v063.fixed_comparison import compare_fixed, estimate
from kpx_v063.preconfigured import capture_series
from mgpd_direct.engine import PhysicalFrame

from test_v065 import captured_owner
from test_v063 import WORKING, WorkingMatrix


def test_one_pair_of_sockets_for_hundred_frames(tmp_path):
    with captured_owner(tmp_path,repeat=True) as (owner,peer,dial):
        state=owner.connect()
        assert state["preconfigured_series_available"]
        stats=capture_series(owner,100,5)
        assert not stats["stopped"] and stats["completed"]==100
        assert owner.status()["preconfigured_series_available"]
        assert dial.call_count==2 and peer.shutters==100
        assert peer.read_order==[85,86,87]*100
        assert sum(data==bytes.fromhex("00045501") for _,_,data in peer.tx_writes)==99
        assert sum(data==bytes.fromhex("0002550b") for _,_,data in peer.tx_writes)==99
        assert peer.matrix==WORKING.words and not owner._marker.exists()
        raw=list(owner._out.glob("*.frame"))
        assert len(raw)==100
        assert all(PhysicalFrame.load(p).metadata["icr_after"]=="0x01550000" for p in raw)
        assert not any(b"WRITE CMD 120 " in header for header in peer.rx)


def test_stop_publishes_only_confirmed_frames_and_can_continue(tmp_path):
    stop=Event()
    with captured_owner(tmp_path,repeat=True,stop=stop) as (owner,peer,dial):
        owner.connect()
        first=capture_series(owner,8,5,on_frame=lambda row,path: stop.set())
        assert first["stopped"] and first["completed"]==1
        stop.clear()
        second=capture_series(owner,3,5,fast_poll=True)
        assert second["completed"]==3 and dial.call_count==2 and peer.shutters==4
        rows=[json.loads(line) for line in (owner._out/"preconfigured_series.jsonl").read_text().splitlines()]
        assert [x["icr_poll_ms"] for x in rows]==[10,1,1,1]
        assert [x["rearmed"] for x in rows]==[False,True,True,True]


def test_timeout_in_rearm_retains_previous_frame_without_replaying(tmp_path):
    with captured_owner(tmp_path,repeat=True,fault="stuck_rearm") as (owner,peer,dial):
        owner.connect()
        with pytest.raises(TimeoutError,match="Повторная подготовка"):
            capture_series(owner,3,5)
        assert peer.shutters==1 and dial.call_count==2 and owner._marker.exists()
        assert owner.diagnostics["completed_frames"]==1
        assert len(list(owner._out.glob("*.frame")))==1


def test_profile_planning():
    for name in ("QUICK","STANDARD","EXTENDED"):
        fixed=estimate(name)
        normal=estimate(name,include_fast=False)
        assert fixed["exposures"]==fixed["legacy"]+fixed["direct_compat"]+fixed["direct_fast"]
        assert normal["exposures"]==fixed["exposures"]-fixed["direct_fast"]
        assert fixed["seconds_high"]>fixed["seconds_low"]
    assert estimate("QUICK")["exposures"]==10


def test_comparison_handoff_and_independent_drift(tmp_path):
    from hashlib import sha256
    from test_adaptive_r04 import KIPIX
    from test_v065 import FIFO
    from mgpd_direct.matrix import MatrixSnapshot

    words=tuple(w|(1<<8) if i%32>=16 else w for i,w in enumerate(WORKING.words))
    working=WorkingMatrix(MatrixSnapshot(words,"simulated legacy fixture",False),{"applied_state_verified":False})
    calls=[]
    stop=Event()
    with captured_owner(tmp_path/"fixtures",repeat=True,stop=stop) as (owner,peer,dial):
        owner.working=working
        ref=dict(pol=0,dac_code_dl=16,dcr_sha256=sha256(peer.dcr).hexdigest(),kipix_image=bytes(peer.kipix).hex(),
                 matrix_sha256=working.matrix.digest)
        class Legacy:
            def __init__(self,path,*_):
                assert owner._thread is None or owner._done.done()
                self.path=path
                self.count=0

            @contextmanager
            def open(self,expected):
                if expected is not None:
                    assert expected==ref
                yield object(),ref

            def prepare_direct(self,_,reference):
                assert reference==ref
                assert not dial.called

            def frame(self,_,reference):
                self.count+=1
                buffers=tuple(FIFO[i] for i in (85,86,87))
                metadata=dict(attempt_id=f"fixed-{self.count}",counter_order=["LOW","MID","HIGH"],
                              buffer_sha256=[sha256(b).hexdigest() for b in buffers],elapsed_s=.2)
                frame=PhysicalFrame.from_buffers(buffers,metadata)
                return frame,frame.save(self.path)
        def owner_factory(**options):
            owner.logs=options["logs"]
            return owner
        path=tmp_path/"comparison"
        result=compare_fixed(path,ipv4="10.3.69.106",working=working,stop=stop,
                             handoff=lambda name:calls.append(name) or True,
                             owner_factory=owner_factory,legacy_factory=Legacy)
        assert result==path and calls==["LEGACY_FIXED","DIRECT_FIXED","LEGACY_FIXED"]
        report=read_json(path/"comparison.json")
        assert report["status"]=="complete" and report["equivalence"]=="not_established"
        assert list(sorted(report["blocks"]))==["DIRECT_COMPAT","DIRECT_FAST","LEGACY_A1","LEGACY_A2"]
        assert [report["blocks"][n]["frames"] for n in ("LEGACY_A1","DIRECT_COMPAT","DIRECT_FAST","LEGACY_A2")]==[2,3,3,2]
        assert all(v==0 for v in report["legacy_endpoint_mean_drift"].values())
        files=(path/"frames.jsonl").read_text().splitlines()
        assert len(files)==10 and all((path/json.loads(row)["file"]).is_file() for row in files)
        assert dial.call_count==2 and peer.shutters==6


def test_local_legacy_reference_needs_no_direct_receipt(monkeypatch):
    from contextlib import nullcontext
    from kpx_v063 import legacy
    from test_adaptive_r04 import KIPIX
    from mgpd_direct.registers import CHIP_ID, DCR, ICR, OMR
    registers={
        CHIP_ID.address: bytes.fromhex("02eeffc0"), DCR.address:bytes.fromhex("10171e103300ae022802d7016601"),
        ICR.address: bytes.fromhex("00005501"), OMR.address: bytes.fromhex("400000000800"),
        0x8000:KIPIX,
    }
    flat={addr+i:value for addr,buf in registers.items() for i,value in enumerate(buf)}
    class Native:
        def read_byte(self,addr):
            return flat.get(addr)
    def client(**kw):
        assert not kw["auto_retry_commands"] and not kw["auto_enable_kipix"]
        return nullcontext(Native())
    monkeypatch.setattr(legacy,"MGPDClient",client)
    monkeypatch.setattr(legacy,"physical_owner",lambda **kw:nullcontext())
    working=WorkingMatrix(WORKING,{"applied_state_verified":False})
    p=legacy.read_legacy_reference("10.3.69.106",working)
    assert p["source"]=="local_mgpdlab_registers"
    assert p["dac_code_dl"]==16 and p["kipix_image"]==KIPIX.hex()
    assert p["matrix_sha256"]==WORKING.digest
    flat[DCR.address+3]=17
    with pytest.raises(RuntimeError,match="DL=16"):
        legacy.read_legacy_reference("10.3.69.106",working)


def test_hardware_data_does_not_substitute_for_science_workload():
    from v066_timing import build
    root=Path(__file__).resolve().parents[1]
    obs=json.loads((root/"docs"/"evidence"/"HARDWARE_TRIALS_v06_6.json").read_text())
    model=build(obs)
    assert model["observed"]["avg_frame_ms"]==pytest.approx(127.7952,abs=.0001)
    assert model["observed"]["fifo_transaction_sums_ms"][0]==pytest.approx(25.0074)
    assert model["full_direct_compat"] is None and model["scientific_speedup"] is None
    assert model["legacy_science"]["fast"]["group_ms"]==1100.


def test_gui_fixed_series_starts_from_confirmed_profile(tmp_path,monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QInputDialog
    from kpx_v063 import gui
    from test_v063 import operator_test_app
    from time import monotonic,sleep
    app=operator_test_app()
    monkeypatch.setattr(gui,"app_home",lambda:tmp_path/"gui")
    monkeypatch.setattr(gui,"QSettings",lambda *a:QSettings(str(tmp_path/"window.ini"),QSettings.Format.IniFormat))
    monkeypatch.setattr(QInputDialog,"getText",lambda *a:("3",True))
    monkeypatch.setattr(QInputDialog,"getItem",lambda *a:("5",True))
    def wait(window):
        end=monotonic()+15
        while window.future is not None and monotonic()<end:
            app.processEvents()
            window.poll()
            sleep(.006)
        assert window.future is None
    with captured_owner(tmp_path/"fixture",repeat=True) as (owner,peer,dial):
        window=gui.HardwareWindowV063()
        window.working=owner.working
        owner.stop=window.stop_event
        monkeypatch.setattr(window,"_new_owner",lambda:owner)
        window.show()
        window.connect_button.click()
        wait(window)
        assert window.series_button.isEnabled() and window.start_button.isEnabled()
        window.series_button.click()
        wait(window)
        assert window.details["completed"]==3 and window.series_button.isEnabled() and peer.shutters==3
        assert window.compare_button.isEnabled()
        window.close_button.click()
        wait(window)
        window.close()
