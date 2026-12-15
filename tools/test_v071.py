"""Regression tests for the official physical route and cross-thread diagnostics."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import json
from zipfile import ZipFile

import numpy as np
import pytest

from backend_benchmark.demo import Synthetic
from calibration_campaign.backend import RAW_PRESENT, READ_ERROR, Frame
from calibration_campaign.storage import Store, read_json
from comparator_characterization.hardware import PIXEL_CODEC
from kpx_v063 import legacy, science_reference
from kpx_v063.diagnostics import DiagnosticRun
from mgpd_direct.matrix import lfsr_sequence


def fixture_reference(monkeypatch,stop,*,fail_at=0):
    from backend_benchmark import acquire, plan
    selected=tuple((col,row) for col in (17,20,25,28) for row in (1,5,11,22))
    def preflight(**options):
        return plan.preflight(**(options|dict(pixels=selected)))
    monkeypatch.setattr(acquire,"preflight",preflight)
    monkeypatch.setattr(science_reference,"preflight",preflight)
    class Fixture:
        hardware_profile=dict(backend="LEGACY",origin="fixture_offline")
        stock=dict(source="fixture_offline",matrix_sha256="preserved")
        calls=[]
        sessions=0

        @contextmanager
        def open(self,prep,settings,limits,*,profiler):
            self.sessions+=1
            native=SimpleNamespace()
            for name in ("initialize_standard_configuration","configure_window","set_threshold","program_trim_map",
                         "program_scurve_pixel_configuration","program_noise_pixel_configuration",
                         "configure_test_pulse_amplitude"):
                setattr(native,name,lambda:None)
            native._current_pixel_configs={}
            words=np.array(lfsr_sequence(),dtype="<u2")
            with Synthetic(seed=813).open(prep,settings,limits) as synthetic:
                def shot(mode,upper,trim,code,pixels,**options):
                    self.calls.append((mode,code,tuple(trim),options.get("signal",False)))
                    if fail_at and len(self.calls)==fail_at:
                        raise ConnectionError("OFFLINE fixture interrupted")
                    f=synthetic.acquire(mode,upper,trim,code,pixels,**options)
                    cell=tuple(p for p in limits.pixels if p not in prep["masked"])
                    tile=set(options.get("tile",()))
                    native._current_pixel_configs.update({
                        p:PIXEL_CODEC.pack(dict(PX_CMPB_TR=t,PX_GAIN=4,PX_MASK=int(not tile or p in tile),
                                               PX_TST_EN=int(p in tile)))
                        for p,t in zip(cell,trim)
                    })
                    profiler.command(b"GET_SHOT\r\n",0.000001,True,b"OK\r\n",0)
                    return Frame(f.count,words[f.count],f.flags|RAW_PRESENT,f.details)
                yield SimpleNamespace(stand=SimpleNamespace(native=native),acquire=shot)
    backend=Fixture()
    backend.stop=stop
    return backend


def test_science_reference_resume_and_dynamic_maj(tmp_path,monkeypatch):
    backend=fixture_reference(monkeypatch,Event(),fail_at=18)
    seen=[]
    with pytest.raises(ConnectionError,match="fixture interrupted"):
        science_reference.run_reference(tmp_path,"QUICK",backend,lambda *r:seen.append(r))
    with Store(tmp_path/"pilot/raw/campaign.sqlite",read_only=True) as db:
        assert db.present("P0001")
    assert read_json(tmp_path/"reference.json")["state"]=="interrupted"
    paid=list(backend.calls[:-1])
    output=science_reference.run_reference(tmp_path,"QUICK",backend,lambda *r:seen.append(r))
    assert output.is_file() and backend.sessions==2
    assert backend.calls[18]!=paid[0]
    assert read_json(tmp_path/"reference.json")["state"]=="complete"
    plan=read_json(tmp_path/"study/plan.json")
    assert [b["backend"] for b in plan["blocks"]]==["LEGACY","LEGACY"]
    assert {p["test"] for points in plan["rounds"] for p in points}=={f"T0{i}" for i in range(1,7)}
    assert len({c[1] for c in backend.calls})>100
    assert any(c[0][1]==100 for c in backend.calls) and any(c[3] for c in backend.calls)
    cal=read_json(tmp_path/"calibration/calibration.json")
    assert cal["frames"]==62 and cal["supported"]>=5
    assert len(set(cal["selected_num"]))>1
    assert read_json(output.parent/"summary.json")["comparatives"]=={}
    assert "Оба блока получены через LEGACY" in output.read_text()


def test_reference_runs_each_requested_profile(tmp_path,monkeypatch):
    for name in ("STANDARD","EXTENDED"):
        backend=fixture_reference(monkeypatch,Event())
        output=science_reference.run_reference(tmp_path/name,name,backend,lambda *_:None)
        assert backend.sessions==1 and output.is_file()
        assert read_json(output.parent/"summary.json")["profile"]==name


def test_capture_context_crosses_legacy_worker(tmp_path,monkeypatch):
    from test_v063 import WORKING, WorkingMatrix
    import numpy as np
    run=DiagnosticRun(tmp_path,profile=dict(version="v07.1",interface="LEGACY",mode="fast"),working=None)
    stock=dict(ipv4="10.3.69.106",matrix_sha256=WORKING.digest,pol=0,dac_code_dl=16)
    opened=[]
    class Profiler:
        def command(self,*args):
            opened.append(args)
        def interval(self,*args):
            pass
    @contextmanager
    def open_stand(prepared,settings,limits,*,profiler,**kwargs):
        def acquire(*args,**kwargs):
            profiler.command(b"GET_SHOT\r\n",.1,True,b"OK\r\n",0)
            profiler.command(b"GET_PIXEL ROW=0 COL=16\r\n",.05,True,b"ERROR\r\n",0)
            return Frame(np.array([1]),np.array([65535]),np.array([READ_ERROR]),{})
        yield SimpleNamespace(native=SimpleNamespace(client=None),acquire=acquire)
    monkeypatch.setattr(legacy,"open_stand",open_stand)
    monkeypatch.setattr(legacy,"physical_owner",lambda **kw:nullcontext())
    monkeypatch.setattr(legacy,"compare_registers",lambda *_:None)
    from dataclasses import make_dataclass
    config=make_dataclass("Configuration",[("main_fclk_mhz",int),("measurement_fclk_mhz",int)])
    def checked_dispatch(backend):
        with backend.open({"config":config(100,5)},SimpleNamespace(exposure_us=10000),None,profiler=Profiler()) as stand:
            stand.acquire(("CMP_B",300),200,(16,),552,((16,0),),signal=True)
    with run.scope():
        backend=legacy.SnapshotLegacy(working=WorkingMatrix(WORKING,{}),stock=stock,stop=Event())
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(ConnectionError) as failed:
                pool.submit(checked_dispatch,backend).result()
        archive,report=run.archive(failed.value,Path.cwd())
    assert len(opened)==2 and report["measurement_point"]["global_code"]==552
    assert report["exchange"]["command"].startswith("GET_PIXEL")
    with ZipFile(archive) as z:
        assert any(p.endswith("partial_frame.npz") for p in z.namelist())
        assert "checked_dispatch" in json.loads(z.read("incident.json"))["traceback"]


def test_gui_direct_selection_runs_direct_campaign_without_receipt(tmp_path,monkeypatch):
    from calibration_campaign import campaign
    from kpx_v063 import gui
    from test_v063 import WORKING, WorkingMatrix, operator_test_app
    from PyQt6.QtCore import QSettings
    app=operator_test_app()
    monkeypatch.setattr(gui,"app_home",lambda:tmp_path/"gui")
    monkeypatch.setattr(gui,"QSettings",lambda *a:QSettings(str(tmp_path/"window.ini"),QSettings.Format.IniFormat))
    check={}
    backend=SimpleNamespace(kind="direct_fixture")
    monkeypatch.setattr(campaign,"execute",lambda mode,**kw:check.update(kw) or tmp_path)
    w=gui.HardwareWindowV063()
    try:
        w.working=WorkingMatrix(WORKING,{})
        w.backend.setCurrentIndex(w.backend.findData("DIRECT_FAST"))
        monkeypatch.setattr(w,"submit_legacy",lambda *a,**kw:pytest.fail("DIRECT routed to LEGACY"))
        def dispatch(operation,success=None,**kw):
            operation(SimpleNamespace(backend=lambda:backend),w.request())
        monkeypatch.setattr(w,"_submit_direct_operation",dispatch)
        w.update()
        assert w.start_button.isEnabled() and w.spatial_button.isEnabled()
        w.start_button.click()
        assert check["backend"] is backend and w.backend.currentData()=="DIRECT_FAST"
    finally:
        w.close()


def test_quick_simulation_uses_all_three_labels_twice(tmp_path):
    study=tmp_path/"simulation"
    output=science_reference.run_simulated_study(study,"QUICK",Event(),lambda *_:None)
    result=read_json(output.parent/"summary.json")
    assert result["origin"]=="synthetic"
    assert [b["backend"] for b in result["blocks"]]==[
        "LEGACY","DIRECT_COMPAT","DIRECT_COMPAT","DIRECT_FAST","DIRECT_FAST","LEGACY"]
    assert set(result["comparatives"])=={"DIRECT_COMPAT","DIRECT_FAST"}
    for mode in ("LEGACY","DIRECT_COMPAT","DIRECT_FAST"):
        report=read_json(study/"calibration"/mode/"calibration.json")
        assert report["frames"]==62


def test_official_cfg_commit_checks_all_words_and_ready(tmp_path,monkeypatch):
    from test_v063 import WORKING, WorkingMatrix
    from mgpd_direct.registers import Status
    from calibration_campaign.storage import read_json
    monkeypatch.setattr(legacy.Path,"home",staticmethod(lambda:tmp_path))
    monkeypatch.setattr(legacy,"physical_owner",lambda **kw:nullcontext())
    events=[]
    class Client:
        def set_pixel_cfg(self,row,col,value):
            events.append((row,col,value))
            return True

        def write_pixel_cfg_to_chip(self):
            assert marker.is_file() and len(events)==1024
            events.append("commit")
            return True
    monkeypatch.setattr(legacy,"MGPDClient",lambda **kw:nullcontext(Client()))
    monkeypatch.setattr(legacy,"compare_registers",lambda *_:None)
    marker=tmp_path/".mgpd-direct-r02"/"10.3.69.106.unverified.json"
    stock=dict(ipv4="10.3.69.106",matrix_sha256=WORKING.digest,dcr_sha256="fixture",
               kipix_image="1234",omr="fixture")
    view=WorkingMatrix(WORKING,{})
    def verify(*_):
        assert events[-1]=="commit"
        return Status(0x01550200)
    monkeypatch.setattr(legacy,"verify_cfg_ready",verify)
    path=tmp_path/"result"
    result=legacy.commit_working_cfg(view,stock,path)
    assert result==read_json(path/"result.json")
    assert len(events)==1025 and not marker.exists()
    assert tuple(word for _,_,word in events[:1024])==WORKING.words

    events.clear()
    def unknown(*_):
        raise ConnectionError("OFFLINE ICR timeout")
    monkeypatch.setattr(legacy,"verify_cfg_ready",unknown)
    with pytest.raises(ConnectionError):
        legacy.commit_working_cfg(view,stock,tmp_path/"uncertain")
    assert marker.is_file() and events[-1]=="commit"
