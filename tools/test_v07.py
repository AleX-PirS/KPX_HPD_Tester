"""v07 physical workflow regression, using a local socket-pair peer only."""

import json
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from calibration_campaign.storage import read_json, write_json
from kpx_v063.diagnostics import DiagnosticRun, WireJournal
from kpx_v063.preconfigured import capture_series
from kpx_v063.session import UNCERTAIN
from kpx_v063.vendor import start_vendor
from mgpd_direct.engine import PhysicalFrame
from mgpd_direct.protocol import SafetyError
from test_v065 import captured_owner


ROOT=Path(__file__).resolve().parents[1]
PROFILE=dict(version="v07",interface="DIRECT_FAST",mode="fast")


def test_1000_frames_sticky_clear_and_exact_init(tmp_path):
    with captured_owner(tmp_path,repeat=True,sticky=True,stop=Event()) as (owner,peer,dial):
        owner.connect()
        started=monotonic()
        result=capture_series(owner,1000,5,fast_poll=True)
        assert result["completed"]==1000 and not result["stopped"]
        assert dial.call_count==2 and peer.shutters==peer.crw_stops==1000
        assert peer.read_order==[85,86,87]*1000
        pulses=[body.hex() for _,_,body in peer.tx_writes]
        assert pulses==["00024044"]+["00045501","0002550b","00024044"]*999
        frames=tuple(owner._out.glob("*.frame"))
        assert len(frames)==1000 and all(PhysicalFrame.load(p).metadata["icr_after"]=="0x01550000" for p in frames)
        assert all(b"GOODBYE" not in p and b"WRITE CMD 120 " not in p for p in peer.rx)
        assert peer.matrix==owner.working.matrix.words and not owner._marker.exists()
        assert (owner._out/"wire.jsonl.00000001.gz").exists()
        print(f"v07 sticky-clear replay: 1000 frames in {monotonic()-started:.3f} s")


def mark(owner,**extra):
    write_json(owner._marker,dict(schema=UNCERTAIN,source="preconfigured_background",profile=owner._stock,
               pins=owner._diagnosis["pins"],matrix_sha256=owner.working.matrix.digest,sclk_mhz=5)|extra)


@pytest.mark.parametrize("initial,writes,method", [
    (0x01550000, [],"verified_idle"),
    (0x0B550400,["0002550b"],"complete_counter_clear"),
])
def test_counter_only_recovery(tmp_path,initial,writes,method):
    with captured_owner(tmp_path,repeat=True,sticky=True) as (owner,peer,_):
        owner.connect()
        mark(owner)
        peer.icr=initial
        steps=[]
        report=owner.recover(automatic=True,progress=steps.append)
        assert not report["recovery_required"] and report["preconfigured_series_available"]
        assert [p.hex() for _,_,p in peer.tx_writes]==writes
        assert read_json(owner._out/"recovery.json")["method"]==method
        assert steps[0].endswith("GPIO") and not owner._marker.exists()


@pytest.mark.parametrize("initial,extra", [
    (0x0B550401,{}),
    (0x0B550400,{"recovery_init_dispatched":True}),
    (0x0B550400,{"profile":"different"}),
    (0x01550000,{"source":"LEGACY_LOCAL"}),
])
def test_preserve_uncertain_marker_without_writes(tmp_path,initial,extra):
    with captured_owner(tmp_path,repeat=True,sticky=True) as (owner,peer,_):
        owner.connect()
        mark(owner,**extra)
        before=owner._marker.read_bytes()
        peer.icr=initial
        with pytest.raises(SafetyError):
            owner.recover(automatic=True)
        assert owner._marker.read_bytes()==before and peer.tx_writes==[]


def test_transport_archive_preserves_actual_command_fifo_and_traceback(tmp_path):
    with captured_owner(tmp_path,repeat=True,fault="short_fifo") as (owner,peer,_):
        run=DiagnosticRun(tmp_path,profile=PROFILE,working=owner.working)
        with run.scope():
            owner.connect()
            with pytest.raises(Exception) as failed:
                capture_series(owner,2,5)
            path,report=run.archive(failed.value,ROOT)
    assert report["operation"]=="Чтение FIFO MID"
    assert "CMD 86" in report["exchange"]["command"] and report["icr"]=="0x04400200"
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        incident=json.loads(archive.read("incident.json"))
        assert "Traceback" in incident["traceback"]
        segments=[name for name in archive.namelist() if name.endswith("/wire.jsonl")]
        assert any(b"535049205245414420434d44203836" in archive.read(name) for name in segments)
        assert any(name.endswith("/adopted_matrix.json") for name in archive.namelist())


def test_legacy_archive_keeps_received_bytes_and_database(tmp_path):
    import sqlite3
    work=tmp_path/"Каталог с пробелами"
    (work/"raw").mkdir(parents=True)
    (work/".env").write_text("PRIVATE_TOKEN=never-copy")
    conn=sqlite3.connect(work/"raw"/"campaign.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE confirmed (shot INT)")
    conn.execute("INSERT INTO confirmed VALUES (2)")
    conn.commit()
    run=DiagnosticRun(tmp_path,profile=PROFILE|dict(interface="LEGACY"),working=None)
    run.attach(work)
    run.command(b"SET_PIXEL_CFG ROW=0 COL=16 0x12345678\r\n",.05,True,b"OK\r\n",0)
    run.command(b"GET_SHOT\r\n",.25,True,b"ERROR\r\n",0)
    try:
        try:
            raise OSError("GET_SHOT rejected, password=must-not-copy")
        except OSError as error:
            path,report=run.archive(error,ROOT)
    finally:
        conn.close()
    assert report["exchange"]["command"]=="GET_SHOT" and report["legacy_matrix_delta"][16]==[None,0x12345678]
    assert "must-not-copy" not in report["traceback"]
    with ZipFile(path) as archive:
        assert not any(name.endswith(".env") for name in archive.namelist())
        db=next(name for name in archive.namelist() if name.endswith("campaign.sqlite"))
        restored=tmp_path/"recovered.sqlite"
        restored.write_bytes(archive.read(db))
        with sqlite3.connect(restored) as snapshot:
            assert snapshot.execute("SELECT shot FROM confirmed").fetchone()==(2,)
        assert any(b"4552524f520d0a" in archive.read(name)
                   for name in archive.namelist() if name.endswith("wire.jsonl"))


def test_wire_retains_all_segments(tmp_path):
    import gzip
    path=tmp_path/"wire.jsonl"
    log=WireJournal(path,limit=55)
    for n in range(10):
        log.append(dict(n=n,payload="x"*25))
    payloads=[gzip.decompress(p.read_bytes()) for p in sorted(tmp_path.glob("wire.jsonl.*.gz"))]
    payloads.append(path.read_bytes())
    assert [json.loads(row)["n"] for data in payloads for row in data.splitlines()]==list(range(10))


def test_vendor_path_with_spaces_and_cyrillic(tmp_path):
    path=tmp_path/"Каталог УПО"/"MGPDLab 2.05.exe"
    path.parent.mkdir()
    path.write_bytes(b"fixture")
    with patch("kpx_v063.vendor.platform.system",return_value="Windows"), \
         patch("kpx_v063.vendor.process_identity",side_effect=[None,(300,1.0)]), \
         patch("kpx_v063.vendor.subprocess.Popen") as launch:
        launch.return_value.pid=300
        assert start_vendor(path)==(300,None)
        assert start_vendor(path)==(300,1.0)
    launch.assert_called_once_with([str(path)],cwd=str(path.parent),shell=False)


def test_gui_failure_keeps_archive_and_worker_trace(tmp_path,monkeypatch):
    pytest.importorskip("PyQt6")
    from kpx_v063 import gui
    from test_v063 import operator_test_app
    app=operator_test_app()
    monkeypatch.setattr(gui,"app_home",lambda:tmp_path)
    widget=gui.HardwareWindowV063()
    try:
        def fail():
            from kpx_v063.diagnostics import current
            current().command(b"GET_SHOT\r\n",.1,True,b"ERROR\r\n",0)
            raise IOError("fixture worker fault")
        widget.submit(fail)
        deadline=monotonic()+10
        while widget.future is not None and monotonic()<deadline:
            app.processEvents()
            widget.poll()
        assert widget.future is None and widget.last_diagnostic.is_file()
        assert widget.archive_button.isEnabled() and "GET_SHOT" in widget.diagnostic_text.toPlainText()
    finally:
        widget.close()


def test_legacy_recovery_restores_existing_api_profile(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from kpx_v063 import legacy
    from mgpd_direct.registers import CHIP_ID, DCR, ICR, KIPIX, KIPIX_DACS, OMR
    from test_adaptive_r04 import KIPIX as SAMPLE_KIPIX
    from test_v063 import WORKING, WorkingMatrix

    registers={CHIP_ID.address:bytes.fromhex("02eeffc0"),DCR.address:bytes.fromhex("10171e103300ae022802d7016601"),
               ICR.address:bytes.fromhex("00005501"),OMR.address:bytes.fromhex("400000000800"),KIPIX.address:SAMPLE_KIPIX}
    values={base+i:value for base,raw in registers.items() for i,value in enumerate(raw)}
    staged=[]
    commits=[]
    class Client:
        read_byte=staticmethod(values.get)
        set_ctrl=staticmethod(lambda level:level==0)

        def write_byte(self,value,address):
            values[address]=value
            return True

        def set_pixel_cfg(self,row,col,value):
            staged.append((row,col,value))
            return True

        def write_pixel_cfg_to_chip(self):
            assert read_json(marker)["recovery_cfg_dispatched"]
            commits.append(True)
            values[ICR.address+1]=2
            return True

    client=Client()
    monkeypatch.setattr(legacy,"MGPDClient",lambda **kwargs:nullcontext(client))
    monkeypatch.setattr(legacy,"physical_owner",nullcontext)
    working=WorkingMatrix(WORKING,{"applied_state_verified":False})
    expected=legacy.read_profile(client)|dict(matrix_sha256=WORKING.digest)
    marker=tmp_path/"work.unverified.json"
    write_json(marker,legacy.legacy_marker(expected))
    changed=KIPIX_DACS["DAC_CMP_BIAS_LSB"]
    values[changed]^=1
    result=legacy.recover_local_legacy(marker,working,tmp_path/"recovery")
    assert result["method"]=="official_legacy_profile" and not marker.exists() and len(commits)==1
    assert len(staged)==1024 and tuple(word for _,_,word in staged)==WORKING.words
    assert values[changed]==SAMPLE_KIPIX[changed-KIPIX.address]

    write_json(marker,legacy.legacy_marker(expected)|dict(recovery_cfg_dispatched=True))
    with pytest.raises(SafetyError,match="Предыдущая запись"):
        legacy.recover_local_legacy(marker,working,tmp_path/"second")
    assert marker.exists() and len(commits)==1
