"""Scientific target, compatibility and frontend checks on autonomous sources."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from calibration_campaign import run_fast
from calibration_campaign.backend import Emulator
from calibration_campaign.campaign import _config_signature, _reference_spec
from calibration_campaign.interfaces import LegacyBackend, StopRequested
from calibration_campaign.settings import CURRENTS, Limits, Settings, prepare
from calibration_campaign.storage import Store, read_json


class V06ScientificTests(TestCase):
    def test_nominal_is_independent_and_maps_are_versioned(self):
        new = Settings(mode="fast")
        old = replace(new,nominal_bias_lsb=600)
        self.assertEqual(CURRENTS,(100,200,300,400,500,600))
        self.assertEqual(new.nominal_bias,300)
        self.assertEqual(old.nominal_bias,600)
        self.assertEqual(replace(new,legacy_protocol=True).nominal_bias,600)
        limits = Limits()
        prep = prepare(new,limits)
        physical_new,_ = _config_signature(new,limits,prep,"hardware",CURRENTS)
        physical_old,_ = _config_signature(old,limits,prep,"hardware",CURRENTS)
        self.assertNotEqual(physical_new,physical_old)
        self.assertEqual(_reference_spec(("CMP_D",400),new,limits,prep,"hardware"),
                         _reference_spec(("CMP_D",400),old,limits,prep,"hardware"))

    def test_targets_and_frozen_reference_for_all_currents(self):
        limits = Limits(pixels=((16,0),(17,0)),globals=tuple(range(570,581)),trims=(0,16,31),
                        pilot_points=3,query_points=3,verify_points=3,signal_points=3)
        with TemporaryDirectory() as root:
            initial = Settings(results_dir=root,generate_plots=False,enable_live_gui=False,
                               export_analysis_archive=False)
            for nominal in (300,600):
                settings = replace(initial,nominal_bias_lsb=nominal)
                stand = Emulator(prepare(settings,limits),settings,limits)
                path = run_fast(config=settings,backend=stand,limits=limits)
                doc = read_json(path/"metadata/protocol.json")
                self.assertEqual(doc["reference_bias"],nominal)
                with Store(path/"raw/campaign.sqlite",read_only=True) as db:
                    for comp in ("CMP_B","CMP_C","CMP_D"):
                        target = db.get(f"target/{comp}")[0]
                        self.assertEqual(target["reference_bias"],nominal)
                        for code in CURRENTS:
                            saved = db.get(f"map/{comp[-1]}{code}/initial")
                            if saved:
                                self.assertEqual(saved[0]["nominal"],target["nominal"])

    def test_legacy_keeps_native_connection_and_confirmed_shutter(self):
        from contextlib import contextmanager, nullcontext
        class Stand:
            def acquire(self, *args, **kwargs):
                return args,kwargs
        opened = []
        @contextmanager
        def native(prep,settings,limits,**options):
            opened.append((settings.exposure_us,options))
            yield Stand()
        settings = Settings(exposure_s=.012)
        limits = Limits()
        prep = prepare(settings,limits)
        stop = Event()
        selected = LegacyBackend(12000,0,16,True,stop)
        with patch("calibration_campaign.interfaces.open_stand",native), patch(
                "calibration_campaign.interfaces.physical_owner",lambda **_:nullcontext()):
            with selected.open(prep,settings,limits) as stand:
                self.assertEqual(stand.acquire("point")[0],("point",))
                stop.set()
                with self.assertRaises(StopRequested):
                    stand.acquire("next")
        self.assertEqual(opened,[(12000,{})])
        with self.assertRaises(ValueError):
            with replace(selected,confirmed=False).open(prep,settings,limits):
                pass


class V06QtTests(TestCase):
    def test_demo_start_apply_and_close_with_network_blocked(self):
        from PyQt6.QtWidgets import QApplication
        from calibration_campaign.hardware_gui import HardwareWindow
        app = QApplication.instance() or QApplication(["kpx-test"])
        with patch("socket.create_connection",side_effect=AssertionError("network not permitted")) as dial:
            window = HardwareWindow()
            window.show()
            app.processEvents()
            self.assertEqual(window.backend.currentData(),"SIMULATION")
            self.assertFalse(window.start_button.isEnabled())
            window.connect_button.click()
            window.apply_button.click()
            self.assertTrue(window.start_button.isEnabled())
            window.dl.setValue(20)
            self.assertFalse(window.start_button.isEnabled())
            window.apply_button.click()
            self.assertTrue(window.start_button.isEnabled())
            window.close_button.click()
            self.assertFalse(window.start_button.isEnabled())
            window.close()
            app.processEvents()
        dial.assert_not_called()
