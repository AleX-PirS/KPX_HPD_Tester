"""KPX v06 integration exercised only on local socket-pair fixtures."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from calibration_campaign import run_full_single
from calibration_campaign.direct_setup import DirectSetup
from calibration_campaign.interfaces import LegacyBackend, StopRequested, select_backend
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store, read_json
from mgpd_direct.kpx import Controls, DirectOwner
from mgpd_direct.matrix import decode_lfsr
from mgpd_direct.probes import drive_probe
from mgpd_direct.protocol import SafetyError
from mgpd_direct.registers import dcr_with_dl
from mgpd_direct.sequence_plan import CANDIDATE_25_5, RunOptions

import test_adaptive_r04 as adaptive
import test_sequence as fixture


class DirectV06Tests(TestCase):
    def setUp(self):
        fixture.CommissionTests.setUp(self)
        self.owner = self.root/".mgpd-direct-r02"
        self.addCleanup(patch.stopall)
        patch.object(Path,"home",return_value=self.root).start()
        self.limits = Limits(pixels=((16,0),(17,0)), globals=tuple(range(570,581)),trims=(0,16,31),
                             pilot_points=3,query_points=3,verify_points=3,signal_points=3)
        self.settings = replace(Settings(),chip_id="SIMULATED_BAGET",single_comparator="CMP_D",
                                results_dir=str(self.root/"campaign-results"),reference_policy="refresh",
                                generate_plots=False,enable_live_gui=False,export_analysis_archive=False,
                                reference_global_code_min=570,reference_global_code_max=580,
                                reference_anchor_expand=False)
        self.stop = Event()

    approve = fixture.CommissionTests.approve
    start = fixture.CommissionTests.start
    plan = fixture.CommissionTests.plan
    grant = fixture.CommissionTests.grant
    qualify = adaptive.AdaptiveTests.qualify

    def driver(self, mode="DIRECT_COMPAT"):
        return DirectOwner(work=self.work.path,mode=mode,authorized=True,stop=self.stop)

    def test_choice_and_readback_masks(self):
        self.assertIsInstance(select_backend("LEGACY",confirmed=True),LegacyBackend)
        self.assertEqual(select_backend("SIMULATION").kind,"emulator")
        for mode in ("DIRECT_COMPAT","DIRECT_FAST"):
            self.assertEqual(select_backend(mode,work=self.work.path).mode,mode)
        old = bytes(range(14))
        old = old[:3]+bytes((0xC2,))+old[4:]
        self.assertEqual(dcr_with_dl(old,16),old[:3]+bytes((0xD0,))+old[4:])
        with patch("socket.create_connection") as dial, self.assertRaises(SafetyError):
            self.driver().connect()
        dial.assert_not_called()

    def test_single_pair_polarity_dl_exposure_and_explicit_restore(self):
        self.qualify()
        self.grant("gpio:POL",[1])
        self.grant("dcr:DL",[16])
        self.grant("shutter:duration_us",[12000])
        with adaptive.adaptive_peer() as (peer,dial):
            driver = self.driver()
            state = driver.connect()
            self.assertEqual(state["pol"],0)
            self.assertEqual(peer.pol,0)
            self.assertFalse(peer.cfg)
            self.assertFalse(peer.i2c)
            with self.assertRaisesRegex(SafetyError,"clock:"):
                driver.apply(Controls(),RunOptions(clocks=CANDIDATE_25_5))
            self.assertFalse(peer.cfg)
            profile = driver.apply(Controls(1,16,12000),RunOptions())
            self.assertEqual(driver.status()["pol"],1)
            self.assertEqual(peer.dcr,dcr_with_dl(fixture.DCR,16))
            self.assertEqual(profile["shutter_us"],12000)
            self.assertEqual(len(driver.control_frame()["fifo_sha256"]),3)
            driver.close()
            self.assertEqual(dial.call_count,2)
            self.assertIn(b"SET_PINS SHUTTER 1 TIME 12000000\r\n",peer.rx)
            self.assertEqual(peer.pol,0)
            self.assertEqual(peer.dcr,fixture.DCR)
            self.assertNotIn(b"GOODBYE\r\n",peer.rx)
            self.assertFalse(any(line.startswith((b"SET_PINS RESET",b"SET_PINS POR",b"SET_PINS POWER"))
                                 for line in peer.rx))

    def test_dynamic_campaign_and_stop_at_owner_boundary(self):
        self.qualify()
        self.grant("dcr:DL",[16])
        with adaptive.adaptive_peer() as (peer,dial), redirect_stdout(StringIO()):
            owner = self.driver()
            owner.connect()
            owner.apply(Controls(),RunOptions())
            backend = owner.backend()
            self.stop.set()
            with backend.open(prepare(self.settings,self.limits),self.settings,self.limits) as stand:
                with self.assertRaises(SafetyError):
                    owner.apply(Controls(),RunOptions())
                with self.assertRaises(StopRequested):
                    stand.acquire(("CMP_D",300),512,(16,16),575,self.limits.pixels)
            self.assertFalse(peer.shots)
            self.stop.clear()
            path = run_full_single(config=self.settings,limits=self.limits,backend=backend,currents=(300,))
            with Store(path/"raw/campaign.sqlite",read_only=True) as db:
                self.assertIn("reference/D300",db.names("reference/"))
            doc = read_json(path/"metadata/campaign.json")
            self.assertEqual(doc["hardware_profile"]["backend"],"DIRECT_COMPAT")
            self.assertEqual(doc["nominal_bias_lsb"],300)
            self.assertTrue(doc["hardware_sessions"])
            self.assertGreater(len(peer.shots),30)
            owner.close()
            self.assertEqual(dial.call_count,2)
            self.assertEqual(bytes(peer.kipix),adaptive.KIPIX)

    def test_partial_fifo_stops_legacy_lock_and_resume_after_review(self):
        self.qualify()
        self.grant("dcr:DL",[16])
        with adaptive.adaptive_peer(fault="partial_fifo") as (peer,dial), redirect_stdout(StringIO()):
            owner = self.driver()
            owner.connect()
            owner.apply(Controls(),RunOptions(mode="DIRECT_FAST"))
            backend = owner.backend()
            settings = self.settings
            with self.assertRaises((EOFError, OSError)):
                run_full_single(config=settings,limits=self.limits,backend=backend,currents=(300,))
            self.assertTrue(peer.dropped)
            self.assertEqual(dial.call_count,2)
            with self.assertRaises((EOFError,OSError)):
                owner.close()
        self.assertTrue(self.work.status()["recovery_required"])
        from calibration_campaign.hardware_owner import physical_owner
        with self.assertRaisesRegex(RuntimeError,"восстановление"):
            with physical_owner(legacy=True):
                pass
        path, = (Path(self.settings.results_dir)/"campaigns").iterdir()
        self.qualify(recovery=True)
        self.grant("dcr:DL",[16])
        with adaptive.adaptive_peer() as (peer,dial), redirect_stdout(StringIO()):
            owner = self.driver("DIRECT_FAST")
            owner.connect()
            owner.apply(Controls(),RunOptions(mode="DIRECT_FAST"))
            backend = owner.backend()
            original = read_json(path/"metadata/campaign.json")
            self.assertEqual(backend.kind,original["source"])
            output = run_full_single(config=self.settings,limits=self.limits,backend=backend,
                                     currents=(300,),resume_from=path)
            owner.close()
            self.assertEqual(dial.call_count,2)
            self.assertEqual(output,path)
            final = read_json(path/"metadata/campaign.json")
            self.assertEqual(final["acquisition_status"],"complete")
            self.assertEqual(len(final["hardware_sessions"]),2)

    def test_saved_setup_preserves_orthogonal_options(self):
        path = self.root/"setup.json"
        setup = DirectSetup(Controls(1,32,12000),RunOptions(mode="DIRECT_FAST",omit_50ms=True))
        setup.save(path)
        self.assertEqual(DirectSetup.load(path),setup)

    def test_exact_clock_grant_is_used_for_full_fifo(self):
        self.qualify()
        self.grant("dcr:DL",[16])
        self.grant(f"clock:{CANDIDATE_25_5.digest}")
        with adaptive.adaptive_peer() as (peer,dial):
            owner = self.driver()
            owner.connect()
            applied = owner.apply(Controls(),RunOptions(clocks=CANDIDATE_25_5))
            self.assertEqual(applied["clocks"]["exposure"],25)
            self.assertIsNone(applied["fclk_measured_mhz"])
            owner.control_frame()
            owner.close()
            self.assertEqual(dial.call_count,2)
            self.assertIn(b"SPI READ CMD 85 ADDR 4660 SIZE 2048 FRQ 5 MHz\r\n",peer.rx)

    def test_clock_probe_requires_positive_driven_mifi_words(self):
        payload = fixture.MAP.update_owned({(0,16):fixture.MAP.words[16] | 0x500})
        raw = next(word for word in range(1,65536) if decode_lfsr(word)[0] == 42)
        shots = []
        engine = SimpleNamespace(snapshot=payload,expected_kipix=adaptive.KIPIX,
                                 switch_options=lambda _:None, apply_kipix=lambda **_:None,
                                 restore=lambda *_,**__:None)
        def acquire(*,stimulus):
            shots.append(stimulus)
            words = [65535]*1024
            if stimulus:
                words[16] = raw
            return SimpleNamespace(words=(words,)*3, metadata={
                "attempt_id":str(len(shots)),"buffer_sha256":["fake"]*3,"config_uploaded":True})
        engine.acquire = acquire
        outcome = drive_probe("25_5",known_signal=True)(engine,None)["probe"]
        self.assertEqual(shots,[False,True,False,True])
        self.assertTrue(outcome["positive_in_both_arms"])
        self.assertEqual([row["positive_signal_words"] for row in outcome["frames"]],[None,3,None,3])
