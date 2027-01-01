"""Orchestration shared by the independent runners and the complete campaign."""

from contextlib import nullcontext, suppress
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import math
import os
import socket
import shutil
import time
from types import SimpleNamespace

import numpy as np

import EO_cfg
from comparator_characterization.injection import build_injection_groups
from .adaptive_noise import AdaptiveNoiseScanner, StopRule
from .adaptive_scurve import AdaptiveScurveScanner
from .scurve_v05 import ScurveScanner
from .backend import backend_context
from .pipeline import pipeline
from .reference import REFERENCE_OPTIONS, ReferencePlan, legacy_settings, study_anchor
from .counting import Counts, maj_table, nearest_candidates, pick_target, point_grid, rank
from .scans import (FEATURES, FIT_OK, Replay, Scanner, load_profile, noise_features, spread,
                    transition_features)
from .settings import (BUDGETS, CURRENTS, FULL, ROOT, SCHEMA, SPECS, Limits, Settings,
                       full_plan, prepare, result_root, MEASUREMENT_PROTOCOL, RUNTIME_OPTIONS,
                       SOFTWARE_VERSION, SCIENTIFIC_METHOD, THRESHOLD_ESTIMATOR,
                       V04_NOISE_ESTIMATOR, V04_OPTIONS, V05_OPTIONS, HISTORICAL_BIAS_LSB)
from .storage import References, Store, digest, fresh_id, lock, read_json, sha256, utc, write_json, write_progress_json, ProgressPublisher
from .strategies import (ABLATIONS, NEURAL, STAT_MODELS, Coordinate, Models, Query,
                         estimate_coordinate, trajectory, current_model_context)

DEPENDENCIES = {
    "pilot": [], "fast": ["pilot"], "current_selection": ["fast"],
    "reference": [], "statistical": ["pilot", "reference"],
    "neural": ["statistical"], "verification": ["maps"],
    "scurves": ["maps"], "analysis": ["saved_data"],
}


def key(mode):
    return mode[0][-1] + str(mode[1])


def _finite(x):
    return float(x) if math.isfinite(float(x)) else None


def _lut_hashes(prep):
    return {k: sha256(v.source_path) for k,v in {**prep["thresholds"],**prep["references"]}.items()}


def _physical_reference_spec(mode, settings, limits, prep, backend_kind, hashes=None):
    spec = SPECS[mode[0]]
    fixed = spec.fixed_threshold_codes(prep["upper"][mode[0]])
    defaults = dict(EO_cfg.DEFAULT_FIELD_VALUES)
    for name in ("DAC_CMP_A","DAC_CMP_B","DAC_CMP_C","DAC_CMP_D"):
        defaults.pop(name,None)
    defaults.update(DAC_CMP_VB5=limits.vb5, DAC_CMP_BIAS_LSB=mode[1],
                    DAC_CMP_BIAS_LSB_TR=limits.bias_tr)
    hashes = _lut_hashes(prep) if hashes is None else hashes
    result = dict(schema=SCHEMA, chip_id=settings.chip_id, comparator=mode[0], window=spec.name,
                counter=spec.inferred_counter_key, fixed_thresholds=fixed, eo=defaults,
                pixels=[list(p) for p in limits.pixels], masked=[list(p) for p in prep["masked"]],
                grid_global=list(limits.globals), grid_local=list(limits.trims),
                repeats=settings.full_repeats, exposure_s=settings.exposure_s,
                settling_s=settings.threshold_settling_s, injection="disabled",
                measurement_fclk_mhz=prep["config"].measurement_fclk_mhz,
                main_fclk_mhz=prep["config"].main_fclk_mhz, pixel_gain=limits.gain,
                pixel_preset=prep["document"]["pixel_preset"],
                decoder="native/LFSR16/left/stops_at_maximum",
                decoder_hash=sha256(ROOT/"lfsr_decoder.py"),
                lut={k: v for k,v in hashes.items() if k.startswith("DAC_CMP_")},
                bad_pixel_file=sha256(prep["bad_pixel_mask"]) if prep["bad_pixel_mask"] and not settings.version8 else None,
                source=backend_kind)
    if settings.fixed_clock_profile:
        result.update(exposure_s=settings.point_exposure_s(None,False), signal_exposure_s=settings.exposure_s, voltage_model=settings.voltage_model)
    if settings.version8:
        result.update(release="v10.2", sclk_mhz=settings.clock_sclk_mhz,
                      sample_id=settings.sample_id,sensor_material=settings.sensor_material,
                      sensor_bias_v=settings.sensor_bias_v,temperature_c=settings.temperature_c)
    if prep.get("hardware_signature"):
        result["hardware_profile"] = prep["hardware_signature"]
    return result


def _reference_spec(mode, settings, limits, prep, backend_kind, hashes=None):
    spec = _physical_reference_spec(mode,settings,limits,prep,backend_kind,hashes)
    plan = ReferencePlan.from_settings(settings,limits)
    spec.update(grid_global=list(plan.codes),grid_local=list(plan.trims),repeats=plan.repeats)
    if _adaptive_noise(settings):
        spec["reference_protocol"] = dict(
            plan.signature(),revision="noise-v04",
            complete=StopRule(settings.noise_tail_points,settings.noise_guard_mv).contract(),
            individual=settings.noise_individual_pixel_completion,
            early=settings.noise_early_scan_termination,
            retry_limit=settings.frame_retry_limit,estimator=V04_NOISE_ESTIMATOR,
            **({"noise_start_policy":settings.noise_start_policy} if settings.noise_start_policy!="full" else {}))
    elif not plan.historical_fixed(limits):
        spec["reference_protocol"] = plan.signature()
    return spec


def _adaptive_noise(settings):
    return settings.noise_policy=="adaptive" and not settings.legacy_protocol


class Campaign:
    def __init__(self, path, root, doc, store, backend, prep, settings, limits):
        self.path, self.root, self.doc, self.store = path, root, doc, store
        self.settings, self.limits, self.prep, self.backend = settings, limits, prep, backend
        self.refs = References(root)
        self.scanner = Scanner(backend,store,prep,settings,limits,self.progress,campaign_id=doc["id"])
        self.pixels = self.scanner.pixels
        if not self.pixels:
            raise ValueError("Все пиксели маскированы")
        self.base = np.full(len(self.pixels),16)
        self._models = None
        self.started = time.monotonic()
        self.progress_stores = {store.path: store}
        self.saved_before_session = store.physical_count()
        self.reference_points = None
        self.reference_progress = None
        self._last_progress_emit=0.
        self._last_progress_name=None
        self._progress_publisher=None
        self.reference_hashes = _lut_hashes(prep)

    @property
    def models(self):
        if self._models is None:
            self._models = Models()
        return self._models

    def save(self):
        self.store.flush()
        write_json(self.path/"metadata"/"campaign.json",self.doc)

    def stage(self, name, function, *args):
        if self.doc["stages"].get(name, {}).get("status") == "complete":
            if name.startswith("reference/"):
                return function(*args)
            return
        self.check_storage(self.store.path)
        stage_start=time.monotonic()
        self.active_stage=(name,stage_start)
        self.doc["stages"][name] = dict(status="running", utc=utc())
        self.save()
        print(f"[{self.path.name}] {name}",flush=True)
        try:
            result = function(*args)
        except BaseException as error:
            self.doc["stages"][name] = dict(status="interrupted",utc=utc(),error=str(error),elapsed_s=time.monotonic()-stage_start)
            self.save()
            raise
        self.active_stage=None
        self.doc["stages"][name] = dict(status="complete",utc=utc(),elapsed_s=time.monotonic()-stage_start)
        self.save()
        return result

    def check_storage(self, path):
        if self.settings.min_free_mib and shutil.disk_usage(path.parent).free < self.settings.min_free_mib * 2**20:
            raise OSError("Недостаточно места для записи. Освободите диск и продолжите кампанию.")

    def save_session_resources(self):
        databases = tuple(self.progress_stores.values())
        folder = self.path/"timing"/"sessions"
        write_json(folder/(fresh_id()+".json"),dict(
            backend=self.backend.kind,started_elapsed_s=time.monotonic()-self.started,
            saved_exposures=sum(db.shots_saved-db.reused_saved for db in databases),
            logical_observations=sum(db.shots_saved for db in databases),
            reused_observations=sum(db.reused_saved for db in databases),
            retained_physical_frames=sum(db.retained_saved for db in databases),
            saved_pixel_samples=sum(db.samples_saved for db in databases),
            native_or_emulated_exposures_known=sum(db.exposures_known for db in databases),
            pixel_read_requests_known=sum(db.requested_pixel_reads for db in databases),
            complete_group_wall_s_including_commit=sum(db.wall_s for db in databases),
            physical_group_wall_s_including_commit=sum(db.wall_s-db.reuse_save_s for db in databases),
            logical_reuse_save_s=sum(db.reuse_save_s for db in databases),
            direct_control_requests=sum(db.direct_control_requests for db in databases),
            transport_sent=sum(db.commands_sent for db in databases) if self.backend.kind=="hardware" or self.backend.kind.startswith("baget_") else None,
            transport_responses=sum(db.responses for db in databases) if self.backend.kind=="hardware" or self.backend.kind.startswith("baget_") else None,
            transport_uncertain=sum(db.uncertain for db in databases) if self.backend.kind=="hardware" or self.backend.kind.startswith("baget_") else None,
            rejected_frames=sum(db.rejected for db in databases),
            sqlite_save_s=sum(db.save_s for db in databases),
            sqlite_final_flush_s=sum(db.flush_s for db in databases),
            sqlite_rolled_back_pending=sum(db.rolled_back_pending for db in databases),
            sqlite_chain_commit=self.settings.sqlite_chain_commit,
            pipeline=self.backend.metrics() if hasattr(self.backend,"metrics") else None,
            progress_writer=self._progress_publisher.metrics() if self._progress_publisher is not None else None))

    def checkpoint(self,name):
        """Publish bounded work at major phase boundaries."""
        done = self.doc.setdefault("previews",{})
        if name in done and done[name].get("status") in ("complete","deferred"):
            return
        if not self.settings.preview_every:
            return
        index = 1 + len(done)
        if index % self.settings.preview_every:
            done[name] = dict(status="deferred",utc=utc())
        else:
            path = f"metadata/checkpoints/{name}.json"
            if self.settings.preview_figures and self.settings.generate_plots:
                from .analysis import analyze
                try:
                    analyze(self.path,self.root,replace(self.settings,export_analysis_archive=False))
                    path = "figures"
                except Exception as error:
                    done[name] = dict(status="interrupted",error=str(error),utc=utc())
                    print(f"Предварительные рисунки {name}: {error}",flush=True)
                    self.save()
                    return
            done[name] = dict(status="complete",utc=utc(),path=path,stage=name,
                              completed_stages=sum(d["status"]=="complete" for d in self.doc["stages"].values()))
            write_json(self.path/f"metadata/checkpoints/{name}.json",done[name])
        self.save()

    def progress(self, name, mode, code, repeat, done, total, eta, *, store, scan, frame_s):
        from .telemetry import rss_mib
        from .time_model import PLANS, estimate_v03

        self.check_storage(store.path)
        self.progress_stores[store.path] = store
        if self.settings.version8:
            now=time.monotonic()
            if done!=total and self._last_progress_name==name and now-self._last_progress_emit<self.settings.gui_progress_update_s:
                return
            self._last_progress_name=name
            self._last_progress_emit=now
        planned = self.doc.get("progress_stages",{})
        databases = tuple(self.progress_stores.values())
        failures = sum(db.failure_count() for db in databases)
        used = shutil.disk_usage(store.path.parent)
        size = sum(db.path.stat().st_size for db in databases if db.path.is_file())
        wal = sum(path.stat().st_size for db in databases
                  if (path := db.path.with_name(db.path.name+"-wal")).is_file())
        reference_eta = None
        ref_progress = scan.get("reference_progress")
        if self.reference_progress and ref_progress:
            running = self.reference_progress
            done_points = running["complete"] + ref_progress["complete"]
            processed = running["first"] + ref_progress["first"]
            second = running["second"] + ref_progress["second"]
            planned_points = running["planned"]
            if frame_s is not None and processed:
                reference_eta = max(0,planned_points-processed)*(1+second/processed)*frame_s
            ref_progress = dict(unique_points_done=done_points,unique_points_total=planned_points,
                                first=processed,second=second,
                                skipped=running["skipped"]+ref_progress["skipped"],
                                complete_exposures=processed+second,
                                p_positive_observed=(running["positive"]+ref_progress["positive"])/processed,
                                reference_database=str(store.path.relative_to(self.refs.root)))
        elif self.reference_points is not None and frame_s is not None:
            plan = ReferencePlan.from_settings(self.settings,self.limits)
            scan_index = plan.trims.index(int(name.rsplit("/",1)[1]))
            remaining_ref = (len(plan.trims)-scan_index-1)*total + total-done
            reference_eta = remaining_ref*frame_s
            ref_progress = dict(reference_database=str(store.path.relative_to(self.refs.root)))
        macro = sum(v["status"]=="complete" for v in self.doc["stages"].values())
        rate = (total-done)/eta if eta>0 else None
        session_shots = sum(x.shots_saved-x.reused_saved for x in databases)
        campaign_eta = None
        if self.settings.version8:
            from .v8_joint import estimate_remaining
            active=getattr(self,"active_stage",None)
            campaign_eta=estimate_remaining(self.doc,
                active_kind=active[0].split("/")[0] if active else None,
                active_elapsed_s=time.monotonic()-active[1] if active else 0.,
                current_scan_eta_s=eta)
        elif (self.backend.kind == "hardware" and session_shots >= 32
                and (self.settings.mode in ("fast","verification","scurves")
                     or self.settings.reference_repeat_policy=="fixed")):
            expected_frames = PLANS[self.settings.mode][0]
            counted = self.saved_before_session + session_shots
            observed_frame_s = sum(x.wall_s for x in databases)/session_shots
            if counted < expected_frames:
                campaign_eta = max(eta, reference_eta or 0., (expected_frames-counted)*observed_frame_s)
        elif self.backend.kind == "hardware" and session_shots>=32 and ref_progress:
            p_positive=ref_progress.get("p_positive_observed")
            if p_positive is not None:
                plan=ReferencePlan.from_settings(self.settings,self.limits)
                expected_frames=estimate_v03(self.settings.mode,p_positive=p_positive,
                    reference_points=len(plan.codes)*len(plan.trims))["frames"]
                remaining=max(0,expected_frames-self.saved_before_session-session_shots)
                observed_frame_s=sum(x.wall_s for x in databases)/session_shots
                campaign_eta=max(eta,reference_eta or 0.,remaining*observed_frame_s)
        print(f"{mode[0]}/{mode[1]} {name} G={code}, R={repeat}: сохранено "
              f"{done}/{total}, этапов {macro}/{planned.get('n_stages','?')}, "
              f"ошибок в учтенных базах {failures}, ETA скана {eta/60:.1f} мин",flush=True)
        snapshot=dict(
            phase=name, comparator=mode[0], bias_code=mode[1], global_code=code,
            repeat=repeat, committed=done, total=total, remaining=total-done, eta_s=eta,
            group_shots_per_s=rate, saved_stages=macro, planned_stages=planned.get("n_stages"),
            failed_or_uncertain_campaign=failures,
            failure_scope="main_and_reference_stores_opened_in_this_session",
            utc=utc(), source=self.backend.kind, elapsed_session_s=time.monotonic()-self.started,
            num=min(scan["trim"]) if min(scan["trim"])==max(scan["trim"]) else None,
            pixels_current_scan=len(scan["pixel_indices"]),
            group_shots_session=sum(x.durable_shots_saved-x.reused_saved for x in databases),
            logical_observations_session=sum(x.shots_saved for x in databases),
            reused_observations_session=sum(x.reused_saved for x in databases),
            retained_physical_frames_session=sum(x.retained_saved for x in databases),
            direct_control_requests_session=sum(x.direct_control_requests for x in databases),
            logical_reuse_save_s_session=sum(x.reuse_save_s for x in databases),
            group_shots_pending=sum(x.pending_shots for x in databases),
            group_shots_received=session_shots,
            pixel_samples_session=sum(x.samples_saved for x in databases),
            native_or_emulated_exposures_known=sum(x.exposures_known for x in databases),
            pixel_read_requests_known=sum(x.requested_pixel_reads for x in databases),
            transport_sent_session=sum(x.commands_sent for x in databases) if self.backend.kind=="hardware" or self.backend.kind.startswith("baget_") else None,
            transport_responses_session=sum(x.responses for x in databases) if self.backend.kind=="hardware" or self.backend.kind.startswith("baget_") else None,
            transport_uncertain_session=sum(x.uncertain for x in databases) if self.backend.kind=="hardware" or self.backend.kind.startswith("baget_") else None,
            recent_frame_s=frame_s, reference_eta_s=reference_eta, campaign_eta_s=campaign_eta,
            reference=ref_progress, adaptive=scan.get("adaptive_progress"),
            campaign_eta_condition="observed_same_stage_types_only" if self.settings.version8 else "audit_scenario_and_session_frame_average_before_reference_reuse",
            database_bytes=size, wal_bytes=wal, free_disk_bytes=used.free, rss_mib=rss_mib())
        progress_path=self.path/"metadata"/"progress.json"
        if self.settings.version8:
            if self._progress_publisher is None:
                self._progress_publisher=ProgressPublisher(progress_path)
            self._progress_publisher.publish(snapshot)
        else:
            write_progress_json(progress_path,snapshot)

    def close_progress(self):
        if self._progress_publisher is not None:
            self._progress_publisher.close()

    def mode_ref(self, mode):
        return _reference_spec(mode,self.settings,self.limits,self.prep,self.backend.kind,self.reference_hashes)

    def require(self, modes):
        if self.settings.reference_policy != "require":
            return
        missing = [key(m) for m in modes if not self.refs.lookup(self.mode_ref(m))]
        if missing:
            raise FileNotFoundError("Нет завершенных совместимых эталонов: "
                                    + ", ".join(missing) + ". Полный скан по require не запущен.")

    def full(self, mode):
        name = f"reference/{key(mode)}"
        compatibility = self.mode_ref(mode)
        existing = self.store.get(name)
        if existing and existing[0]["compatibility"] == compatibility and self.refs.valid(existing[0]):
            return existing[0]
        if self.settings.reference_policy in ("reuse","require"):
            previous = self.refs.lookup(compatibility)
            if previous:
                self.store.put(name, previous)
                return previous
        self.require((mode,))
        doc = self.doc
        path = self.refs.candidate(mode,self.settings.chip_id,doc["id"],compatibility)
        self.store.put(f"pending/{key(mode)}",
                       dict(path=path.relative_to(self.refs.root).as_posix(),compatibility=compatibility))
        if self.settings.mode.startswith("full"):
            self.pilot(mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.check_storage(path)
        plan = ReferencePlan.from_settings(self.settings,self.limits)
        if not plan.codes or not plan.trims or (plan.adaptive and plan.anchor not in plan.trims):
            raise ValueError("Сетка эталона пуста или не содержит заданный номинальный NUM")
        with Store(path,chain_commit=self.settings.sqlite_chain_commit) as store:
            self.progress_stores[store.path] = store
            self.saved_before_session += store.physical_count()
            sealed = store.get("seal")
            if sealed is None:
                scanner = Scanner(self.backend,store,self.prep,self.settings,self.limits,self.progress,
                                  campaign_id=self.doc["id"])
                try:
                    if _adaptive_noise(self.settings):
                        coverage = self.adaptive_reference_v04(mode,plan,scanner)
                        n_shots = coverage["frames"]
                    elif plan.adaptive:
                        coverage = self.adaptive_reference(mode,plan,scanner)
                        n_shots = coverage["first"] + coverage["second"]
                    else:
                        coverage = None
                        expected = {(g,r) for g in plan.codes for r in range(plan.repeats)}
                        n_shots = len(expected)*len(plan.trims)
                        self.reference_points = n_shots
                        for k in plan.trims:
                            name = f"full/{k:02d}"
                            scanner.scan(name,mode,np.full(len(self.pixels),k),
                                         plan.codes,plan.repeats,profile=False)
                            if store.present(name) != expected:
                                raise RuntimeError(f"Эталон {mode} неполон на NUM {k}")
                finally:
                    self.reference_points = self.reference_progress = None
                if store.db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise RuntimeError("Нарушена целостность базы эталона")
                predicate = "sample_count BETWEEN 1 AND ?" if _adaptive_noise(self.settings) else "sample_count=?"
                count = store.db.execute("SELECT COUNT(*) FROM shots WHERE "+predicate,
                                         (len(self.pixels),)).fetchone()[0]
                if count != n_shots or store.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]!=n_shots:
                    raise RuntimeError("Нарушен состав подтвержденных кадров эталона")
                seal = dict(compatibility=compatibility,n_shots=n_shots)
                if coverage is not None:
                    seal["coverage"] = coverage
                store.put("seal",seal)
            else:
                if sealed[0]["compatibility"] != compatibility:
                    raise RuntimeError("Протокол запечатанного эталона не совпадает с текущим")
                n_shots = sealed[0]["n_shots"]
        previous = self.refs.publish(path,compatibility,n_shots,doc["id"])
        self.store.put(f"reference/{key(mode)}",previous)
        return previous

    def adaptive_reference_v04(self, mode, plan, scanner):
        db=scanner.store
        sampler=AdaptiveNoiseScanner(scanner)
        scans={}
        for trim in plan.trims:
            name=f"full/{trim:02d}"
            p=sampler.acquire(name,mode,np.full(len(self.pixels),trim),codes=plan.codes,
                              expand=plan.expand_anchor and trim==plan.anchor)
            info=db.get("noise_state/"+name)[0]
            f=noise_features(p)
            scans[name]=dict(info["coverage"],
                quantitative=int(np.isfinite(f["center"]).sum()),
                strict_fit=int((f["fit_status"]==FIT_OK).sum()))
            if scans[name]["unavailable_frames"]:
                raise RuntimeError(f"Исчерпан бюджет попыток эталона {name}")
        return dict(frames=sum(s["frames"] for s in scans.values()),
                    readouts=sum(s["readouts"] for s in scans.values()),
                    inferred_zeros=sum(s["inferred_zeros"] for s in scans.values()),
                    scans=scans,anchor_num=plan.anchor,step=1,protocol="noise-v04")

    def adaptive_reference(self, mode, plan, scanner):
        db = scanner.store
        nominal_stage = f"full/{plan.anchor:02d}"
        initial_points = len(plan.codes)*len(plan.trims)
        self.reference_progress = dict(planned=initial_points,complete=0,first=0,second=0,
                                       skipped=0,positive=0,incomplete=0,samples=0,valid_samples=0)
        totals = self.reference_progress
        by_scan = {}

        def scan(name, trim, codes):
            summary = scanner.scan(name,mode,np.full(len(self.pixels),trim),codes,
                                   plan.repeats,profile=False,adaptive_reference=True)
            by_scan[name] = summary
            for field in ("complete","first","second","skipped","positive","incomplete","samples","valid_samples"):
                totals[field] += summary[field]

        for trim in plan.trims:
            scan(f"full/{trim:02d}",trim,plan.codes)
        docs = dict(db.scan_docs())
        volts = self.prep["voltage"][mode[0]]
        base = load_profile(db,nominal_stage,docs[nominal_stage],volts)
        before, _ = study_anchor(base)
        outside = tuple(g for g in self.limits.globals if g not in set(plan.codes))
        expanded = bool(plan.expand_anchor and before["valid_without_response"] and outside)
        db.put("anchor_decision",dict(before=before,expanded=expanded,codes=outside if expanded else ()))
        if expanded:
            name = f"anchor/{plan.anchor:02d}"
            totals["planned"] += len(outside)
            scan(name,plan.anchor,outside)
            base = base.combine(load_profile(db,name,dict(db.scan_docs())[name],volts))
        after,masks = study_anchor(base)
        warnings = []
        if before["boundary_response"]:
            warnings.append("На границе основного диапазона зарегистрирован отклик")
        if after["valid_without_response"] or after["no_valid_data"]:
            warnings.append("Есть пиксели без зарегистрированного отклика или пригодных данных на номинальном NUM")
        if after["with_effective_threshold"] < after["active_pixels"]:
            warnings.append("Не у всех пикселей доступен эффективный порог на номинальном NUM")
        coverage = dict(totals,unique_points_base=initial_points,additional_points=len(outside) if expanded else 0,
                        by_scan=by_scan,anchor_before=before,anchor_after=after,
                        warnings=warnings,failed_or_uncertain_attempts=db.failure_count())
        db.put("reference_coverage",coverage,**masks)
        for warning in warnings:
            print(f"{key(mode)} NUM={plan.anchor}. {warning}",flush=True)
        if totals["complete"] != totals["planned"]:
            raise RuntimeError("Эталон содержит неполные кадры. Сохранена диагностика без публикации эталона.")
        return coverage

    def pilot(self, mode):
        slug = key(mode)
        saved = self.store.get(f"pilot/{slug}")
        if saved:
            return saved
        p = self.scanner.noise(f"pilot/{slug}/noise16",mode,self.base,
                                 self.limits.pilot_points,self.settings.fast_repeats)
        f = noise_features(p)
        means, _, _ = p.aggregate()
        g = np.where(np.isfinite(means),means,-1.)
        k = np.argmax(g,axis=0)
        peaks = p.voltage[k]
        strict = np.isfinite(f["center"])
        positive = g.max(0)>0
        centers = f["center"][strict] if np.any(strict) else peaks[positive]
        median = np.median(centers) if len(centers) else np.nan
        volts = self.prep["voltage"][mode[0]]
        metadata = dict(mode=mode, positive=int(positive.sum()), resolved=int(strict.sum()),
                        typical_center=_finite(median), fallback_peak_only=not strict.any(),
                        source=self.backend.kind)
        if "profile_complete" in f:
            metadata.update(complete=int(f["profile_complete"].sum()),
                            descriptive=int(np.isfinite(f["peak_center"]).sum()),
                            strict_fit=int((f["fit_status"]==FIT_OK).sum()),
                            anomalous=int(f["anomalous_profile"].sum()),
                            no_response=int((~positive).sum()))
        if math.isfinite(median):
            grid = nearest_candidates(volts,self.limits.globals,median,3)
            metadata["functional"] = self.check_window(mode,self.base,grid,f"pilot/{slug}/window")
            p1 = self.scanner.scan(f"pilot/{slug}/settling_1",mode,self.base,grid,2)
            p2 = self.scanner.scan(f"pilot/{slug}/settling_control",mode,self.base,grid,2,
                                   settle=self.limits.control_delay_s)
            metadata["settling"] = self.compare_counts(p1,p2,kind="1ms_vs_control")
            defects = [label for label in ("functional","settling")
                       if metadata[label]["status"] != "consistent_at_sampled_points"]
            if defects:
                print(f"{mode[0]}/{mode[1]}: пилот требует проверки ({', '.join(defects)})",flush=True)
        else:
            metadata.update(functional={"status":"unresolved_no_positive_counts"},
                            settling={"status":"no_tested_signal"})
        self.store.put(f"pilot/{slug}",metadata,**f)
        return metadata,f

    def check_window(self, mode, trim, grid, name, *, pixels=None, amplitude=None, tile=()):
        spec = SPECS[mode[0]]
        endpoint = self.prep["upper"][mode[0]]
        lut = self.prep["thresholds"][spec.upper_threshold_dac]
        target = lut.lookup(endpoint).voltage - self.limits.upper_probe_mv/1000
        alt = lut.voltage_to_nearest_dac_code(target)
        if alt == endpoint:
            return {"status":"no_alternate_lut_endpoint", "counter":spec.inferred_counter_key}
        a = dict(pixels=pixels, amplitude=amplitude, tile=tile, signal=amplitude is not None)
        first = self.scanner.scan(name+"/upper",mode,trim,grid,2,**a)
        second = self.scanner.scan(name+"/alternate",mode,trim,grid,2,upper=alt,**a)
        return dict(self.compare_counts(first,second,kind="functional_window"),
                    upper=endpoint, alternate=alt, counter=spec.inferred_counter_key)

    def compare_counts(self, first, second, *, kind):
        a,se_a,_ = first.aggregate()
        b,se_b,_ = second.aggregate()
        valid = np.isfinite(a)&np.isfinite(b)&(np.maximum(a,b)>0)
        if not valid.any():
            return dict(status="unresolved_no_positive_pairs",kind=kind,n_pairs=0)
        delta = np.abs(a-b)
        se = np.nan_to_num(np.hypot(se_a,se_b))
        unstable = delta > np.maximum(3*se+2, self.limits.upper_tolerance_relative*np.maximum(a,b))
        proportion = float(unstable[valid].mean())
        return dict(kind=kind, status="inspect_instability" if proportion > .15 else "consistent_at_sampled_points",
                    n_pairs=int(valid.sum()), fraction_unstable=proportion,
                    median_abs_count_delta=float(np.median(delta[valid])))

    def target(self, comp):
        saved = self.store.get(f"target/{comp}")
        if saved:
            return saved[0]["nominal"]
        bias = self.settings.target_bias
        meta,_ = self.pilot((comp,bias))
        typical = meta["typical_center"]
        nominal = None
        g = None
        if typical is not None:
            v = self.prep["voltage"][comp]
            g = nearest_candidates(v,self.limits.globals,typical,1)[0]
            nominal = float(v[g])
        self.store.put(f"target/{comp}",dict(nominal=nominal,reference_bias=bias,global_code=g,
                                           source="paid_NUM16_pilot_fixed_across_currents"))
        return nominal

    def store_map(self, mode, method, codes, target, nominal, **extra):
        codes = np.asarray(codes,np.int16)
        if (codes.shape != self.base.shape or np.any((codes<-1)|(codes>31))):
            raise ValueError("Некорректная карта NUM")
        metadata = dict(mode=mode,method=method,target=float(target),nominal=float(nominal),**extra)
        self.store.put(f"map/{key(mode)}/{method}",metadata,codes=codes,
                       installed=np.where(codes<0,16,codes))

    def fast(self, mode):
        slug = key(mode)
        if self.store.get(f"fast_done/{slug}"):
            return
        nominal = self.target(mode[0])
        self.pilot(mode)
        if nominal is None:
            self.store.put(f"fast_done/{slug}",dict(status="no_paid_nominal_target",mode=mode))
            return
        self.store_map(mode,"initial",self.base,nominal,nominal)
        volts = self.prep["voltage"][mode[0]]
        grid = nearest_candidates(volts,self.limits.globals,nominal,self.limits.candidate_points)
        fixed = min(grid,key=lambda i: abs(volts[i]-nominal))
        means = np.full((len(self.pixels),32,len(grid)),np.nan)
        sem = means.copy()
        sat = np.zeros_like(means,dtype=int)
        means_available=means.copy()
        for t in self.limits.trims:
            p = self.scanner.count_scan(f"fast/{slug}/counts/{t:02d}",mode,np.full(len(self.pixels),t),grid)
            mu, se, _ = p.aggregate(allow_saturation=True)
            means_available[:,t] = mu.T
            if self.settings.adaptive_counts:
                # The shared ranking uses shot 0 for every NUM. Shot 1 is
                # conditional and has a different sampling distribution.
                means[:,t],sat[:,t] = p.counts[:,0].T,p.saturated[:,0].T
            else:
                means[:,t],sem[:,t],sat[:,t] = mu.T,se.T,p.saturated.sum(axis=1).T
        count = Counts(means,sat,sem)
        ranks,votes,positive,ambiguous,orders,saturated = maj_table(count,grid,volts[list(grid)],nominal)
        f = grid.index(fixed)
        self.store_map(mode,"maj_original",votes[:,f],nominal,nominal,
                       count_points=1, global_grid=[fixed])
        abstain = np.where(positive[:,f],votes[:,f],-1)
        self.store_map(mode,"maj_abstain",abstain,nominal,nominal,count_points=1,global_grid=[fixed])
        chosen = pick_target(ranks,self.limits.auto_limit_mv)
        if chosen is not None:
            j = grid.index(chosen)
            self.store_map(mode,"maj_auto",np.where(positive[:,j],votes[:,j],-1),volts[chosen],
                           nominal,count_points=len(grid),global_grid=grid)
        development = np.array([((c-16)//4+r//4)%2 == 0 for c,r in self.pixels])
        if development.any() and (~development).any():
            subset = Counts(*(z[development] for z in (means,sat,sem)))
            rows,*_ = maj_table(subset,grid,volts[list(grid)],nominal)
            split = pick_target(rows,self.limits.auto_limit_mv)
            if split is not None:
                j = grid.index(split)
                self.store_map(mode,"maj_auto_holdout",np.where(positive[:,j],votes[:,j],-1),
                               volts[split],nominal,count_points=len(grid),global_grid=grid,
                               evaluation_px=np.flatnonzero(~development).tolist())
        sensitivity={}
        if self.settings.adaptive_counts:
            alternate=Counts(means_available,sat,sem)
            rows,choices,*_=maj_table(alternate,grid,volts[list(grid)],nominal)
            sensitivity.update(ranking_statistic="first_physical_observation_for_all_NUM",
                conditional_average_changed=int(np.count_nonzero(choices!=votes)),
                conditional_average_chosen=pick_target(rows,self.limits.auto_limit_mv))
        self.store.put(f"count_ranking/{slug}",dict(mode=mode,nominal=nominal,chosen=chosen,rows=ranks,
                                                  **sensitivity),
                       votes=votes,positive=positive,ambiguous=ambiguous,saturated=saturated)
        representative = "maj_abstain"
        for n,names in ((2,("sum","peak","center","balance")),
                        (3,("center","local_peak")),(5,("center","local_peak"))):
            where = point_grid(volts,grid,nominal,n)
            if where is None:
                continue
            which = [grid[j] for j in where]
            q = Counts(means[:,:,where],sat[:,:,where],sem[:,:,where])
            for scoring in names:
                order,support,amb = rank(q,volts[which],nominal,scoring,.10)
                method = f"count{n}_{scoring}"
                self.store_map(mode,method,order[:,0],nominal,nominal,count_points=n,
                               global_grid=which)
                detail=dict(mode=mode)
                if self.settings.adaptive_counts:
                    conditional=Counts(means_available[:,:,where],sat[:,:,where],sem[:,:,where])
                    alt_order,*_=rank(conditional,volts[which],nominal,scoring,.10)
                    detail["conditional_average_changed"]=int(np.count_nonzero(order[:,0]!=alt_order[:,0]))
                self.store.put(f"count_flags/{slug}/{method}",detail,order=order,
                               support=support,ambiguous=amb)
                if method == "count2_center":
                    representative = method
        candidates = orders[:,:,f].copy()
        candidates[~positive[:,f],0] = 16
        selected = ~positive[:,f] | ambiguous[:,f] | saturated[:,f]
        self.refine(mode,"maj_refined",abstain,candidates,selected,nominal,minimum=self.limits.rescue_candidates)
        map_name = f"map/{slug}/{representative}"
        md,data = self.store.get(map_name)
        use,_ = self.refine(mode,"count2_reserve16",data["codes"],None,data["codes"]<0,nominal,minimum=1)
        if np.any(data["codes"]<0):
            self.stat_reserve(mode,representative,data["codes"],use,nominal)
        pilot_trim = self.store.get(f"map/{slug}/count2_reserve16")[1]["installed"]
        pilot = self.scanner.noise(f"current_pilot/{slug}",mode,pilot_trim,self.limits.verify_points,
                                    self.settings.fast_repeats,center=nominal,prior_halfwidth=35.)
        self.store.put(f"current_pilot/{slug}",dict(mode=mode,target=nominal,method="count2_reserve16"),
                       **noise_features(pilot))
        self.store.put(f"fast_done/{slug}",dict(status="complete",mode=mode))

    def refine(self, mode, method, provisional, candidates, selected, target, *, minimum):
        q = Query(self.scanner,mode,target,f"fast/{key(mode)}/{method}",Coordinate(target,1))
        codes = np.array(provisional,dtype=int)
        purchased = np.zeros(len(codes),int)
        best = np.full(len(codes),np.inf)
        results = np.full((len(codes),minimum),np.nan)
        attempted = np.full((len(codes),minimum),-1)
        active = selected.copy()
        for round_id in range(minimum):
            i = np.flatnonzero(active)
            if not len(i):
                break
            c = np.full(len(i),16) if candidates is None else candidates[i,round_id]
            # Do not retry NUM 16 when it is also the next ranked code.
            if round_id:
                keep = c != attempted[i,0]
                i,c = i[keep],c[keep]
            if not len(i):
                break
            res = q(round_id+1,i,c)
            results[i,round_id] = res["center"]
            attempted[i,round_id] = c
            purchased[i] += 1
            err = abs(res["center"]-target)
            good = np.isfinite(err) & (err<best[i])
            best[i[good]],codes[i[good]] = err[good],c[good]
            active[i] &= best[i]>self.limits.tolerance_mv
        # A count-only provisional code remains a legitimate, unconfirmed
        # decision. A pixel with neither a positive count nor a fit abstains.
        self.store_map(mode,method,codes,target,target,preparation="shared_count_scan",
                       effective_queries=int(purchased.sum()))
        self.store.put(f"refinement/{key(mode)}/{method}",dict(mode=mode),paid=attempted,
                       threshold=results,stop=np.where(best<=self.limits.tolerance_mv,
                                                      "tolerance","budget_or_no_reliable_fit"))
        return codes,purchased

    def coordinate(self, mode, nominal):
        name = f"coordinate/{key(mode)}"
        saved = self.store.get(name)
        if saved:
            docs = saved[0]
        else:
            _, docs = estimate_coordinate(self.scanner,mode,nominal,self.models,
                                          f"pilot/{key(mode)}")
            self.store.put(name,dict(mode=mode,**docs))
        return Coordinate(docs["origin_mv"],docs["sign"]) if docs["status"]=="compatible" else None

    def stat_reserve(self, mode, basis, original, reserve, nominal):
        coord = self.coordinate(mode,nominal)
        if coord is None:
            self.store.put(f"skip/{key(mode)}/count_stat_reserve",
                           dict(reason="incompatible_coordinate",mode=mode))
            return
        q = Query(self.scanner,mode,nominal,f"fast/{key(mode)}/count_stat_reserve",coord)
        meta,data = trajectory(self.models,"stat_distance",q,mode,nominal,coord,
                               self.limits.tolerance_mv,selected_pixels=np.flatnonzero(original<0))
        c = reserve.copy()
        if len(data["choices"]):
            observed = data["choices"][-1]
            c[observed>=0] = observed[observed>=0]
        self.store_map(mode,"count_stat_reserve",c,nominal,nominal,preparation=basis,
                       effective_queries=int((data["paid"]>=0).sum()))
        self.store.put(f"trace/{key(mode)}/live/count_stat_reserve",
                       dict(meta,mode=mode,method="count_stat_reserve",target=nominal,
                            comparison="count_abstention_only"),**data)

    def optimal_current(self, comp):
        saved = self.store.get(f"selected_current/{comp}")
        if saved:
            return saved[0]["bias_code"]
        ranked = []
        for current in (self.settings.current_codes if self.settings.version8 else CURRENTS):
            entry = self.store.get(f"current_pilot/{key((comp,current))}")
            if not entry:
                continue
            meta, f = entry
            trim = self.store.get(f"map/{key((comp,current))}/count2_reserve16")[1]["codes"]
            error = np.where(trim>=0,abs(f["center"]-meta["target"]),np.nan)
            usable = np.isfinite(error)
            if not usable.any():
                continue
            n = len(self.limits.pixels)
            count = np.count_nonzero(error<=self.limits.tolerance_mv)
            missing = n-int(usable.sum())
            rmse = float(np.sqrt(np.mean(error[usable]**2)))
            width = float(np.median(f["width"][usable]))
            edge = int(np.count_nonzero((trim==0)|(trim==31)))
            sat = int(np.sum(f["saturated"]))
            ranked.append(dict(bias_code=current, target=meta["target"], algorithm=meta["method"],
                               hits_2=int(count), missing=missing, rmse_mv=rmse, width_mv=width,
                               n_edge=edge, n_saturated=sat, population=n))
        ranked.sort(key=lambda r:(-r["hits_2"],r["missing"],r["rmse_mv"],r["n_edge"],
                                  r["n_saturated"],r["width_mv"],r["bias_code"]))
        selection = ranked[0]["bias_code"] if ranked else (self.settings.current_codes[0] if self.settings.version8 else self.settings.nominal_bias)
        self.store.put(f"selected_current/{comp}",dict(bias_code=selection, rows=ranked,
                       status="paid_fixed_target_pilot" if ranked else "no_eligible_pilot_nominal_only"))
        return selection

    def compare_models(self, mode, methods, reference):
        slug = key(mode)
        nominal = self.target(mode[0])
        if nominal is None:
            self.store.put(f"skip/{slug}/models",dict(reason="no_paid_nominal_target",mode=mode))
            return
        coord = self.coordinate(mode,nominal)
        if coord is None:
            self.store.put(f"skip/{slug}/models",dict(reason="incompatible_coordinate",mode=mode))
            return
        self.store_map(mode,"initial",self.base,nominal,nominal)
        anchor=f"shared_anchor/{slug}/live_NUM16"
        shared=None
        statuses = {"replay":("offline",),"live":("live",),"both":("live","offline")}[self.settings.model_mode] if self.settings.version8 else ("live","offline")
        if "live" in statuses and _adaptive_noise(self.settings) and any(not self.store.has_item(f"trace/{slug}/live/{m}") for m in methods):
            saved=self.store.get(anchor)
            if saved:
                shared=saved[1]
            else:
                q=Query(self.scanner,mode,nominal,f"models/{slug}/common_NUM16",coord)
                shared=q(1,np.arange(len(self.pixels)),self.base)
                self.store.put(anchor,dict(mode=mode,nominal=nominal,method="physical_common_first_query",
                                           shared_by=methods),**shared)
        with Store(self.refs.path_for(reference),read_only=True) as raw:
            replay = Replay(raw,self.prep,self.settings,self.limits)
            for status in (tuple(x for x in statuses if x!="offline") if self.settings.version8 else statuses):
                controls = (tuple(dict.fromkeys((*methods,*ABLATIONS)))
                            if status == "offline" and "stat_distance" in methods else methods)
                for method in controls:
                    name = f"trace/{slug}/{status}/{method}"
                    map_name = ("replay_"+method if self.settings.model_mode=="both" and status=="offline" else method)
                    install = status=="live" or (self.settings.version8 and method in methods)
                    existing = self.store.get(name)
                    if existing:
                        if install and not self.store.get(f"map/{slug}/{map_name}"):
                            self.model_map(mode,map_name,nominal,existing[1],status)
                        continue
                    fields=("requested_samples","unavailable_samples","inferred_samples","skipped_samples",
                            "outside_samples","invalid_samples")
                    samples_before={name:getattr(replay,name) for name in fields}
                    query_started=time.monotonic()
                    with Store(":memory:",volatile_frames=True) as temporary:
                        sc = (self.scanner if status == "live" else
                              Scanner(replay,temporary,self.prep,self.settings,self.limits))
                        q = Query(sc,mode,nominal,f"models/{slug}/{status}/{method}",coord,
                                  shared_anchor=shared if status=="live" else None)
                        meta,data = trajectory(self.models,method,q,mode,nominal,coord,
                                               self.limits.tolerance_mv,stop=method not in ABLATIONS)
                        meta["trajectory_wall_s"]=time.monotonic()-query_started
                        if status == "offline":
                            meta["simulated_exposures"] = temporary.db.execute(
                                "SELECT COUNT(*) FROM shots").fetchone()[0]
                            if "reference_protocol" in reference["compatibility"]:
                                meta["requested_pixel_samples"] = replay.requested_samples-samples_before["requested_samples"]
                                meta["unavailable_pixel_samples"] = replay.unavailable_samples-samples_before["unavailable_samples"]
                            if reference["compatibility"].get("reference_protocol",{}).get("revision")=="noise-v04":
                                meta["replay_observation_scope"]={name:getattr(replay,name)-before
                                    for name,before in samples_before.items()}
                        if status=="live" and shared is not None:
                            meta["shared_physical_NUM16"] = anchor
                    self.store.put(name,dict(meta,mode=mode,method=method,target=nominal,
                                             tolerance=self.limits.tolerance_mv,status=status),**data)
                    if install:
                        self.model_map(mode,map_name,nominal,data,status)

        if self.settings.version8 and "offline" in statuses:
            self.compare_replay_v8(mode,methods,reference,nominal,coord)

    def compare_replay_v8(self,mode,methods,reference,nominal,coord):
        """Independent oracle readers and temporary ledgers. Only this owning
        thread publishes results to the campaign DB; no physical work in pool."""
        from concurrent.futures import ThreadPoolExecutor,as_completed
        from threading import local
        slug=key(mode)
        controls=tuple(dict.fromkeys((*methods,*ABLATIONS))) if "stat_distance" in methods else methods
        ref_path=self.refs.path_for(reference)
        worker_state=local()
        stop=None
        obj=self.backend
        for _ in range(5):
            if getattr(obj,"stop",None) is not None:
                stop=obj.stop; break
            if getattr(obj,"owner",None) is not None:
                stop=getattr(obj.owner,"stop",None); break
            nxt=getattr(obj,"backend",None)
            if nxt is None or nxt is obj: break
            obj=nxt
        def calculate(method):
            if not hasattr(worker_state,"models"):
                worker_state.models=Models()
            start=time.monotonic()
            with Store(ref_path,read_only=True) as raw, Store(":memory:",volatile_frames=True) as temporary:
                replay=Replay(raw,self.prep,self.settings,self.limits,stop=stop)
                sc=Scanner(replay,temporary,self.prep,self.settings,self.limits)
                q=Query(sc,mode,nominal,f"models/{slug}/offline/{method}",coord)
                meta,data=trajectory(worker_state.models,method,q,mode,nominal,coord,
                    self.limits.tolerance_mv,stop=method not in ABLATIONS)
                fields=("requested_samples","unavailable_samples","inferred_samples","skipped_samples",
                        "outside_samples","invalid_samples")
                meta.update(simulated_exposures=temporary.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0],
                            virtual_requests=replay.request_frames,requested_pixel_samples=replay.requested_samples,
                            unavailable_pixel_samples=replay.unavailable_samples,
                            replay_observation_scope={k:getattr(replay,k) for k in fields},
                            trajectory_wall_s=time.monotonic()-start,physical_shutter=False)
                return meta,data
        def publish(method,meta,data):
            name=f"trace/{slug}/offline/{method}"
            self.store.put(name,dict(meta,mode=mode,method=method,target=nominal,
                 tolerance=self.limits.tolerance_mv,status="offline"),**data)
            if method in methods:
                map_name="replay_"+method if self.settings.model_mode=="both" else method
                self.model_map(mode,map_name,nominal,data,"offline")
        pending=[]
        for method in controls:
            name=f"trace/{slug}/offline/{method}"
            existing=self.store.get(name)
            if existing:
                if method in methods:
                    map_name="replay_"+method if self.settings.model_mode=="both" else method
                    if not self.store.has_item(f"map/{slug}/{map_name}"):
                        self.model_map(mode,map_name,nominal,existing[1],"offline")
            else: pending.append(method)
        if not pending: return
        started=time.monotonic()
        workers=min(self.settings.compute_workers,len(pending))
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="kpx-replay") as pool:
            jobs={pool.submit(calculate,m):m for m in pending}
            try:
                for future in as_completed(jobs):
                    md,data=future.result()
                    publish(jobs[future],md,data)
            except BaseException:
                for future in jobs: future.cancel()
                raise
        self.store.put(f"replay_runtime/{slug}",dict(workers=workers,methods=len(pending),
            wall_s=time.monotonic()-started,scope="this_execution_only"))

    def model_map(self,mode,method,nominal,data,status="live"):
        if len(data["choices"]):
            self.store_map(mode,method,data["choices"][-1],nominal,nominal,
                           effective_queries=int((data["paid"]>=0).sum()),
                           calibration_origin="REPLAY" if status=="offline" else "LIVE")

    def maps(self, mode):
        return [self.store.get(x) for x in self.store.names(f"map/{key(mode)}/")]

    def verify(self, mode):
        for meta, array in self.maps(mode):
            slug = key(mode)
            method = meta["method"]
            alias = f"verify_map/{slug}/{method}"
            codes = array["installed"]
            checksum = digest(codes.tolist())[:16]
            path = f"verification/{slug}/{checksum}"
            self.store.put(alias,dict(mode=mode,method=method,ref=path))
            if self.store.has_item(path):
                continue
            self.verify_one(mode,meta,codes,checksum)

    def signal(self, mode, methods=None):
        self._signal_maps(mode,methods)
        if not self.settings.joint_signal_verification:
            return
        saved=self.store.get(f"joint_plan/{mode[1]}")
        if not saved or saved[0].get("status")!="verified_selected_paths" or mode[0] not in saved[0]["comparators"]:
            return
        md,arr=saved
        j=md["comparators"].index(mode[0])
        entry=(dict(mode=mode,method="joint_device",target=md["target_mv"],nominal=md["target_mv"],
                    joint_checksum=md["checksum"]),dict(codes=arr["codes"][j],installed=arr["installed"][j]))
        self.scanner.joint_trims={c:tuple(map(int,arr["installed"][k])) for k,c in enumerate(md["comparators"])}
        try:
            self._signal_maps(mode,("joint_device",),entries=[entry],joint_checksum=md["checksum"])
        finally:
            self.scanner.joint_trims=None

    def _signal_maps(self, mode, methods=None, *, entries=None, joint_checksum=None):
        comp = mode[0]
        slug = key(mode)
        adaptive=self.settings.signal_policy=="adaptive" and not self.settings.legacy_protocol
        v05=adaptive and self.settings.scurve_protocol=="v05"
        if not self.maps(mode):
            baseline = self.target(comp)
            if baseline is not None:
                self.store_map(mode,"initial",self.base,baseline,baseline)
        pattern=self.settings.injection_pattern if adaptive else self.limits.tile_pattern
        groups = build_injection_groups(self.pixels,pattern)
        lookup = self.prep["voltage"][comp]
        for meta,data in (entries if entries is not None else self.maps(mode)):
            if methods is not None and meta["method"] not in methods:
                continue
            checksum = "joint-"+joint_checksum if joint_checksum else digest(data["installed"].tolist())[:16]
            path = f"signal/{slug}/{checksum}"
            self.store.put(f"signal_map/{slug}/{meta['method']}",dict(ref=path,**meta))
            if self.store.has_item(path):
                continue
            trim = data["installed"]
            if joint_checksum:
                verified_path=f"joint_verification/{slug}/{joint_checksum}"
            else:
                self.verify_one(mode,meta,trim,checksum)
                verified_path=f"verification/{slug}/{checksum}"
                if adaptive:
                    self.store.put(f"verify_map/{slug}/{meta['method']}",dict(
                        mode=mode,method=meta["method"],ref=verified_path))
            verified=self.store.get(verified_path)[1]
            prior=self.store.get("noise_state/"+verified_path) if v05 else None
            fitted=verified["center"]
            features, window, states = [], [], []
            for group in groups:
                pix = group.active_pixels
                ix = np.array([self.scanner.index[p] for p in pix])
                center = fitted[ix]
                for a,pulse in enumerate(self.prep["pulses"]):
                    name = f"{path}/q{a}/{group.group_id}"
                    common = dict(pixels=pix,amplitude=a,tile=pix)
                    if adaptive:
                        noise=dict(noise_amplitude=verified["amplitude"][ix],noise_width=verified["width"][ix])
                        scanner=ScurveScanner(self.scanner) if v05 else AdaptiveScurveScanner(self.scanner)
                        if v05 and prior:
                            ns=prior[1]
                            bounds=np.column_stack((ns["left"],ns["right"])).astype(float)
                            bounds[~ns["complete"]]=np.nan
                            noise.update(noise_bounds=bounds[ix],noise_source=verified_path)
                        _,info=scanner.acquire(name,mode,trim,pix,a,center,meta["nominal"],**noise)
                        states.append("scurve_state/"+name)
                        if group==groups[0] and np.isfinite(info["v50_mv"]).any():
                            selected=[np.median(v[np.isfinite(v)]) for v in info["v50_mv"] if np.isfinite(v).any()]
                            g=tuple(dict.fromkeys(int(np.nanargmin(abs(lookup-v))) for v in selected))
                            d=self.check_window(mode,trim,g,name+"/window",**common)
                            window.append(dict(amplitude=a,**d))
                        for side,sign in enumerate((-1,1)):
                            for j,p in enumerate(ix):
                                good=bool(info["levels_reliable"][side,j]) if v05 else (
                                     info["profile_complete"][j] and bool(info["complete"][side,j]))
                                height=info["plateau"][side,j] if good else np.nan
                                features.append((p,a,sign,info["v50_mv"][side,j] if good else np.nan,
                                    info["width_mv"][side,j] if good else np.nan,height,
                                    height/self.prep["nominal_n"],info["sample_count"][side,j],0 if good else 1))
                        continue
                    g = self.signal_grid(mode,lookup,meta["nominal"],center)
                    if not g:
                        continue
                    bg, sig = self.signal_profile(name,mode,trim,g,common,lookup,center)
                    # Compare near the observed transition and plateau on one
                    # representative injection phase at each amplitude.
                    if group == groups[0]:
                        avg,_,_ = sig.aggregate()
                        value = np.max(np.where(np.isfinite(avg),avg,-1),axis=1)
                        j = np.argsort(abs(value-.5*max(0,value.max())),kind="stable")[:3]
                        d = self.check_window(mode,trim,tuple(sig.codes[j]),name+"/window",**common)
                        window.append(dict(amplitude=a,**d))
                    fit = transition_features(sig,bg,center,self.prep["nominal_n"])
                    for j,side,half,width,plateau,ratio,points,status in fit:
                        features.append((int(ix[j]),a,side,half,width,plateau,ratio,points,
                                         0 if status=="ok" else 1 if status=="unresolved_crossing" else 2))
            labels=dict(measurement_kernel="v04",states=states,injection_pattern=pattern) if adaptive else {}
            if v05:
                labels["scurve_protocol"]="v05"
            self.store.put(path,dict(mode=mode, window=window, pulses=list(self.prep["pulses"]),**labels,
                                     nominal_n=self.prep["nominal_n"], exposure_s=self.settings.exposure_s,
                                     frequency_khz=self.prep["config"].pwm_frequency_khz,
                                     high_time_ns=self.prep["config"].pwm_high_time_ns),
                           results=np.asarray(features,dtype=float).reshape(-1,9))

    def verify_one(self,mode,meta,trim,checksum):
        path = f"verification/{key(mode)}/{checksum}"
        if self.store.get(path):
            return
        p = self.scanner.noise(path,mode,trim,self.limits.verify_points,
                                 self.settings.verification_repeats,center=meta["nominal"],
                                 prior_halfwidth=45.)
        names=(path,) if not self.settings.legacy_protocol else (path+"/base",path+"/fine")
        if not self.store.frame_count(path):
            names=(path+"/base",path+"/fine")
        frames=[(name,n) for name in names if (n:=self.store.frame_count(name))]
        self.store.put(path,dict(mode=mode,map_digest=checksum,frames=frames,
            threshold_estimator=V04_NOISE_ESTIMATOR if _adaptive_noise(self.settings) else THRESHOLD_ESTIMATOR),
            **noise_features(p))

    def signal_grid(self,mode,lookup,nominal,center):
        valid = center[np.isfinite(center)]
        mid = np.median(valid) if valid.size else nominal
        available = np.array(self.limits.globals)
        codes = available[np.isfinite(lookup[available]) & (abs(lookup[available]-mid)<90)]
        return tuple(sorted(codes,key=lambda g:(lookup[g],g)))

    def signal_profile(self,name,mode,trim,grid,common,volts,center):
        limit = self.limits.signal_points
        r = self.limits.signal_repeats
        g = spread(grid,max(3,limit//2))
        bg = self.scanner.scan(name+"/bg",mode,trim,g,r,**common)
        sig = self.scanner.scan(name+"/sig",mode,trim,g,r,signal=True,**common)
        preserve = limit-len(g)
        other = np.array([k for k in grid if k not in g])
        known,_,_ = sig.aggregate()
        base,_,_ = bg.aggregate()
        potential = []
        for j,c in enumerate(center):
            for side in (-1,1):
                accept = ((sig.voltage-c)*side > 0) & np.isfinite(known[:,j]) & np.isfinite(base[:,j])
                selected = np.flatnonzero(accept)
                if selected.size >= 2:
                    v = known[selected,j]-base[selected,j]
                    peak = max(0.,max(v))
                    if peak > 25:
                        crossings = np.flatnonzero((v[:-1]-.5*peak)*(v[1:]-.5*peak)<0)
                        potential.extend(.5*(sig.voltage[selected[crossings]]+sig.voltage[selected[crossings+1]]))
        if len(other) and preserve:
            if potential:
                distance = abs(volts[other,None]-np.asarray(potential)).min(1)
                fine = other[np.argsort(distance,kind="stable")[:preserve]]
            else:
                fine = spread(other,preserve)
            bg = bg.combine(self.scanner.scan(name+"/bg_fine",mode,trim,fine,r,**common))
            sig = sig.combine(self.scanner.scan(name+"/sig_fine",mode,trim,fine,r,signal=True,**common))
        return bg,sig

    def import_maps(self, mode, source):
        printed = []
        signature = self.doc["physical_signature"]
        if source is None:
            return printed
        if not (source/"raw"/"campaign.sqlite").is_file():
            raise FileNotFoundError(f"Нет первичных данных карт в {source}")
        origin = read_json(source/"metadata"/"campaign.json")
        if origin is None or origin["physical_signature"] != signature:
            raise ValueError(f"Исходные карты кампании {source.name} несовместимы")
        with Store(source/"raw"/"campaign.sqlite",read_only=True,frozen=True) as db:
            for name in db.names(f"map/{key(mode)}/"):
                meta,data = db.get(name)
                self.store.put(name,dict(meta, origin_campaign=source.name),**data)
                printed.append(meta["method"])
        return printed

    def joint_device(self, current, comps, use_reference):
        from .v9_joint import calibrate
        if use_reference and not hasattr(self,"_joint_reference"):
            from .analysis import reference_features
            self._joint_reference=reference_features(self.path,self.root,self.store,self.prep["voltage"],self.path)[0]
        calibrate(self,current,comps,self._joint_reference if use_reference else {})

    def execute(self, mode, currents, source=None):
        comp = self.settings.single_comparator
        v8 = self.settings.version8
        comps = self.settings.comparators if v8 else tuple(SPECS)
        all_modes = tuple((c,i) for c in comps for i in currents) if v8 else FULL
        one_modes = all_modes if v8 else full_plan(comp,currents)
        n_single = len(one_modes)
        selections = len(comps) if not v8 or len(currents)>1 else 0
        totals = {"fast":39,"full_single":n_single,"full_all":18,
                  "verification":n_single,"scurves":n_single,"semifull":None,
                  "allinclusive":93,"statistical":3*n_single,"neural":3*n_single}
        if v8:
            totals.update(fast=2*len(all_modes)+selections,full_all=len(all_modes),
                          allinclusive=5*len(all_modes)+selections)
        joint=bool(v8 and self.settings.joint_calibration and len(comps)>1 and
                   mode in ("fast","allinclusive","statistical","neural"))
        if joint: totals[mode]+=len(currents)
        self.doc["progress_stages"] = dict(n_stages=totals[mode])
        if v8:
            n=len(all_modes)
            by_kind={
                "fast":{"fast":n,"current_selection":selections,"verification":n},
                "full_single":{"reference":n},"full_all":{"reference":n},
                "statistical":{"reference":n,"models":n,"verification":n},
                "neural":{"reference":n,"models":n,"verification":n},
                "allinclusive":{"fast":n,"current_selection":selections,"reference":n,"models":n,"verification":n,"scurves":n},
                "verification":{"verification":n},"scurves":{"scurves":n},
                "semifull":{}}
            self.doc["progress_stages"]["by_kind"]=by_kind[mode]
            if joint: self.doc["progress_stages"]["by_kind"]["joint"]=len(currents)
            self.save()
        if mode in ("full_single","full_all"):
            modes = all_modes if v8 else full_plan(comp if mode == "full_single" else None,currents)
            self.require(modes)
            for m in modes:
                self.stage(f"reference/{key(m)}",self.full,m)
            self.checkpoint("reference")
            return
        if mode in ("verification","scurves"):
            for m in one_modes:
                if self.doc["stages"].get(f"{mode}/{key(m)}",{}).get("status") == "complete":
                    continue
                imported = self.import_maps(m,source)
                if mode == "verification" and not imported:
                    self.store.put(f"skip/{key(m)}/verification",dict(mode=m,reason="no_saved_map"))
                    continue
                self.stage(f"{mode}/{key(m)}",self.verify if mode == "verification" else self.signal,m)
            if mode == "verification" and not self.store.names("map/"):
                raise FileNotFoundError("Нет карт выбранного компаратора. Сначала выполните fast или укажите кампанию с картами.")
            return
        if mode in ("fast","semifull","allinclusive"):
            for m in all_modes:
                self.stage(f"fast/{key(m)}",self.fast,m)
            if selections:
                for c in comps:
                    self.stage(f"current_selection/{c}",self.optimal_current,c)
            self.doc["verification_mode"] = ("independent_step_one_v04" if not self.settings.legacy_protocol
                                              else "common_nominal_center_bounded_independent_repeats")
            self.checkpoint("fast_and_current_pilot")
            if mode == "fast":
                for m in all_modes:
                    self.stage(f"verification/{key(m)}",self.verify,m)
                if joint:
                    for i in currents: self.stage(f"joint/{i}",self.joint_device,i,comps,False)
                return
        if mode == "semifull":
            comp = comps[0] if v8 else comp
            optimum = currents[0] if v8 and len(currents)==1 else self.optimal_current(comp)
            nominal_bias = self.settings.nominal_bias if self.settings.nominal_bias in currents else currents[0]
            modes = tuple(dict.fromkeys([(comp,nominal_bias),(comp,optimum)]))
            self.doc["semifull_reference_plan"] = dict(modes=modes, optimum=optimum,
                                                       deduplicated=optimum==nominal_bias)
            signal_keep = ("initial","maj_original","maj_auto","count2_reserve16",*STAT_MODELS,*NEURAL)
            signal_modes = tuple(dict.fromkeys([*((c,currents[0] if v8 and len(currents)==1 else self.optimal_current(c)) for c in comps),*modes]))
            self.doc["progress_stages"] = dict(n_stages=len(all_modes)*2+selections+2*len(modes)+len(signal_modes),by_kind={"fast":len(all_modes),"current_selection":selections,"reference":len(modes),"models":len(modes),"verification":len(all_modes),"scurves":len(signal_modes)})
        elif mode == "allinclusive":
            modes, signal_modes = all_modes,all_modes
            signal_keep = ("initial","maj_original","maj_auto","count2_reserve16",*STAT_MODELS,*NEURAL)
        else:
            modes = one_modes
            signal_modes,signal_keep = (),()
        if v8 and self.settings.model_mode=="both":
            signal_keep=(*signal_keep, *("replay_"+m for m in (*STAT_MODELS,*NEURAL))) if signal_keep else signal_keep
        self.doc["measurement_plan"] = dict(reference_modes=modes, signal_modes=signal_modes,
                                            signal_algorithms=signal_keep)
        self.save()
        self.require(modes)
        for m in modes:
            self.stage(f"reference/{key(m)}",self.full,m)
        self.checkpoint("reference")
        methods = STAT_MODELS + (NEURAL if mode != "statistical" else ())
        for m in modes:
            entry = self.store.get(f"reference/{key(m)}")[0]
            self.stage(f"models/{key(m)}",self.compare_models,m,methods,entry)
        self.checkpoint("models")
        for m in all_modes if mode in ("allinclusive","semifull") else modes:
            self.stage(f"verification/{key(m)}",self.verify,m)
        if joint:
            for i in currents: self.stage(f"joint/{i}",self.joint_device,i,comps,True)
        if signal_modes:
            self.checkpoint("verification")
        for m in signal_modes:
            self.stage(f"scurves/{key(m)}",self.signal,m,signal_keep)


def read_campaigns(root):
    paths = sorted((root/"campaigns").glob("*/metadata/campaign.json"),reverse=True)
    return [(p.parent.parent,read_json(p)) for p in paths]


def _config_signature(settings,limits,prep,kind,currents,*,historical=None):
    t = _physical_reference_spec(("CMP_B",settings.nominal_bias),settings,limits,prep,kind)
    v01 = read_json(ROOT/"calibration_campaign"/"release_v01.json")
    v03 = read_json(ROOT/"calibration_campaign"/"release_v03.json")
    v04 = read_json(ROOT/"calibration_campaign"/"release_v04.json")
    v05 = read_json(ROOT/"calibration_campaign"/"release_v05.json")
    release = read_json(ROOT/"calibration_campaign"/"release_v02.json")
    native_code = {name:sha256(ROOT/name) for name in v01["native_code"]}
    transport_hash = sha256(ROOT/"mgpd.py")
    if (native_code == release["native_code"] and transport_hash == release["transport_sha256"]
            and not settings.experimental_delta_tiles):
        native_code = v01["native_code"]
    else:
        native_code["mgpd.py"] = transport_hash
    physical = digest(dict(t, signal_lut=_lut_hashes(prep),
                           all_fixed={c:SPECS[c].fixed_threshold_codes(prep["upper"][c]) for c in SPECS},
                           native_code=native_code,
                           signal_protocol=sorted(settings.scurve_amplitudes_mv),
                           signal_nominal=prep["nominal_n"]))
    options = asdict(settings)
    # Physical signature includes the effective coordinates, not GUI/file origin.
    options.pop("masked_pixels",None)
    for k in ("results_dir","resume","generate_plots","export_analysis_archive","legacy_protocol","resume_v04",
              *RUNTIME_OPTIONS,*REFERENCE_OPTIONS,*V04_OPTIONS,*V05_OPTIONS):
        options.pop(k)
    if settings.noise_exposure_s is None and not settings.fixed_clock_profile and settings.voltage_model=="raw_lut":
        for k in ("noise_exposure_s","fixed_clock_profile","voltage_model"): options.pop(k)
    if settings.mode in ("fast","full_all","allinclusive"):
        options.pop("single_comparator")
    code = {p.relative_to(ROOT).as_posix():sha256(p)
            for p in (ROOT/"calibration_campaign").rglob("*.py")
            if not p.name.startswith("monitor")}
    if settings.fixed_clock_profile and not settings.version8:
        # The v7.6c persistence-only patch is compatible with v7.5c data.
        # Verify current bytes before using the explicitly sealed old hashes.
        from .release import verify_release
        verify_release(science_only=True, allow_user_profiles=True)
        compat = read_json(ROOT/"calibration_campaign"/"release_v06.json")["v75c_compatibility"]
        code.update(compat["campaign_code"])
    if settings.version8:
        from .release import verify_release
        verify_release(science_only=True,allow_user_profiles=True)
    model_hash = v01["model_manifest_sha256"]
    manifest = (ROOT/"MODEL_MANIFEST.csv").read_bytes()
    normalized = manifest.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
    if hashlib.sha256(normalized).hexdigest() != model_hash or any(
            sha256(ROOT/name) != expected for name,expected in v01["frozen_weights"].items()):
        raise ValueError("Контрольные суммы замороженных моделей или содержимое манифеста изменились")
    plan = ReferencePlan.from_settings(settings,limits)
    reference_in_mode=settings.mode not in ("fast","verification","scurves")
    if reference_in_mode and not plan.historical_fixed(limits):
        options["reference"] = dict(plan.signature(),grid=plan.codes,trims=plan.trims)
    if historical is not None or settings.legacy_protocol or settings.resume_v04:
        from .release import verify_release
        verify_release(science_only=True)
        code = v04["campaign_code"] if settings.legacy_protocol or settings.resume_v04 else v05["campaign_code"]
        options.pop("nominal_bias_lsb")
    if settings.legacy_protocol and v04 and code==v04["campaign_code"]:
        code = v03["campaign_code"]
        if (not reference_in_mode or plan.historical_fixed(limits)) and not settings.experimental_delta_tiles:
            code = v01["campaign_code"]
    elif not settings.legacy_protocol:
        options["measurement_v04"]={k:getattr(settings,k) for k in V04_OPTIONS}
        if not settings.resume_v04 and settings.mode in ("scurves","semifull","allinclusive"):
            options["scurve_v05"]={k:getattr(settings,k) for k in V05_OPTIONS}
    return physical,digest(dict(physical=physical,options=options,limits=asdict(limits),
                                modes=list(currents),code=code,models=model_hash))


def _new_campaign(root,settings,limits,prep,kind,physical,signature):
    name = fresh_id()
    path = root/"campaigns"/name
    (path/"metadata").mkdir(parents=True)
    doc = dict(id=name, schema=SCHEMA, release_schema="kpx-v8-campaign-1" if settings.version8 else "legacy", software_version="v10.2" if settings.version8 else "v7.6c" if settings.fixed_clock_profile else SOFTWARE_VERSION,
               measurement_protocol=MEASUREMENT_PROTOCOL if settings.legacy_protocol else
                   "kpx-v04" if settings.resume_v04 else "kpx-v05",
               threshold_estimator=V04_NOISE_ESTIMATOR if _adaptive_noise(settings) else THRESHOLD_ESTIMATOR,
               scientific_method=SCIENTIFIC_METHOD, created=utc(), source=kind, mode=settings.mode,
               reference_plan=ReferencePlan.from_settings(settings,limits).signature(),
               config=asdict(settings), limits=asdict(limits), signature=signature,
               physical_signature=physical, stages={}, dependencies=DEPENDENCIES,
               acquisition_status="pending", analysis_status="pending", pixels=limits.pixels,
               masked=prep["masked"], active_pixels=[p for p in limits.pixels if p not in prep["masked"]],
               window_specs={k:asdict(s) for k,s in SPECS.items()},
               exposure_source=prep["document"]["exposure_source"],
               hardware_profile=prep.get("hardware_profile"),
               nominal_bias_lsb=settings.nominal_bias,
               approximate_current_unit="bias_code_plus_nominal_nA_no_traceable_calibration")
    if settings.version8:
        from .charge import charge_context
        doc["charge_context"] = charge_context(prep["config"].gain_code)
        doc["current_model_context"] = {str(c): current_model_context(c) for c in settings.current_codes}
        doc["effective_target_bias_code"] = settings.target_bias
    doc["voltage_model"]=settings.voltage_model
    doc["voltage_scale_note"]="Effective local linear scale; LUT residual is not fit covariance or traceable voltage uncertainty" if settings.voltage_model!="raw_lut" else "Original LUT"
    write_json(path/"metadata"/"campaign.json",doc)
    inputs = path/"metadata"/"luts"
    inputs.mkdir()
    for k,lut in {**prep["thresholds"],**prep["references"]}.items():
        shutil.copyfile(lut.source_path,inputs/(k+".csv"))
    shutil.copyfile(ROOT/"MODEL_MANIFEST.csv",path/"metadata"/"MODEL_MANIFEST.csv")
    write_json(path/"metadata"/"voltages.json",{
        c: {"mv":[_finite(v) for v in x],"source":prep["voltage_source"][c],
            "upper":prep["upper"][c], "model":prep["voltage_model"],
            "raw_mv":[_finite(v) for v in prep["voltage_raw"][c]],
            "lut_residual_mv":[_finite(v) for v in prep["voltage_residual"][c]],
            "local_calibration_rms_mv":[_finite(v) for v in prep["voltage_local_rms"][c]]} for c,x in prep["voltage"].items()})
    write_json(path/"metadata"/"protocol.json",{
        "settings":prep["document"], "pulses":prep["pulses"],
        "nominal_pulses":prep["nominal_n"], "threshold_settling_s":settings.threshold_settling_s,
        "lut_sha256":_lut_hashes(prep),
        "target_policy":f"{settings.target_bias} NUM16 pilot, frozen across currents",
        "reference_bias":settings.target_bias,
        "auto_policy":"maximum positive coverage; fewer saturated; larger code reserve; closest nominal; code",
        "current_policy":"hits at 2 mV, coverage, RMSE, edge codes, saturation, median width, bias code",
        "features":doc["threshold_estimator"], "schema":SCHEMA})
    return path,doc


def execute(mode, *, config=None, backend=None, limits=None, currents=CURRENTS,
            source_path=None, resume_from=None, monitor=None):
    """Run a measurement mode. Tests can pass the actual measurement interface."""
    settings = replace(config or Settings.from_user(),mode=mode)
    limits = limits or Limits()
    settings.validate()
    limits.validate()
    root = result_root(settings)
    if settings.fixed_clock_profile and backend is None and mode!="analysis":
        raise ValueError("Use start_kpx_v8.bat for fixed production measurements")
    if mode == "analysis":
        from .offline import analyze_saved
        campaigns = read_campaigns(root) if not source_path else []
        paths = [p for p,d in campaigns if not settings.campaign_id or d["id"]==settings.campaign_id]
        selected = Path(source_path) if source_path else paths[0] if paths else None
        if selected is None:
            raise FileNotFoundError("Нет сохраненной кампании для анализа")
        return analyze_saved(selected,root,settings)
    if resume_from:
        selected = Path(resume_from).expanduser().resolve()
        if selected.parent.name != "campaigns":
            raise ValueError("Для продолжения укажите каталог <RESULTS_DIR>/campaigns/<id>")
        root = selected.parent.parent
    if settings.version8:
        currents=tuple(settings.current_codes)
    elif mode in ("fast","full_all","semifull","allinclusive"):
        currents = CURRENTS
    if (limits != Limits() or tuple(currents)!=CURRENTS) and backend is None:
        raise ValueError("Сокращенные сетки доступны только программному backend")
    kind = backend.kind if backend is not None else "hardware"
    with lock(root/".campaign.lock"):
        found = read_campaigns(root)
        historical = None
        if resume_from:
            original = next((doc for p,doc in found if p == selected),None)
            if original is None:
                raise FileNotFoundError(f"Нет кампании {selected}")
            if original.get("source") != kind or original.get("mode") != mode:
                raise ValueError("Для продолжения нужны исходный аппаратный источник и режим кампании")
            version = original.get("software_version") or "v01"
            if settings.version8 and version!="v10.2":
                raise ValueError("Кампании прежних версий доступны только для анализа. Продолжайте в исходном релизе.")
            if version in ("v01","v02","v03","v04","v05"):
                historical = version
            if original.get("software_version") in (None,"v01","v02"):
                settings = legacy_settings(settings)
            else:
                options=original["config"]
                restored={k:options[k] for k in REFERENCE_OPTIONS if k in options}
                if original["software_version"]=="v03":
                    restored.update(measurement_profile="strict" if options.get("reference_repeat_policy")=="fixed"
                                    and options.get("reference_global_code_min")==0
                                    and options.get("reference_global_code_max")==1023 else "bounded",
                                    noise_profile=None,scurve_profile=None,count_repeat_policy=None,legacy_protocol=True)
                else:
                    restored.update({k:options[k] for k in (*V04_OPTIONS,*V05_OPTIONS,"legacy_protocol") if k in options})
                    if original["software_version"]=="v04":
                        restored.update(scurve_protocol="v04",resume_v04=True)
                    elif options.get("resume_v04"):
                        restored["resume_v04"]=True
                restored["scurve_amplitudes_mv"]=tuple(options.get("scurve_amplitudes_mv",(20,40,80)))
                settings=replace(settings,**restored)
            original_config = original["config"]
            restored = {name: original_config[name] for name in (
                "chip_id","single_comparator","campaign_id","exposure_s","threshold_settling_s",
                "fast_repeats","full_repeats","verification_repeats","reference_policy",
            ) if name in original_config}
            restored["nominal_bias_lsb"] = original_config.get("nominal_bias_lsb",HISTORICAL_BIAS_LSB)
            settings = replace(settings, **restored)
        settings.validate()
        prepared = prepare(settings,limits)
        profile = getattr(backend,"hardware_profile",None)
        if profile:
            if profile.get("shutter_us") != settings.exposure_us:
                raise ValueError("Экспозиция backend расходится с настройками научной кампании")
            if settings.fixed_clock_profile and kind!="emulator" and profile.get("noise_shutter_us")!=settings.noise_exposure_us:
                raise ValueError("Noise exposure mismatch")
            prepared["hardware_profile"] = profile
            if not historical or kind != "hardware":
                prepared["hardware_signature"] = backend.hardware_signature
            prepared["document"]["exposure_source"] = profile["exposure_source"]
            prepared["document"]["hardware_profile"] = profile
        physical,signature = _config_signature(settings,limits,prepared,kind,currents,historical=historical)
        resumed = [(p,d) for p,d in found if d["signature"]==signature and d["analysis_status"]!="complete"]
        if resume_from:
            resumed = [(p,d) for p,d in resumed if p == selected]
            if not resumed:
                raise ValueError("Кампания завершена или параметры, ПО, сетка или модели несовместимы")
        if (settings.resume or resume_from) and resumed:
            path,doc = resumed[0]
            if not (path/"raw"/"campaign.sqlite").is_file() and doc["stages"]:
                raise FileNotFoundError("У прерванной кампании отсутствует исходная SQLite")
            if doc.get("software_version") is None:
                doc["software_version"] = "v01"
            doc["last_runner_version"] = "v10.2" if settings.version8 else "v7.6c" if settings.fixed_clock_profile else SOFTWARE_VERSION
            print(f"Продолжение {path.name}. Совместимых незавершенных кампаний: {len(resumed)}",flush=True)
        else:
            path,doc = _new_campaign(root,settings,limits,prepared,kind,physical,signature)
        source = None
        if mode in ("verification","scurves"):
            previous = [p for p,d in found if d["physical_signature"]==physical and p!=path
                        and (settings.campaign_id is None or p.name==settings.campaign_id)]
            for p in previous if not settings.version8 or settings.reuse_saved_maps else []:
                if not (p/"raw"/"campaign.sqlite").is_file():
                    continue
                with Store(p/"raw"/"campaign.sqlite",read_only=True) as db:
                    has_maps = any(db.names(f"map/{key(m)}/") for m in (tuple((c,i) for c in settings.comparators for i in currents) if settings.version8 else full_plan(settings.single_comparator,currents)))
                if has_maps:
                    source = p
                    break
            pinned = doc.get("map_source")
            if source_path:
                source = Path(source_path).expanduser().resolve()
                if pinned and source.name != pinned:
                    raise ValueError(f"Для продолжения требуется исходный каталог карт {pinned}")
            elif doc.get("map_source_path"):
                source = Path(doc["map_source_path"])
            elif pinned:
                source = root/"campaigns"/pinned
            if (settings.campaign_id or pinned) and source is None:
                raise FileNotFoundError(f"Нет совместимых исходных карт {pinned or settings.campaign_id}")
            if source is not None:
                origin = read_json(source/"metadata"/"campaign.json")
                if origin is None or not (source/"raw"/"campaign.sqlite").is_file():
                    raise FileNotFoundError(f"Исходный каталог карт недоступен: {source}")
                if origin["physical_signature"] != physical:
                    raise ValueError(f"Исходные карты кампании {source.name} несовместимы")
            doc["map_source"] = source.name if source else None
            doc["map_source_path"] = str(source.resolve()) if source else None
        metadata = path/"metadata"/"campaign.json"
        if doc["acquisition_status"] != "complete":
            doc["acquisition_status"] = "running"
            doc["process_id"] = os.getpid()
            doc["process_host"] = socket.gethostname()
            doc["process_started_utc"] = utc()
            doc["execution_session"] = fresh_id()
            if profile:
                doc.setdefault("hardware_sessions",{})[doc["execution_session"]] = profile
            write_json(metadata,doc)
            if monitor is not None and settings.enable_live_gui:
                try:
                    monitor(path,root)
                except (OSError,ValueError) as error:
                    print(f"Монитор не открылся: {error}",flush=True)
            try:
                refs = References(root)
                references_only = False
                if mode in ("full_single","full_all","statistical","neural","allinclusive"):
                    target_comp = None if mode in ("full_all","allinclusive") else settings.single_comparator
                    if settings.reference_policy in ("reuse","require"):
                        hashes = _lut_hashes(prepared)
                        missing = [key(m) for m in (tuple((c,i) for c in settings.comparators for i in currents) if settings.version8 else full_plan(target_comp,currents))
                                   if not refs.lookup(_reference_spec(m,settings,limits,prepared,kind,hashes))]
                        if missing and settings.reference_policy == "require":
                            raise FileNotFoundError("Нет завершенных совместимых эталонов: "
                                                    + ", ".join(missing) + ". Полный скан по require не запущен.")
                        references_only = not missing and mode in ("full_single","full_all")
                from .hardware_owner import physical_owner
                native_lock = (physical_owner(legacy=True)
                               if backend is None and not references_only else nullcontext())
                instrument_context = (nullcontext(backend or SimpleNamespace(kind=kind)) if references_only
                                      else backend_context(prepared,settings,limits,backend))
                with native_lock, pipeline(instrument_context,
                        settings.enable_pipeline and not references_only and not settings.legacy_protocol,
                        settings.compute_workers) as instrument:
                    with Store(path/"raw"/"campaign.sqlite",chain_commit=settings.sqlite_chain_commit) as db:
                        c = Campaign(path,root,doc,db,instrument,prepared,settings,limits)
                        c.refs = refs
                        try:
                            c.execute(mode,currents,source)
                        finally:
                            c.close_progress()
                            with suppress(OSError):
                                db.flush()
                                c.save_session_resources()
            except BaseException as error:
                doc["acquisition_status"] = "interrupted"
                doc["last_error"] = str(error)
                write_json(metadata,doc)
                if isinstance(error,OSError) and error.filename:
                    print("Ошибка файловой системы. Проверьте доступ к файлам и продолжите ту же кампанию.",flush=True)
                elif isinstance(error,(OSError,ConnectionError)):
                    print("Проверьте причину сбоя и штатное состояние стенда перед продолжением.",flush=True)
                raise
            doc["acquisition_status"] = "complete"
            doc.pop("last_error",None)
            write_json(metadata,doc)
        from .analysis import analyze
        doc["analysis_status"] = "running"
        write_json(metadata,doc)
        try:
            analyze(path,root,settings,update=False)
        except BaseException as error:
            doc["analysis_status"] = "interrupted"
            doc["analysis_error"] = str(error)
            write_json(metadata,doc)
            raise
        doc["analysis_status"] = "complete"
        doc.pop("analysis_error",None)
        write_json(metadata,doc)
    return path
