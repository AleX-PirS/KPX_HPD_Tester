"""Finite scan plans and extraction of noise and signal observables."""

from collections import deque
from dataclasses import dataclass, field
import time
from functools import lru_cache

import numpy as np

from .backend import SATURATED, VALID, Frame
from .settings import SPECS
from .reference import assess_frame, required_repeat
from .observations import FrameLedger, Origin, read_slots

FEATURES = ("center", "width", "uncertainty", "amplitude", "background", "r2",
            "asymmetry", "points", "usable_points", "repeats", "saturated", "status")
FIT_OK, FIT_BROAD, OUTSIDE, NO_SIGNAL, UNAVAILABLE, CLIPPED = (1, 2, 3, 4, 5, 6)
STATUS_LABELS = {
    FIT_OK: "strict_fit", FIT_BROAD: "broad_fit", OUTSIDE: "unbracketed_or_too_narrow",
    NO_SIGNAL: "no_positive_counts", UNAVAILABLE: "insufficient_usable_points",
    CLIPPED: "saturation_obstructs_fit",
}


@dataclass
class Profile:
    codes: np.ndarray
    voltage: np.ndarray
    counts: np.ndarray
    saturated: np.ndarray
    origin: np.ndarray | None = None
    learned: dict | None = None
    evidence: dict | None = None

    _aggregates: dict = field(default_factory=dict, init=False, repr=False)

    def aggregate(self, allow_saturation=False):
        if allow_saturation in self._aggregates:
            return self._aggregates[allow_saturation]
        usable = np.isfinite(self.counts)
        if not allow_saturation:
            usable &= ~self.saturated
        n = usable.sum(axis=1)
        summed = np.where(usable, self.counts, 0).sum(axis=1)
        mean = np.divide(summed, n, out=np.full(n.shape, np.nan), where=n > 0)
        dif = np.where(usable, self.counts - mean[:, None, :], 0)
        sem = np.sqrt(np.divide((dif**2).sum(1), n * (n-1),
                                out=np.full(n.shape, np.nan), where=n > 1))
        self._aggregates[allow_saturation] = (mean, sem, n)
        return self._aggregates[allow_saturation]

    def model_counts(self):
        if self.origin is None:
            return self.counts
        return np.where(self.origin==Origin.INFERRED_ZERO,0.,self.counts)

    def combine(self, other):
        return Profile(np.r_[self.codes, other.codes], np.r_[self.voltage, other.voltage],
                       np.concatenate([self.counts, other.counts]),
                       np.concatenate([self.saturated, other.saturated]),
                       np.concatenate([self.origin,other.origin]) if self.origin is not None
                       and other.origin is not None else None)


class Scanner:
    def __init__(self, backend, store, prepared, settings, limits, progress=None, *, campaign_id=None):
        self.backend, self.store, self.prepared = backend, store, prepared
        self.settings, self.limits, self.progress = settings, limits, progress
        self.campaign_id=campaign_id
        self.joint_trims=None
        self.pixels = tuple(p for p in limits.pixels if p not in prepared["masked"])
        self.index = {p: j for j, p in enumerate(self.pixels)}
        self._last = 0.

    def scan(self, name, mode, trim, grid, repeats, *, pixels=None, upper=None, amplitude=None,
             signal=False, tile=(), settle=None, profile=True, adaptive_reference=False):
        grid = tuple(dict.fromkeys(int(k) for k in grid))
        pixels = self.pixels if pixels is None else tuple(pixels)
        p_index = [self.index[p] for p in pixels]
        upper = self.prepared["upper"][mode[0]] if upper is None else int(upper)
        trim = tuple(int(k) for k in trim)
        if not grid or not pixels or len(pixels) != len(set(pixels)) or len(trim) != len(self.pixels):
            raise ValueError(f"Пустой или неоднозначный измерительный план {name}")
        doc = {"mode": mode, "trim": trim, "pixel_indices": p_index, "grid": grid,
               "repeats": repeats, "upper": upper, "window": SPECS[mode[0]].name,
               "amplitude": amplitude, "signal": signal, "tile": tile, "settle": settle,
               "source": self.backend.kind}
        if self.joint_trims is not None:
            doc["joint_trims"]=self.joint_trims
        if adaptive_reference:
            doc["repeat_policy"] = "adaptive_nonzero"
            return self.adaptive_scan(name, mode, doc, pixels)
        self.store.scan(name, doc)
        present = self.store.present(name)
        total = len(grid) * repeats
        voltage = self.prepared["voltage"][mode[0]]
        values = profile_buffer(doc, voltage) if profile else None
        positions = {g: index for index, g in enumerate(grid)} if profile else None
        if profile and present:
            for g, r, frame in self.store.frames(name):
                set_sample(values, positions[g], r, frame)
        resumed = len(present)
        done = resumed
        recent = deque(maxlen=32)
        previous = time.monotonic()
        for code in grid:
            for repeat in range(repeats):
                if (code, repeat) in present:
                    continue
                args = dict(amplitude=amplitude, signal=signal, tile=tile, settle=settle)
                if self.joint_trims is not None:
                    args["joint_trims"]=self.joint_trims
                if self.backend.kind == "replay":
                    args["repeat"] = repeat
                frame = self.store.take(name, code, repeat, len(pixels),
                                lambda: self.backend.acquire(mode, upper, trim, code, pixels, **args),
                                self.backend.kind)
                if profile:
                    set_sample(values, positions[code], repeat, frame)
                done += 1
                now = time.monotonic()
                recent.append(now-previous)
                if self.progress and (now-self._last >= self.limits.report_interval_s):
                    frame_s = sum(recent)/len(recent)
                    eta = frame_s*(total-done)
                    self.progress(name, mode, code, repeat+1, done, total, eta,
                                  store=self.store,scan=doc,frame_s=frame_s)
                    self._last = now
                previous = time.monotonic()
        return values

    def adaptive_scan(self, name, mode, doc, pixels):
        self.store.scan(name, doc)
        saved = self.store.shot_metadata(name)
        grid, trim, upper = doc["grid"], doc["trim"], doc["upper"]

        def first_or_second(code, repeat):
            key = (code, repeat)
            if key not in saved:
                def action():
                    return self.backend.acquire(mode,upper,trim,code,pixels,**({"joint_trims":self.joint_trims} if self.joint_trims is not None else {}))
                def assess(frame):
                    evidence = assess_frame(frame)
                    if repeat==0:
                        evidence["reference_second"] = ("required" if required_repeat(
                            evidence["reference_frame_status"]) else "intentionally_skipped")
                    else:
                        evidence["reference_second"] = "recorded"
                    return evidence
                frame = self.store.take(name,code,repeat,len(pixels),action,
                                        self.backend.kind,assess=assess)
                saved[key] = frame.details
            evidence = saved[key].get("reference_frame_status")
            if evidence not in ("zero","positive","incomplete"):
                raise RuntimeError(f"В эталоне нет решения о повторах {name} G={code} R={repeat}")
            return evidence

        elapsed = deque(maxlen=32)
        summary = dict(planned=len(grid),complete=0,first=0,second=0,skipped=0,positive=0,
                       incomplete=0,samples=0,valid_samples=0,
                       g_min=grid[0],g_max=grid[-1])
        for i, code in enumerate(grid,1):
            start = time.monotonic()
            before = len(saved)
            first = first_or_second(code,0)
            second = first_or_second(code,1) if required_repeat(first) else None
            if second is None and (code,1) in saved:
                raise RuntimeError(f"Исключенный повтор уже присутствует: {name} G={code}")
            complete = first!="incomplete" and second!="incomplete"
            summary["complete"] += complete
            summary["incomplete"] += not complete
            summary["first"] += 1
            summary["second"] += second is not None
            summary["skipped"] += second is None
            summary["positive"] += first=="positive"
            summary["samples"] += len(pixels)*(1+int(second is not None))
            summary["valid_samples"] += saved[code,0]["reference_valid_pixels"]
            if second is not None:
                summary["valid_samples"] += saved[code,1]["reference_valid_pixels"]
            now = time.monotonic()
            if len(saved) != before:
                elapsed.append((now-start)/(len(saved)-before))
            if self.progress and (now-self._last >= self.limits.report_interval_s or i==len(grid)):
                frame_s = sum(elapsed)/len(elapsed) if elapsed else None
                duration = (len(grid)-i)*(1+summary["second"]/i)*(frame_s or 0.)
                self.progress(name,mode,code,2 if second is not None else 1,
                              summary["complete"],len(grid),duration,store=self.store,
                              scan=dict(doc,reference_progress=dict(summary)),frame_s=frame_s)
                self._last = now
        if set(saved) - {(g,r) for g in grid for r in (0,1)}:
            raise RuntimeError(f"Эталон содержит точки вне плана {name}")
        return summary

    def noise(self, name, mode, trim, budget, repeats, *, pixels=None, center=None,
              prior_halfwidth=16., shared=None, expand=True):
        if self.settings.noise_policy == "adaptive" and not self.settings.legacy_protocol:
            from .adaptive_noise import AdaptiveNoiseScanner
            return AdaptiveNoiseScanner(self).acquire(name,mode,trim,pixels=pixels,center=center,
                        prior_halfwidth=prior_halfwidth,expand=expand)
        if self.settings.noise_policy=="strict" and not self.settings.legacy_protocol:
            return self.scan(name,mode,trim,self.limits.globals,self.settings.full_repeats,pixels=pixels)
        if self.settings.noise_policy=="bounded" and not self.settings.legacy_protocol:
            from .reference import ReferencePlan
            plan=ReferencePlan.from_settings(self.settings,self.limits)
            if self.backend.kind=="replay":
                ledger=FrameLedger(self,name,mode,trim,plan.codes,self.pixels if pixels is None else pixels,
                                   role="bounded_noise")
                values=profile_buffer(ledger.doc,self.prepared["voltage"][mode[0]])
                slots=np.arange(values.counts.shape[2])
                for i,g in enumerate(plan.codes):
                    first=ledger.read(g,0,slots,reason="bounded_noise")
                    set_sample(values,i,0,first)
                    if first.details["reference_frame_status"]!="zero":
                        set_sample(values,i,1,ledger.read(g,1,slots,reason="bounded_repeat"))
                values.origin=None
                return values
            if plan.adaptive:
                self.scan(name,mode,trim,plan.codes,plan.repeats,pixels=pixels,adaptive_reference=True)
                return load_profile(self.store,name,dict(self.store.scan_docs())[name],
                                    self.prepared["voltage"][mode[0]])
            return self.scan(name,mode,trim,plan.codes,plan.repeats,pixels=pixels)
        return self.bounded(name,mode,trim,budget,repeats,pixels=pixels,center=center,
                            prior_halfwidth=prior_halfwidth,shared=shared)

    def count_scan(self, name, mode, trim, grid):
        if not self.settings.adaptive_counts:
            return self.scan(name,mode,trim,grid,self.settings.fast_repeats)
        ledger=FrameLedger(self,name,mode,trim,grid,self.pixels,role="counts",
                           extra=dict(ranking_statistic="first_physical_observation_for_all_NUM"))
        profile=profile_buffer(ledger.doc,self.prepared["voltage"][mode[0]])
        slots=np.arange(len(self.pixels),dtype=int)
        start=time.monotonic()
        for i,g in enumerate(grid):
            begin=time.monotonic()
            first=ledger.read(g,0,slots,reason="common_count_grid")
            if first is not None:
                set_sample(profile,i,0,first)
            else:
                profile.origin[i,0,slots]=Origin.INVALID
            if first is None or first.details["reference_frame_status"]!="zero":
                second=ledger.read(g,1,slots,reason="count_repeat_positive_or_invalid")
                if second is not None:
                    set_sample(profile,i,1,second)
                else:
                    profile.origin[i,1,slots]=Origin.INVALID
            else:
                profile.origin[i,1,slots]=Origin.SKIPPED_REPEAT
            now=time.monotonic()
            if self.progress and (now-self._last>=self.limits.report_interval_s):
                self.progress(name,mode,g,1,i+1,len(grid),max(0,len(grid)-i-1)*(now-start)/(i+1),
                              store=self.store,scan=ledger.doc,frame_s=now-begin)
                self._last=now
        return profile

    def bounded(self, name, mode, trim, budget, repeats, *,
                pixels=None, center=None, prior_halfwidth=16., shared=None):
        """One graded grid and one limited refinement. All acquired codes remain visible."""
        voltage = self.prepared["voltage"][mode[0]]
        candidates = np.asarray(self.limits.globals)
        finite = candidates[np.isfinite(voltage[candidates])]
        if not finite.size:
            raise ValueError("Калибровочная таблица не покрывает планируемую сетку")
        if center is None:
            region = finite
        else:
            region = finite[np.abs(voltage[finite]-center) <= prior_halfwidth]
            if region.size < 3:
                region = finite
        region = region[np.argsort(voltage[region], kind="stable")]
        shared = min(repeats, shared) if shared is not None else repeats
        first = spread(region, max(3, budget // 2))
        coarse_name = name + "/base"
        coarse = self.scan(coarse_name, mode, trim, first, repeats, pixels=pixels)
        mean, _, _ = coarse.aggregate()
        peak = np.where(np.isfinite(mean), mean, -1.)
        peak_val = peak.max(0)
        center_at = coarse.voltage[np.argmax(peak, axis=0)]
        free = np.asarray([k for k in region if k not in first])
        remaining = budget - len(first)
        if not free.size or remaining < 1:
            return coarse
        passable = center_at[peak_val > 0]
        if len(passable):
            # One quota shared by all parallel pixels. Favor codes near measured maxima.
            spacing = np.abs(voltage[free, None] - passable).min(1)
            use = sorted(range(len(free)), key=lambda j: (spacing[j], int(free[j])))
            chosen = free[use[:remaining]]
        else:
            chosen = spread(free, remaining)
        fine = self.scan(name + "/fine", mode, trim, sorted(chosen), shared, pixels=pixels)
        if coarse.counts.shape[1] != fine.counts.shape[1]:
            pad = ((0, 0), (0, repeats - shared), (0, 0))
            fine = Profile(fine.codes, fine.voltage,
                           np.pad(fine.counts, pad, constant_values=np.nan),
                           np.pad(fine.saturated, pad, constant_values=False))
        return coarse.combine(fine)


def spread(codes, limit):
    if len(codes) <= limit:
        return tuple(int(k) for k in codes)
    index = np.rint(np.linspace(0, len(codes)-1, limit)).astype(int)
    return tuple(int(k) for k in np.asarray(codes)[index])


def profile_buffer(doc, voltage):
    codes = np.asarray(doc["grid"], int)
    shape = (len(codes), int(doc["repeats"]), len(doc["pixel_indices"]))
    origin=np.full(shape,Origin.NOT_MEASURED,dtype=np.uint8) if doc.get("measurement_kernel")=="v04" else None
    return Profile(codes, np.asarray(voltage)[codes], np.full(shape, np.nan), np.zeros(shape, bool),origin)


def set_sample(profile, index, repeat, frame):
    values=frame.mean_input(allow_saturation=True)
    if profile.origin is None:
        profile.counts[index, repeat] = values
        profile.saturated[index, repeat] = (frame.flags & SATURATED) != 0
    else:
        slots=read_slots(frame.details,profile.counts.shape[2])
        if "observation_origin" in frame.details:
            provenance=np.asarray(frame.details["observation_origin"],dtype=np.uint8)
        else:
            provenance=np.where(~np.isfinite(values),Origin.INVALID,
                                 np.where(values==0,Origin.MEASURED_ZERO,Origin.MEASURED))
        measured=np.isin(provenance,(Origin.MEASURED,Origin.MEASURED_ZERO))
        profile.counts[index,repeat,slots]=np.where(measured,values,np.nan)
        profile.saturated[index,repeat,slots]=(frame.flags&SATURATED)!=0
        profile.origin[index,repeat,slots]=provenance
        if repeat==0 and frame.details.get("reference_second")=="intentionally_skipped":
            profile.origin[index,1,slots]=Origin.SKIPPED_REPEAT


def load_profile(store, name, doc, voltage):
    profile = profile_buffer(doc, voltage)
    index = {k: j for j, k in enumerate(profile.codes)}
    for code, repeat, frame in store.frames(name):
        set_sample(profile, index[code], repeat, frame)
    if profile.origin is not None and doc.get("role")=="noise":
        entry=store.get(f"noise_state/{name}")
        if entry:
            meta,evidence=entry
            if "inferred_end" in evidence:
                base=set(meta["base_grid"])
                zone=np.array([i for i,g in enumerate(profile.codes) if g in base],dtype=int)
                cutoff=evidence["inferred_end"]
                infer=(profile.codes[zone,None]>cutoff[None,:])&(cutoff[None,:]>=0)
                view=profile.origin[zone,0]
                profile.origin[zone,0]=np.where(infer&(view==Origin.NOT_MEASURED),Origin.INFERRED_ZERO,view)
                extra=np.flatnonzero(~np.isin(profile.codes,meta["base_grid"]))
                omit=np.flatnonzero(~np.isin(np.arange(len(cutoff)),meta.get("extended_pixels",[])))
                profile.origin[extra[:,None],:,omit[None,:]]=Origin.OUTSIDE_RANGE
            profile.evidence=evidence
        if store.db.execute("SELECT 1 FROM sqlite_master WHERE name='rejected_shots'").fetchone():
            for g,r,meta in store.db.execute(
                    "SELECT global_code,repeat,metadata FROM attempts WHERE scan=? AND status='partial' "
                    "AND NOT EXISTS (SELECT 1 FROM shots s WHERE s.scan=attempts.scan AND "
                    "s.global_code=attempts.global_code AND s.repeat=attempts.repeat)",(name,)):
                import json
                slots=read_slots(json.loads(meta),profile.counts.shape[2])
                profile.origin[index[g],r,slots]=Origin.INVALID
    return profile


def _collapse_voltage(volts, count):
    """Treat identical calibrated voltages as repeats of the same abscissa in a fit."""
    x, inverse = np.unique(volts, return_inverse=True)
    y = np.bincount(inverse, count) / np.bincount(inverse)
    return x, y


def noise_features(profile):
    if profile.learned is not None:
        return profile.learned
    if profile.origin is not None:
        from .adaptive_noise import estimator
        return estimator(profile,profile.evidence)
    return legacy_noise_features(profile)


def legacy_noise_features(profile, *, interval_baseline=False):
    """Fit the positive lobe in physical voltage, with explicit censoring.

    The log-quadratic fit estimates Gaussian center and sigma. A missing read
    never supports a zero-count baseline. The uncertainty combines sampling
    resolution and the regression covariance and is not a coverage interval.
    """
    mean, _, n = profile.aggregate()
    # Full-range scans have many zero counts. Fitting uses only the lobe,
    # leaving all of the original repeats and off-peak points in the database.
    info = np.full((len(FEATURES), mean.shape[1]), np.nan)
    f = dict(zip(FEATURES, info))
    f["points"][:] = len(profile.codes)
    f["usable_points"][:] = np.isfinite(mean).sum(0)
    f["repeats"][:] = n.sum(0)
    f["saturated"][:] = profile.saturated.sum(axis=(0, 1))
    f["status"][:] = UNAVAILABLE
    for j in range(mean.shape[1]):
        usable = np.isfinite(mean[:, j]) & np.isfinite(profile.voltage)
        if np.count_nonzero(usable) < 3:
            continue
        x, y = _collapse_voltage(profile.voltage[usable], mean[usable, j])
        if len(x) < 3:
            continue
        peak = int(np.argmax(y))
        baseline = (float(np.median(np.r_[y[:max(1,len(y)//10)],y[-max(1,len(y)//10):]]))
                    if interval_baseline else float(np.quantile(y,.10)))
        z = y - baseline
        f["amplitude"][j], f["background"][j] = z[peak], baseline
        if z[peak] <= 0:
            f["status"][j] = CLIPPED if f["saturated"][j] else NO_SIGNAL
            continue
        mask = z >= max(1., .07 * z[peak])
        left, right = peak, peak + 1
        while left > 0 and mask[left-1]:
            left -= 1
        while right < len(x) and mask[right]:
            right += 1
        f["status"][j] = CLIPPED if f["saturated"][j] else OUTSIDE
        if not (0 < left <= peak < right < len(x)) or right-left < 3:
            continue
        if z[left-1] > .5*z[peak] or z[right] > .5*z[peak]:
            continue
        core = slice(left, right)
        xx = x[core] - x[peak]
        yy = np.log(z[core])
        X = np.c_[xx**2, xx, np.ones_like(xx)]
        if interval_baseline:
            widths=x[left+1:right+1]-x[left-1:right-1]
            weight=widths/widths.mean()
            factor=np.sqrt(weight)
            design=X*factor[:,None]
            response=yy*factor
        else:
            design,response=X,yy
        p, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
        a, b, d = p
        if rank < 3 or a >= 0:
            continue
        center = -b/(2*a)
        sigma = np.sqrt(-1/(2*a))
        if not (xx[0] <= center <= xx[-1]) or sigma > x[right] - x[left-1]:
            continue
        # Reject gaps near the fitted peak wider than the resolved lobe.
        local_step = float(np.max(np.diff(x[left-1:right+1])))
        residual = response-design@p
        total_variation=(np.sum(weight*(yy-np.average(yy,weights=weight))**2) if interval_baseline
                         else ((yy-yy.mean())**2).sum())
        r2 = 1 - (residual**2).sum()/max(1e-10,total_variation)
        if r2 < .65 or local_step > 4*sigma:
            continue
        grad = np.array([b/(2*a*a), -1/(2*a), 0.])
        cov = np.linalg.pinv(design.T@design)*float((residual**2).sum())/max(1, len(yy)-3)
        f["center"][j], f["width"][j], f["r2"][j] = center+x[peak], sigma, r2
        f["uncertainty"][j] = np.hypot(local_step/np.sqrt(12), np.sqrt(max(0., grad@cov@grad)))
        f["amplitude"][j] = np.exp(d-b*b/(4*a))
        x0 = f["center"][j]
        lhs = x0 - x[left-1]
        rhs = x[right] - x0
        f["asymmetry"][j] = (rhs-lhs)/(rhs+lhs)
        f["status"][j] = FIT_OK if len(yy) >= 5 and r2 >= .85 and not f["saturated"][j] else FIT_BROAD
    return f


class Replay:
    """The policy can only request a paid frame from the immutable reference."""
    kind = "replay"

    def __init__(self, reference, prepared, settings, limits, *, retrospective=None, stop=None):
        self.reference, self.prepared, self.settings, self.limits = reference, prepared, settings, limits
        self.index = {p: j for j, p in enumerate(p for p in limits.pixels if p not in prepared["masked"])}
        self._frame = lru_cache(maxsize=256)(reference.frame)
        self.scans = dict(reference.scan_docs())
        self.retrospective = retrospective
        self.allow_inferred = not settings.version8
        self.stop=stop
        self.request_frames=0
        self.unavailable_samples = self.requested_samples = 0
        self.inferred_samples = 0
        self.skipped_samples=self.outside_samples=self.invalid_samples=0
        self._state=lru_cache(maxsize=32)(lambda name:reference.get(f"noise_state/{name}"))
        self._grids={name:frozenset(doc["grid"]) for name,doc in self.scans.items()}

    def acquire(self, mode, upper, trim, code, pixels, *, amplitude=None, signal=False,
                tile=(), settle=None, repeat=0):
        if self.stop is not None and self.stop.is_set():
            from .interfaces import StopRequested
            raise StopRequested("Остановка перед виртуальной экспозицией")
        self.request_frames+=1
        if amplitude is not None or signal or tile or upper != self.prepared["upper"][mode[0]]:
            raise ValueError("В полном шумовом эталоне нет этого режима измерения")
        result = np.zeros((2, len(pixels)), "<u2")
        flags = np.zeros(len(pixels), "u1")
        selection = np.asarray([self.index[p] for p in pixels], dtype=np.intp)
        requested = np.asarray(trim)[selection]
        # Only paid NUM values and the requested global code reach the oracle.
        origin=np.full(len(pixels),Origin.UNAVAILABLE,dtype=np.uint8)
        for k in np.unique(requested):
            name=f"full/{k:02d}"
            alt=f"anchor/{k:02d}"
            if code in self._grids.get(alt,()):
                name=alt
            where=np.flatnonzero(requested==k)
            if code not in self._grids.get(name,()):
                origin[where]=Origin.OUTSIDE_RANGE
                continue
            if self.retrospective is not None and not self.retrospective.exposed(name,int(k),code,repeat):
                continue
            frame=self._frame(name,code,repeat)
            indices=selection[where]
            if self.scans[name].get("measurement_kernel")=="v04":
                entry=self._state(name)
                local={pos:j for j,pos in enumerate(self.scans[name]["pixel_indices"])}
                local_idx=np.array([local.get(int(pos),-1) for pos in indices])
                if entry and repeat==0 and code in entry[0]["base_grid"]:
                    present=local_idx>=0
                    end=np.full(len(where),-1)
                    end[present]=entry[1]["inferred_end"][local_idx[present]]
                    if self.allow_inferred:
                        origin[where[(end>=0)&(code>end)]]=Origin.INFERRED_ZERO
                if repeat==1:
                    first=self._frame(name,code,0)
                    if first and first.details.get("reference_frame_status")=="zero":
                        got=read_slots(first.details,len(local))
                        origin[where[np.isin(local_idx,got)]]=Origin.SKIPPED_REPEAT
                if frame is None:
                    continue
                actual=read_slots(frame.details,len(local))
                if not len(actual):
                    continue
                offsets=np.searchsorted(actual,local_idx)
                matches=(offsets<len(actual)) & (local_idx>=0)
                matches &= actual[offsets.clip(max=len(actual)-1)]==local_idx
                where,indices=where[matches],offsets[matches]
            elif frame is None:
                first=self._frame(name,code,0) if repeat==1 else None
                if first and first.details.get("reference_second")=="intentionally_skipped":
                    origin[where]=Origin.SKIPPED_REPEAT
                continue
            result[:,where]=frame.count[indices],frame.raw[indices]
            flags[where]=frame.flags[indices]
            valid=(frame.flags[indices]&VALID)!=0
            origin[where]=np.where(valid,np.where(frame.count[indices]==0,Origin.MEASURED_ZERO,
                                                 Origin.MEASURED),Origin.INVALID)
        inferred=int(np.count_nonzero(origin==Origin.INFERRED_ZERO))
        self.skipped_samples+=int(np.count_nonzero(origin==Origin.SKIPPED_REPEAT))
        self.outside_samples+=int(np.count_nonzero(origin==Origin.OUTSIDE_RANGE))
        self.invalid_samples+=int(np.count_nonzero(origin==Origin.INVALID))
        unavailable=int(np.count_nonzero(~np.isin(origin,(Origin.MEASURED,Origin.MEASURED_ZERO,Origin.INFERRED_ZERO))))
        self.unavailable_samples += unavailable
        self.requested_samples += len(pixels)
        self.inferred_samples += inferred
        return Frame(result[0],result[1],flags,{"counter":SPECS[mode[0]].inferred_counter_key,
                     "simulated_group_exposures":1,"historical_repeat":repeat,
                     "historical_unavailable_repeat":int(unavailable>0),
                     "historical_unavailable_samples":unavailable,"historical_inferred_samples":inferred,
                     "observation_origin":origin.tolist(),
                     "historical_observation_status":"available" if not unavailable else
                     "unavailable" if unavailable==len(pixels) else "partial"})



def transition_features(signal, background, center, nominal):
    """Bracket 10%, 50%, 90% levels of the observed signal plateau on either side."""
    sig, _, n = signal.aggregate()
    bg, _, m = background.aggregate()
    raw_repeats = sig.shape[1]
    fits = []
    for side in (-1, 1):
        for j in range(raw_repeats):
            use = (np.isfinite(sig[:, j]) & np.isfinite(bg[:, j]) & (bg[:, j] < .01*nominal)
                   & (n[:, j] == signal.counts.shape[1]) & (m[:, j] == background.counts.shape[1])
                   & ((signal.voltage - center[j])*side > 0))
            v = signal.voltage[use]
            y = np.maximum(0., sig[use, j] - bg[use, j])
            order = np.argsort(v*side)
            v, y = v[order], y[order]
            plateau = float(np.median(np.sort(y)[-min(3, len(y)):])) if len(y) else np.nan
            half = width = np.nan
            status = "insufficient_or_high_background"
            if len(y) >= 5 and plateau >= 25:
                levels = []
                for fraction in (.9, .5, .1):
                    level = plateau*fraction
                    pairs = np.flatnonzero((y[:-1] >= level) & (y[1:] < level))
                    if len(pairs) == 1:
                        a = pairs[0]
                        levels.append(float(v[a]+(v[a+1]-v[a])*(level-y[a])/(y[a+1]-y[a])))
                    else:
                        levels.append(np.nan)
                half = levels[1]
                width = abs(levels[2]-levels[0])
                status = "ok" if np.isfinite(width) and np.isfinite(half) else "unresolved_crossing"
            fits.append((j, side, half, width, plateau, plateau/nominal, int(use.sum()), status))
    return fits
