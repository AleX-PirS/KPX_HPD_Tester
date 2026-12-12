"""Finite scan plans and extraction of noise and signal observables."""

from collections import deque
from dataclasses import dataclass, field
import time
from functools import lru_cache

import numpy as np

from .backend import SATURATED, Frame
from .settings import SPECS
from .reference import assess_frame, required_repeat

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

    def combine(self, other):
        return Profile(np.r_[self.codes, other.codes], np.r_[self.voltage, other.voltage],
                       np.concatenate([self.counts, other.counts]),
                       np.concatenate([self.saturated, other.saturated]))


class Scanner:
    def __init__(self, backend, store, prepared, settings, limits, progress=None):
        self.backend, self.store, self.prepared = backend, store, prepared
        self.settings, self.limits, self.progress = settings, limits, progress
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
                    return self.backend.acquire(mode,upper,trim,code,pixels)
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
    return Profile(codes, np.asarray(voltage)[codes], np.full(shape, np.nan), np.zeros(shape, bool))


def set_sample(profile, index, repeat, frame):
    profile.counts[index, repeat] = frame.mean_input(allow_saturation=True)
    profile.saturated[index, repeat] = (frame.flags & SATURATED) != 0


def load_profile(store, name, doc, voltage):
    profile = profile_buffer(doc, voltage)
    index = {k: j for j, k in enumerate(profile.codes)}
    for code, repeat, frame in store.frames(name):
        set_sample(profile, index[code], repeat, frame)
    return profile


def _collapse_voltage(volts, count):
    """Treat identical calibrated voltages as repeats of the same abscissa in a fit."""
    x, inverse = np.unique(volts, return_inverse=True)
    y = np.bincount(inverse, count) / np.bincount(inverse)
    return x, y


def noise_features(profile):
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
        baseline = float(np.quantile(y, .10))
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
        p, _, rank, _ = np.linalg.lstsq(X, yy, rcond=None)
        a, b, d = p
        if rank < 3 or a >= 0:
            continue
        center = -b/(2*a)
        sigma = np.sqrt(-1/(2*a))
        if not (xx[0] <= center <= xx[-1]) or sigma > x[right] - x[left-1]:
            continue
        # Reject gaps near the fitted peak wider than the resolved lobe.
        local_step = float(np.max(np.diff(x[left-1:right+1])))
        residual = yy-X@p
        r2 = 1 - (residual**2).sum()/max(1e-10, ((yy-yy.mean())**2).sum())
        if r2 < .65 or local_step > 4*sigma:
            continue
        grad = np.array([b/(2*a*a), -1/(2*a), 0.])
        cov = np.linalg.pinv(X.T@X)*float((residual**2).sum())/max(1, len(yy)-3)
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

    def __init__(self, reference, prepared, settings, limits, *, retrospective=None):
        self.reference, self.prepared, self.settings, self.limits = reference, prepared, settings, limits
        self.index = {p: j for j, p in enumerate(p for p in limits.pixels if p not in prepared["masked"])}
        self._frame = lru_cache(maxsize=256)(reference.frame)
        self.scans = dict(reference.scan_docs())
        self.retrospective = retrospective
        self.unavailable_samples = self.requested_samples = 0

    def acquire(self, mode, upper, trim, code, pixels, *, amplitude=None, signal=False,
                tile=(), settle=None, repeat=0):
        if amplitude is not None or signal or tile or upper != self.prepared["upper"][mode[0]]:
            raise ValueError("В полном шумовом эталоне нет этого режима измерения")
        result = np.zeros((2, len(pixels)), "<u2")
        flags = np.zeros(len(pixels), "u1")
        selection = np.asarray([self.index[p] for p in pixels], dtype=np.intp)
        requested = np.asarray(trim)[selection]
        # Only paid NUM values and the requested global code reach the oracle.
        unavailable = 0
        for k in np.unique(requested):
            name = f"full/{k:02d}"
            if f"anchor/{k:02d}" in self.scans and code in self.scans[f"anchor/{k:02d}"]["grid"]:
                name = f"anchor/{k:02d}"
            frame = None
            if self.retrospective is not None and not self.retrospective.exposed(name,int(k),code,repeat):
                pass
            else:
                frame = self._frame(name, code, repeat)
            positions = np.flatnonzero(requested == k)
            if frame is None:
                unavailable += len(positions)
            else:
                indices = selection[positions]
                result[:, positions] = frame.count[indices], frame.raw[indices]
                flags[positions] = frame.flags[indices]
        self.unavailable_samples += unavailable
        self.requested_samples += len(pixels)
        return Frame(result[0], result[1], flags, {"counter": SPECS[mode[0]].inferred_counter_key,
                     "simulated_group_exposures": 1, "historical_repeat": repeat,
                     "historical_unavailable_repeat": int(unavailable > 0),
                     "historical_unavailable_samples": unavailable,
                     "historical_observation_status": "available" if not unavailable else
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
