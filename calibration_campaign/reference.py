"""Reference grids, evidence for conditional exposure and anchor diagnostics."""

from dataclasses import dataclass, replace

import numpy as np

from .backend import INVALID_DECODE, READ_ERROR, SATURATED, VALID


REFERENCE_OPTIONS = (
    "reference_global_code_min", "reference_global_code_max", "reference_global_code_step",
    "reference_trim_code_min", "reference_trim_code_max", "reference_repeat_policy",
    "reference_empty_repeats", "reference_nonzero_repeats",
    "reference_anchor_num", "reference_anchor_expand", "reference_other_trims_expand",
)


def legacy_settings(settings):
    return replace(settings, measurement_profile="strict",noise_profile=None,scurve_profile=None,
                   count_repeat_policy=None,scurve_amplitudes_mv=(20,40,80),legacy_protocol=True,
                   reference_global_code_min=0,reference_global_code_max=1023,
                   reference_global_code_step=1,reference_trim_code_min=0,reference_trim_code_max=31,
                   reference_repeat_policy="fixed",reference_anchor_expand=False,
                   reference_other_trims_expand=False)


@dataclass(frozen=True)
class ReferencePlan:
    codes: tuple
    trims: tuple
    repeat_policy: str
    repeats: int
    anchor: int
    expand_anchor: bool

    @classmethod
    def from_settings(cls, settings, limits):
        strict = settings.noise_policy == "strict"
        codes = limits.globals if strict else tuple(g for g in limits.globals
                    if settings.reference_global_code_min <= g <= settings.reference_global_code_max)
        trims = limits.trims if strict else tuple(k for k in limits.trims
                    if settings.reference_trim_code_min <= k <= settings.reference_trim_code_max)
        adaptive = not strict and (settings.reference_repeat_policy == "adaptive_nonzero"
                                   or settings.noise_policy=="adaptive" and not settings.legacy_protocol)
        return cls(codes,trims,"adaptive_nonzero" if adaptive else "fixed",
                   settings.reference_nonzero_repeats if adaptive else settings.full_repeats,
                   settings.reference_anchor_num,adaptive and settings.reference_anchor_expand)

    @property
    def adaptive(self):
        return self.repeat_policy == "adaptive_nonzero"

    def signature(self):
        return dict(policy=self.repeat_policy,n_first=1,nonzero_repeats=self.repeats,
                    zero_repeats=1 if self.adaptive else self.repeats,
                    anchor_num=self.anchor,expand_anchor=self.expand_anchor,
                    expand_other_trims=False,step=1,revision="reference-v03")

    def historical_fixed(self, limits):
        return not self.adaptive and self.codes == limits.globals and self.trims == limits.trims


def assess_frame(frame):
    valid = ((frame.flags & VALID) != 0) & ((frame.flags & (READ_ERROR|INVALID_DECODE)) == 0)
    response = valid & ((frame.count != 0) | ((frame.flags & SATURATED) != 0))
    n_valid = int(valid.sum())
    full = n_valid == len(valid)
    return dict(reference_frame_status=("positive" if response.any() else "zero") if full else "incomplete",
                reference_valid_pixels=n_valid,reference_positive_pixels=int(response.sum()))


def required_repeat(first_status):
    return first_status != "zero"


def study_anchor(profile):
    from .scans import FIT_BROAD, FIT_OK, OUTSIDE, noise_features

    any_usable = np.isfinite(profile.counts).any(axis=(0,1))
    positive = (profile.counts > 0) | profile.saturated
    has_response = positive.any(axis=(0,1))
    edge = positive[np.isin(profile.codes,(profile.codes.min(),profile.codes.max()))].any(axis=(0,1))
    fit = noise_features(profile)
    status = fit["status"]
    summary = dict(active_pixels=int(len(any_usable)),with_valid_samples=int(any_usable.sum()),
                   with_observed_response=int(has_response.sum()),
                   with_effective_threshold=int(np.isfinite(fit["center"]).sum()),
                   with_strict_fit=int((status==FIT_OK).sum()),broad_only=int((status==FIT_BROAD).sum()),
                   saturated=int(profile.saturated.any(axis=(0,1)).sum()),
                   boundary_response=int(edge.sum()),clipped_or_unresolved=int((status==OUTSIDE).sum()),
                   valid_without_response=int((any_usable & ~has_response).sum()),
                   no_valid_data=int((~any_usable).sum()))
    return summary, dict(valid=any_usable,response=has_response,boundary=edge,status=status)
