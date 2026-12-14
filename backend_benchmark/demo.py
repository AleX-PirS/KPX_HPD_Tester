"""Labeled synthetic counts for the demonstration and software checks."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from calibration_campaign.backend import Frame, VALID


@dataclass(frozen=True)
class Synthetic:
    seed: int = 42
    shift_codes: float = 0.
    width_factor: float = 1.
    permute: bool = False
    fault: str = ""

    @contextmanager
    def open(self, prep, settings, limits, **_):
        rng=np.random.default_rng(self.seed)
        i=0

        class Stand:
            def acquire(_,mode,upper,trim,code,pixels,*,amplitude=None,signal=False,tile=()):
                nonlocal i
                i+=1
                local={(c,r):num for (c,r),num in zip(limits.pixels,trim)}
                bias=mode[1]
                width=4.2*self.width_factor
                g=np.array([565+((3*c+7*r)%11-5)*.8+(local[(c,r)]-16)*(.50+(c%5)*.04)
                            +(bias-300)/100+self.shift_codes for c,r in pixels])
                lam=180*np.exp(-.5*((code-g)/width)**2)
                if signal:
                    left=1/(1+np.exp(np.clip(-(code-g+24)/1.8,-60,60)))
                    right=1/(1+np.exp(np.clip((code-g-25)/1.8,-60,60)))
                    lam+=850*left*right
                values=rng.poisson(lam).astype("<u2")
                if self.permute:
                    values=values[::-1]
                flags=np.full(len(values),VALID,dtype="u1")
                if self.fault=="missing" and i==1:
                    flags[0]=4
                if self.fault=="lfsr" and i==1:
                    flags[0]=8
                if self.fault=="fifo" and i==2:
                    raise EOFError("SYNTHETIC partial FIFO")
                raw=np.zeros(len(values),dtype="<u2")
                details=dict(exposure_s=.012 if self.fault=="exposure" and i==1 else settings.exposure_s,
                    nominal_injections=prep["nominal_n"] if signal else None,
                    actual_injections=None,counter="high",uptime_claim=None,
                    config_mismatch=self.fault=="configuration" and i==1,synthetic=True)
                return Frame(values,raw,flags,details)

        yield Stand()
