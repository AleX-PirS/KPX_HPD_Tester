"""Local effective voltage scale, not a reconstruction of DAC DNL."""
import numpy as np


def local_linear(raw):
    raw=np.asarray(raw,dtype=float)
    codes=np.flatnonzero(np.isfinite(raw))
    out=np.full_like(raw,np.nan); rms=out.copy()
    if len(codes)<21:
        raise ValueError("Insufficient calibrated codes for local voltage model")
    for i in codes:
        # Full 21-code window at the ends too; no extrapolation outside LUT.
        pos=int(np.searchsorted(codes,i)); start=min(max(0,pos-10),len(codes)-21)
        idx=codes[start:start+21]; x=idx-i
        slope,intercept=np.polyfit(x,raw[idx],1)
        if slope<=0:
            raise ValueError(f"Nonpositive local calibration slope at code {i}")
        out[i]=intercept; rms[i]=np.sqrt(np.mean((raw[idx]-intercept-slope*x)**2))
    # Genuine large nonmonotone excursions cannot be safely represented by this model.
    if np.any(np.diff(out[codes])<=0):
        raise ValueError("Local voltage model not monotonic; inspect calibration")
    return out,rms
