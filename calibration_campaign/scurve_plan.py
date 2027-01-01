"""Plan an S scan using committed coarse observations and the physical LUT."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class Point(IntEnum):
    NOT_MEASURED = 0
    ZERO = 1
    PLATEAU = 2
    TRANSITION = 3
    NOISE_REGION = 4
    SATURATION = 5
    AMBIGUOUS = 6
    INVALID = 7


@dataclass(frozen=True)
class Plan:
    kind: str
    reason: str
    intervals: tuple
    bounds: tuple
    anchors: tuple
    center_code: int
    probe: tuple | None
    classes: np.ndarray


def interval(a, b):
    return min(a, b), max(a, b)


def union(intervals):
    merged=[]
    for lo,hi in sorted(intervals):
        if merged and lo<=merged[-1][1]+1:
            merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:
            merged.append((lo,hi))
    return tuple(merged)


def mask_intervals(codes, intervals):
    mask=np.zeros(len(codes),bool)
    for lo,hi in intervals:
        mask|=(codes>=lo)&(codes<=hi)
    return mask


def lut_bracket(bounds, axis, lut):
    support=lut[axis[mask_intervals(axis,(bounds,))]]
    support=support[np.isfinite(support)]
    if not len(support):
        return bounds
    aliases=axis[(lut[axis]>=support.min())&(lut[axis]<=support.max())]
    return min(bounds[0],int(aliases.min())),max(bounds[1],int(aliases.max()))


def stable_windows(y, n, baseline):
    if len(y)<n:
        return np.empty(0,int),np.empty(0)
    view=np.lib.stride_tricks.sliding_window_view(y,n)
    good=np.isfinite(view).all(1)
    mid=np.median(view[good],axis=1)
    span=mid-baseline
    stable=(span>=max(5.,3*np.sqrt(baseline+1))) & (np.ptp(view[good],axis=1)<=np.maximum(3.,.07*span))
    return np.flatnonzero(good)[stable],mid[stable]


def side_anchors(g, y, zero, stop_at, n, margin, step, nominal_n=None):
    """The input is ordered from an exterior edge towards the center."""
    significant=np.flatnonzero(np.isfinite(y)&~zero)
    if not len(significant):
        return None
    p=int(significant[0])
    zero_start=p
    while zero_start and zero[zero_start-1]:
        zero_start-=1
    z=p-1 if p-zero_start>=2 else -1
    extend_z=max(z-margin,zero_start) if z>=0 else 0
    if z>=0 and z-extend_z<margin:
        extend_z=0
    outer=int(g[extend_z])
    take=np.flatnonzero(stop_at)
    last=int(take[0]) if len(take) else len(g)
    baseline=float(np.median(y[zero_start:p])) if z>=0 else 0.
    candidates,levels=stable_windows(y[p:last],n,baseline)
    if not len(candidates):
        return outer,z,None
    rel_span=levels-baseline
    # First plausible sustained exterior plateau, not the largest level
    # near the peak. With no pulse-count prior retain legacy coarse behavior.
    if nominal_n is not None and nominal_n>0:
        valid=np.flatnonzero((rel_span>=.40*nominal_n)&(rel_span<=1.80*nominal_n))
        if not len(valid):return outer,z,None
        i=int(valid[0])
    else:i=int(np.flatnonzero(rel_span>=.88*rel_span.max())[0])
    start=int(candidates[i])+p
    end=start+n-1
    value=float(levels[i])
    while end+1<last and np.isfinite(y[end+1]) and abs(y[end+1]-value)<=max(3.,.07*(value-baseline)):
        end+=1
    if abs(int(g[start])-int(g[end]))<step*(n-1):
        return outer,z,None
    return outer,z,(start,end)


def plan_pixel(g, voltage, y, origin, saturated, axis, lut, *, center, noise_bounds=None,
               plateau_points=2, margin=1, search_step=8, strategy="auto", fallback=True,
               probe_seen=False, prior_supplied=None, nominal_n=None):
    """Select physical brackets before any estimation of crossing levels."""
    g=np.asarray(g,int)
    y=np.asarray(y,float)
    axis=np.asarray(axis,int)
    if not len(g) or not len(axis):
        raise ValueError("Пустая сетка S-кривой")
    full=(int(axis.min()),int(axis.max()))
    cls=np.full(len(g),Point.NOT_MEASURED,dtype=np.uint8)
    valid=np.isfinite(y)&np.isfinite(voltage)&~saturated
    cls[(origin==6)|(~np.isfinite(voltage)&np.isfinite(y))]=Point.INVALID
    cls[saturated]=Point.SATURATION
    cls[valid]=Point.AMBIGUOUS
    values=np.where(valid,y,np.nan)
    # Exact zero is direct evidence. A background above zero is accepted
    # only when both exterior sections are stable, consistent and much
    # smaller than a detected positive response.
    outside=np.r_[values[:2],values[-2:]]
    baseline=0.
    if len(outside)==4 and np.isfinite(outside).all():
        low=float(np.median(outside))
        if low>0 and np.ptp(outside)<=max(2.,2*np.sqrt(low)) and np.nanmax(values)>low+8*np.sqrt(low+1):
            baseline=low
    ceiling=0. if baseline==0 else baseline+max(2.,2*np.sqrt(baseline))
    zero=valid&(y<=ceiling)
    cls[zero]=Point.ZERO
    positive=valid&~zero
    pos=np.flatnonzero(positive|saturated)
    finite=np.isfinite(lut[axis])
    if np.isfinite(center) and finite.any():
        candidate=axis[finite]
        anchor=int(candidate[np.argmin(abs(lut[candidate]-center))])
    elif len(pos):
        anchor=int((g[pos[0]]+g[pos[-1]])//2)
    else:
        anchor=sum(full)//2
    if noise_bounds is not None and np.isfinite(noise_bounds).all():
        lo,hi=interval(*(int(t) for t in noise_bounds))
        # Allow a modest displacement under injection.
        noise=(lo-1,hi+1)
    else:
        noise=(anchor-2,anchor+2)
    have_prior=(noise_bounds is not None and np.isfinite(noise_bounds).all()) if prior_supplied is None else prior_supplied
    if not len(pos):
        reason="no_coarse_response" if valid.any() else "unavailable_coarse"
        return Plan("CONTINUOUS",reason,(full,),full,(-1,)*8,anchor,None,cls)
    # The midpoint of the detected support is a fallback when a pilot
    # center is incompatible with the response in this injection phase.
    if anchor<g[pos[-1]] or anchor>g[pos[0]]:
        anchor=int((g[pos[0]]+g[pos[-1]])//2)
        noise=(anchor-2,anchor+2)
        have_prior=False
    first=np.flatnonzero(g>=anchor)
    second=np.flatnonzero(g<=anchor)[::-1]
    if not len(first) or not len(second):
        return Plan("CONTINUOUS","clipped_edge",(full,),full,(-1,)*8,anchor,None,cls)
    results=[]
    bounds=[]
    anchors=[]
    for j,part in enumerate((first,second)):
        marker=g[part]<=noise[1] if j==0 else g[part]>=noise[0]
        result=side_anchors(g[part],values[part],zero[part],marker,plateau_points,margin,search_step,nominal_n)
        if result is None:
            bounds.append(full[1-j])
            results.append(None)
            anchors.extend((-1,)*4)
            continue
        outer,z,p=result
        bounds.append(outer)
        if p is None:
            results.append(None)
            anchors.extend((int(g[part[z]]) if z>=0 else -1,-1,-1,outer))
            continue
        a,b=p
        cls[part[a:b+1]]=Point.PLATEAU
        if z>=0:
            crossing=part[z+1:a]
            cls[crossing[positive[crossing]]]=Point.TRANSITION
        anchors.extend((int(g[part[z]]) if z>=0 else -1,int(g[part[a]]),int(g[part[b]]),outer))
        results.append((int(g[part[min(b,a+margin)]]),int(g[part[max(a,b-margin)]])))
    limits=interval(*bounds)
    limits=(min(limits[0],int(g[pos[-1]])),max(limits[1],int(g[pos[0]])))
    # Include physical LUT re-entry even beyond the candidate raw bracket.
    # This uses only calibrated voltages and coarse measured support.
    vv=voltage[pos][np.isfinite(voltage[pos])]
    if len(vv):
        aliases=axis[(lut[axis]>=vv.min())&(lut[axis]<=vv.max())]
        if len(aliases):
            limits=(min(limits[0],int(aliases.min())),max(limits[1],int(aliases.max())))
    cls[(g>=noise[0])&(g<=noise[1])&positive]=Point.NOISE_REGION
    if all(r is not None for r in results):
        left,right=results
        middle=interval(left[1],right[1])
        seg=tuple(lut_bracket(p,axis,lut) for p in (interval(limits[1],left[0]),middle,interval(right[0],limits[0])))
        limits=(min(s[0] for s in seg),max(s[1] for s in seg))
        core=(g>=middle[0])&(g<=middle[1])&positive&(cls!=Point.PLATEAU)
        exterior=(cls==Point.PLATEAU)&positive
        detected=bool(core.any() and exterior.any() and np.nanmax(y[core])>np.nanmedian(y[exterior])*1.10)
        probe=middle if not have_prior and not detected and not probe_seen and strategy!="continuous" else None
        merged=union(seg)
        if len(merged)==3 and all(a>=0 for a in (anchors[0],anchors[4])) and strategy!="continuous":
            return Plan("SEPARATED","confirmed_anchors",merged,limits,tuple(anchors),anchor,probe,cls)
        reason="forced_continuous" if strategy=="continuous" else "overlapping_intervals"
        chosen=merged if strategy=="separated" and not fallback else (limits,)
        return Plan("CONTINUOUS",reason,chosen,limits,tuple(anchors),anchor,probe,cls)
    reason="forced_continuous" if strategy=="continuous" else "plateau_unresolved"
    probe=limits if not have_prior and not probe_seen and limits!=full and strategy!="continuous" else None
    return Plan("CONTINUOUS",reason,(limits,),limits,tuple(anchors),anchor,probe,cls)
