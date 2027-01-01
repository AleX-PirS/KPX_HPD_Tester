"""Estimate one physically bracketed transition from detailed observations."""

import numpy as np

from .scurve_plan import mask_intervals, stable_windows


LEVELS=(.1,.5,.9)
SIDE_FIELDS=("v10_mv","v50_mv","v90_mv","width_mv","plateau","sample_count","g_zero","g_plateau","complete")
DETAIL_FIELDS=("lower_count","plateau_spread","lower_spread","g_transition_lo","g_transition_hi",
               "distance_to_noise_mv","raw_v50_mv","descriptive_v50_mv","isotonic_residual",
               "min_readings","levels_reliable","lut_reversals","g_zero_check","g_plateau_check")


def observations(counts, saturated):
    good=np.isfinite(counts)&~saturated
    n=good.sum(axis=1)
    a=np.sort(np.where(good,counts,np.inf),axis=1)
    grid=np.arange(a.shape[0])[:,None]
    pixels=np.arange(a.shape[2])[None,:]
    m=(a[grid,np.maximum(0,(n-1)//2),pixels]+a[grid,n//2,pixels])*.5
    m=np.where(n>0,m,np.nan)
    consensus=n<2
    for k in (2,3,4):
        if a.shape[1]<k:
            break
        size=k//2+1
        for i in range(k-size+1):
            lo=np.where(n==k,a[:,i],0.)
            hi=np.where(n==k,a[:,i+size-1],0.)
            distance=hi-lo
            tolerance=np.maximum(8.,3*np.sqrt(np.maximum(hi+lo,1.)))
            consensus|=(n==k)&(distance<=tolerance)
    if a.shape[1]>=4:
        ordered=np.where((n==4)[:,None,:],a[:,:4],0.)
        left,mid1,mid2,right=(ordered[:,j] for j in range(4))
        step=np.maximum(8.,3*np.sqrt(np.maximum(mid1+mid2,1.)))
        # A fourth reading can corroborate the median when the other
        # observations are far apart on opposite sides. Two competing
        # pairs still have no identifiable central consensus.
        dl,dr=mid1-left,right-mid2
        consensus|=(n==4)&(mid2-mid1<=step)&(dl>step)&(dr>step)&(
            np.maximum(dl,dr)<=2*np.minimum(dl,dr))
    return m,n,~consensus


def isotonic(y, w):
    """Weighted pool-adjacent-violators on a single exterior flank."""
    blocks=[]
    for i,(value,weight) in enumerate(zip(y,w)):
        blocks.append((i,i+1,value*weight,weight))
        while len(blocks)>1 and blocks[-2][2]*blocks[-1][3]>blocks[-1][2]*blocks[-2][3]:
            a,b=blocks[-2:]
            blocks[-2:]=[(a[0],b[1],a[2]+b[2],a[3]+b[3])]
    result=np.empty(len(y))
    for lo,hi,total,weight in blocks:
        result[lo:hi]=total/weight
    return result


def crossings(x, y, level):
    d0,d1=y[:-1]-level,y[1:]-level
    indices=np.flatnonzero(((d0<0)&(d1>=0))|((d0>=0)&(d1<0)))
    return x[indices]+(x[indices+1]-x[indices])*(level-y[indices])/(y[indices+1]-y[indices])


def raw_interval(codes, g, n, minimum):
    low,high=int(g.min()),int(g.max())
    mask=(codes>=low)&(codes<=high)
    return low,high,mask,bool(np.count_nonzero(mask)==high-low+1 and (n[mask]>=minimum).all())


def exterior(voltage, y, n, center, polarity, minimum):
    usable=(n>=minimum)&np.isfinite(voltage)&np.isfinite(y)&((voltage-center)*polarity>0)
    ix=np.flatnonzero(usable)
    order=ix[np.argsort(-polarity*voltage[ix],kind="stable")]
    if len(order)<3:
        return order,-1,np.nan
    val=y[order]
    low=float(np.median(val[:2]))
    close=max(1.,2*np.sqrt(low)) if low>0 else 0.
    spread=abs(val[0]-val[1])
    if spread>close or val.max()-low<max(5.,3*np.sqrt(low+1)):
        return order,-1,low
    # Include the last measured lower-level point, then the entire rise.
    first=np.flatnonzero(val>low+close)
    z=int(first[0])-1 if len(first) and first[0]>=2 else -1
    return order,z,low


def transition(code, voltage, y, n, unstable, center, noise_width, polarity, plateau_points=3, *, minimum=2, nominal_n=None):
    f=dict.fromkeys((*SIDE_FIELDS,*DETAIL_FIELDS),np.nan)
    f.update(complete=0.,levels_reliable=0.,status="UNAVAILABLE",method="none",reason="insufficient_support")
    order,z,low=exterior(voltage,y,n,center,polarity,minimum)
    f["sample_count"]=float(len(order))
    if z<0:
        f.update(status="INCOMPLETE_TRANSITION",reason="missing_outer_zero")
        return f
    g,v,yy=code[order],voltage[order],y[order]
    f.update(g_zero=float(g[z]),lower_count=low,lower_spread=float(np.ptp(yy[:z+1])),
             g_zero_check=float(g[max(0,z-1)]))
    cut=1.6*noise_width if np.isfinite(noise_width) and noise_width>0 else 0.
    if not cut and len(yy)>8:
        # Allow a local plateau in the exterior even when a noise prior
        # does not exist. Keep the inner samples out of plateau selection.
        cut=.15*abs(v[z]-center)
    outer=(abs(v-center)>=cut)
    ends=np.flatnonzero(~outer)
    stop=int(ends[0]) if len(ends) else len(g)
    strict_count=plateau_points
    choices,levels=stable_windows(yy[z+1:stop],strict_count,low)
    descriptive=False
    if not len(choices):
        choices,levels=stable_windows(yy[z+1:stop],2,low)
        strict_count=2
        descriptive=True
    if not len(choices):
        f.update(status="MISSING_PLATEAU",reason="no_stable_exterior_plateau")
        return f
    height=levels-low
    # Search from the exterior. Never select the highest stable window in
    # the whole flank: a shoulder of the central noise spike can win.
    # The nominal PWM count is a broad plausibility guard, not a measured
    # efficiency or a normalization; reject rather than force a crossing.
    usable=np.ones(len(height),bool)
    if nominal_n is not None and np.isfinite(nominal_n) and nominal_n>0:
        usable=(height>=.40*nominal_n)&(height<=1.80*nominal_n)
    if not usable.any():
        f.update(status="MISSING_PLATEAU",reason="no_plausible_exterior_plateau")
        return f
    # The first sustained plateau is the relevant level, not the inner peak.
    take=int(np.flatnonzero(usable)[0])
    p=z+1+int(choices[take])
    end=p+strict_count
    top=float(levels[take])
    lo,hi,span,complete=raw_interval(code,g[max(0,z-1):end],n,minimum)
    f.update(g_plateau=float(g[p]),g_plateau_check=float(g[end-1]),plateau=top,
             plateau_spread=float(np.ptp(yy[p:end])),g_transition_lo=lo,g_transition_hi=hi)
    if not complete:
        f.update(status="INCOMPLETE_TRANSITION",reason="missing_detailed_codes_or_repeats")
        return f
    f["complete"]=1.
    complete_span=top-low
    x=-polarity*v[z:end]
    counts=yy[z:end]
    unique,inverse=np.unique(x,return_inverse=True)
    weights=np.bincount(inverse,weights=n[order[z:end]])
    raw=np.bincount(inverse,weights=counts*n[order[z:end]])/weights
    if len(unique)<3 or not complete_span>0:
        f.update(status="COMPLETE_BUT_AMBIGUOUS",reason="unbracketed_calibrated_axis")
        return f
    raw_g=np.sort(g[z:end]); gx={int(k):float(t) for k,t in zip(g,v)}
    d=np.diff([gx[k] for k in raw_g]); sign=np.sign(np.median(d))
    f["lut_reversals"]=int((d*sign<0).sum())
    mono=isotonic(raw,weights)
    residual=np.sqrt(np.average((mono-raw)**2,weights=weights))/complete_span
    selected=[]
    raw_candidates=[]
    for q in LEVELS:
        level=low+q*complete_span
        fitted=crossings(unique,mono,level)
        selected.append(float(fitted[0]) if len(fitted)==1 else np.nan)
        raw_candidates.append(crossings(unique,raw,level))
    f.update(raw_v50_mv=(-polarity*raw_candidates[1][0] if len(raw_candidates[1])==1 else np.nan),
             descriptive_v50_mv=-polarity*selected[1],isotonic_residual=residual,min_readings=int(n[span].min()))
    unresolved_span=any(np.ptp(q)>max(1.,2*np.median(np.diff(unique))) for q in raw_candidates if len(q)>1)
    if unstable[span].any() or unresolved_span or residual>.10 or not np.isfinite(selected).all():
        f.update(status="COMPLETE_BUT_AMBIGUOUS",method="local_isotonic_description",
                 reason="repeat_disagreement" if unstable[span].any() else "unresolved_crossings")
        return f
    v10,v50,v90=-polarity*np.asarray(selected)
    if descriptive:
        f.update(status="COMPLETE_BUT_AMBIGUOUS",method="two_point_plateau_description",reason="narrow_plateau")
        return f
    f.update(v10_mv=v10,v50_mv=v50,v90_mv=v90,width_mv=abs(v90-v10),levels_reliable=1.,
             distance_to_noise_mv=abs(v50-center),status="COMPLETE_AND_VALID",
             method="local_weighted_isotonic",reason="measured_bracket")
    return f


def characterize_pixel(g, voltage, y, n, unstable, sat, plan, *, center, width, minimum=2, critical_minimum=2, nominal_n=None):
    reverse=np.isfinite(voltage)&np.isfinite(y)&(n>=minimum)
    band=mask_intervals(g,plan.intervals)
    measured=np.where(band&reverse,y,np.nan)
    n=np.where(band&reverse,n,0)
    pos=reverse&band&(y>0)
    lower,upper=plan.bounds
    overall=(g>=lower)&(g<=upper)
    # The noise prior can locate the central window. A prior outside the
    # observed support is reset to the center of the measured signal.
    if pos.any():
        visible=voltage[pos]
        if not np.isfinite(center) or not visible.min()<=center<=visible.max():
            center=.5*(visible.min()+visible.max())
    if not np.isfinite(center):
        vv=voltage[band&np.isfinite(voltage)]
        center=float(np.median(vv)) if len(vv) else np.nan
    sides=[transition(g,voltage,measured,n,unstable,center,width,p,minimum=critical_minimum,nominal_n=nominal_n) for p in (-1,1)]
    lower_count=[s["lower_count"] for s in sides]
    if np.isfinite(lower_count).all():
        delta=abs(lower_count[0]-lower_count[1])
        if delta>max(8.,3*np.sqrt(sum(lower_count)+1)) and min(lower_count)<=8:
            i=int(np.argmax(lower_count))
            sides[i].update(status="INCOMPLETE_TRANSITION",reason="exterior_baseline_unconfirmed",
                            complete=0.,levels_reliable=0.,g_zero=np.nan)
            for key in ("v10_mv","v50_mv","v90_mv","width_mv"):
                sides[i][key]=np.nan
    bounds=np.array([f["g_plateau"] for f in sides])
    central=bool(pos.any() and np.count_nonzero(band)==sum(hi-lo+1 for lo,hi in plan.intervals)
                 and (n[band]>=minimum).all() and all(np.isfinite(s["g_zero"]) for s in sides))
    if central and np.isfinite(bounds).all():
        if plan.kind=="SEPARATED":
            hlo,hhi=plan.intervals[1]
            ends=(np.flatnonzero((g>=hlo)&(g<=hlo+2)),np.flatnonzero((g<=hhi)&(g>=hhi-2)))
            for edge in ends:
                pol=int(np.median(voltage[edge])>center)
                level=sides[pol]["plateau"]
                tolerance=max(4.,.12*(level-sides[pol]["lower_count"]))
                central&=bool(len(edge)>=2 and np.all(abs(measured[edge]-level)<=tolerance))
        else:
            hlo,hhi=bounds.min(),bounds.max()
        interval=(g>=hlo)&(g<=hhi)
        central=bool(central and (n[interval]>=minimum).all() and np.count_nonzero(interval)==hhi-hlo+1
                     and np.min(voltage[interval])<=center<=np.max(voltage[interval]))
    elif central:
        interval=overall
        central=bool((n[overall]>=minimum).all() and np.count_nonzero(overall)==upper-lower+1)
    else:
        interval=band
    physical=bool(central and pos.any() and not sat[band].any())
    if sat[band].any():
        status="SATURATION"
    elif not (n[band]>=minimum).all():
        status="INVALID_DATA"
    elif not pos.any():
        status="NO_RESPONSE"
    elif not physical:
        status="INCOMPLETE_TRANSITION"
    elif all(s["levels_reliable"] for s in sides):
        status="COMPLETE_AND_VALID"
    elif any(s["status"]=="MISSING_PLATEAU" for s in sides):
        status="COMPLETE_WITH_OVERLAP" if np.isfinite(width) else "COMPLETE_BUT_AMBIGUOUS"
    else:
        status="COMPLETE_BUT_AMBIGUOUS"
    if physical:
        for s in sides:
            if s["status"]=="MISSING_PLATEAU" and status=="COMPLETE_WITH_OVERLAP":
                s.update(status=status,reason="plateau_overlaps_noise_or_is_unresolved")
    distances=[s["distance_to_noise_mv"] for s in sides]
    d=sum(distances)
    asym=(distances[1]-distances[0])/d if np.isfinite(d) and d>0 else np.nan
    return sides,dict(central_complete=central,physical_complete=physical,profile_status=status,
        asymmetry=asym, noise_center=center,central_signal_max=float(np.nanmax(measured[interval]))
        if np.isfinite(measured[interval]).any() else np.nan)


def edge_background(voltage, background, side):
    """Validate a measured exterior edge using local direct no-injection data.

    Never require a background point at the central noise peak to qualify a
    distant edge, nor use a missing value as zero. The closest recorded point
    must lie within the 10--90% transition (or <= one local DAC step from V50).
    Return a reason, or None for a valid control. Background is not subtracted.
    """
    voltage=np.asarray(voltage,float);background=np.asarray(background,float)
    if not side["levels_reliable"]:
        return "unavailable"
    lo,hi=sorted((side["v10_mv"],side["v90_mv"]))
    finite=np.isfinite(voltage)&np.isfinite(background)
    step=np.median(np.abs(np.diff(voltage[np.isfinite(voltage)])))
    tol=max(0.0,float(step)*1.5)
    inside=finite&(voltage>=lo)&(voltage<=hi)
    near=finite&(abs(voltage-side["v50_mv"])<=tol)
    # At least one recorded control in the actual transition or the nearest
    # DAC codes; all recorded controls there must be compatible with the step.
    use=inside|near
    if not use.any():
        return "background_incomplete"
    opening=max(5.,.05*(side["plateau"]-side["lower_count"]))
    if np.any(background[use]>opening):
        return "background_at_transition"
    return None

def invalidate_edge(side,reason):
    side.update(levels_reliable=0.,status="COMPLETE_BUT_AMBIGUOUS",reason=reason)
    for k in ("v10_mv","v50_mv","v90_mv","width_mv"):
        side[k]=np.nan

def secondary_plateau(volts,y,n,center,noise_width,polarity,side,nominal_n):
    """Diagnostic only: sustained higher count level toward center, outside noise guard.
    Does not identify overshoot or a number of physical extra pulses."""
    from .scurve_plan import stable_windows
    if not np.isfinite(side.get("plateau",np.nan)):return np.nan,np.nan,np.nan
    plateau=side["plateau"]
    guard=max(4.,4*noise_width) if np.isfinite(noise_width) and noise_width>0 else 4.
    ix=np.flatnonzero((polarity*(volts-center)>guard)&(n>=2)&np.isfinite(y))
    order=ix[np.argsort(-polarity*volts[ix],kind="stable")]
    if len(order)<5:return np.nan,np.nan,np.nan
    starts,levels=stable_windows(y[order],5,0.)
    for j,h in zip(starts,levels):
        group=order[j:j+5]
        if (h>1.45*plateau and h>=1.40*nominal_n and np.ptp(group)==4
                and np.isfinite(side.get("v50_mv",np.nan)) and
                np.all(abs(volts[group]-center)<abs(side["v50_mv"]-center))):
            return float(h),float(h/plateau),float(np.mean(volts[group]))
    return np.nan,np.nan,np.nan

