"""Count-only policies from v09 and its supplement.

Arrays are (pixel, local code, global code). Only paid counts are inputs.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Counts:
    mean: np.ndarray
    sat: np.ndarray
    sem: np.ndarray


def normalized_mass(count):
    return np.where(np.isfinite(count.mean),np.maximum(count.mean,0),0)


def rank(count,voltage,target,scorer,minimum):
    a=normalized_mass(count)
    PIX = np.arange(len(a))
    mass=a.sum(2)
    raw_ok=np.isfinite(count.mean)
    use=(mass>0)&raw_ok.all(2)
    acceptable=raw_ok&(count.sat==0)
    x=np.asarray(voltage)-target
    estimate=np.full(mass.shape,np.nan)
    criterion=mass
    if scorer=="peak":
        criterion=a.max(2)
    elif scorer=="center":
        w=a if a.shape[2]==2 else a-a.min(2,keepdims=True)
        dw=w.sum(2)
        estimate=np.divide(w@x,dw,out=np.full_like(dw,np.nan),where=dw>0)
        estimate=np.where(acceptable.all(2)&((w>0).sum(2)>=2),estimate,np.nan)
    elif scorer=="balance":
        l,r=a[:,:,0],a[:,:,-1]
        contrast=(r-l)/np.maximum(l+r,1.)
        estimate=np.where((l>0)&(r>0)&acceptable[:,:,0]&acceptable[:,:,-1]&(x[0]<0<x[-1]),
                          contrast*(x[-1]-x[0])/2,np.nan)
    elif scorer=="local_peak":
        D=np.column_stack((x*x,x,np.ones(len(x))))
        z=np.log(np.maximum(a,1))@np.linalg.pinv(D).T
        curve,line=z[:,:,0],z[:,:,1]
        u=np.divide(-line,2*curve,out=np.full_like(line,np.nan),where=curve<-.00001)
        estimate=np.where(acceptable.all(2)&(a>1).all(2)&(u>=x[0])&(u<=x[-1]),u,np.nan)
    elif scorer!="sum":
        raise ValueError(scorer)
    dependable=use&np.isfinite(estimate)&(mass>=minimum*mass.max(1,keepdims=True))
    # Unsupported codes are ordered by mass behind supported codes.
    fallback=np.divide(criterion,np.maximum(criterion.max(1,keepdims=True),1))
    score=np.where(dependable,2.+1/(1+abs(estimate)),fallback)
    ordered=np.argsort(-np.where(use,score,-np.inf),axis=1,kind="stable")
    valid=use[PIX[:,None],ordered]
    ordered=np.where(valid,ordered,-1)
    first,second=np.maximum(ordered[:,:2],0).T
    first_supported=dependable[PIX,first]&(ordered[:,0]>=0)
    second_supported=dependable[PIX,second]&(ordered[:,1]>=0)
    d=np.abs(estimate[PIX,second])-np.abs(estimate[PIX,first])
    q=a.max(2)
    spread=np.sqrt(np.nansum(count.sem**2,axis=2))
    margin=mass[PIX,first]-mass[PIX,second]
    rough=(abs(margin)<2*np.maximum(np.hypot(spread[PIX,first],spread[PIX,second]),1))&(q[PIX,second]>0)
    ambiguous=(ordered[:,1]>=0)&np.where(first_supported&second_supported,d<=.25,rough)
    # A full set of acceptable positive repeats is needed to label geometric support.
    rescue_support=first_supported if scorer not in ("sum","peak") else (
        (a[PIX,first]>0).all(1)&acceptable[PIX,first].all(1)&(ordered[:,0]>=0))
    return ordered,rescue_support,ambiguous


def maj_table(counts, g_codes, volts, nominal):
    """Fixed-target Maj is one row. The automatic selector only sees these rows."""
    mass = normalized_mass(counts)
    valid = np.isfinite(counts.mean)
    order = np.argsort(-np.where(valid, mass, -np.inf), axis=1, kind="stable")
    votes = order[:, 0]
    pixel = np.arange(len(votes))[:, None]
    slot = np.arange(len(g_codes))[None, :]
    maximum = mass[pixel, votes, slot]
    sat = counts.sat[pixel, votes, slot] > 0
    positive = maximum > 0
    known = valid.any(1)
    ambiguous = (valid & (mass == maximum[:, None, :])).sum(1) > 1
    reserve = np.minimum(votes, 31-votes)
    ranking = []
    for j, g in enumerate(g_codes):
        ranking.append(dict(global_code=int(g), voltage_mv=float(volts[j]),
                            offset_mv=float(volts[j] - nominal), positive=int(positive[:, j].sum()),
                            selected_saturated=int((positive[:, j] & sat[:, j]).sum()),
                            positive_interior=int((positive[:, j] & (reserve[:, j] >= 1)).sum()),
                            ambiguous=int((positive[:, j] & ambiguous[:, j]).sum()),
                            valid=int(known[:, j].sum())))
    return ranking, np.where(known, votes, -1), positive, ambiguous, order, sat


def pick_target(ranking, limit=None):
    rows = [r for r in ranking if r["valid"] and
            (limit is None or abs(r["offset_mv"]) <= limit + 1e-10)]
    if not rows:
        return None
    return min(rows, key=lambda r: (-r["positive"], r["selected_saturated"],
               -r["positive_interior"], abs(r["offset_mv"]), r["global_code"]))["global_code"]


def nearest_candidates(voltage, globals_, target, limit):
    global_codes = [k for k in globals_ if np.isfinite(voltage[k])]
    if not global_codes:
        raise ValueError("Нет кодов с калиброванным напряжением")
    near = sorted(global_codes, key=lambda k: (abs(voltage[k]-target), k))[:limit]
    return tuple(sorted(near, key=lambda k: (voltage[k], k)))


def point_grid(voltage, grid, target, n):
    """Fixed rule for transporting count families to a different physical LUT."""
    left = [j for j, g in enumerate(grid) if voltage[g] < target-1e-8]
    right = [j for j, g in enumerate(grid) if voltage[g] > target+1e-8]
    center = min(range(len(grid)), key=lambda j: abs(voltage[grid[j]] - target))
    if not left or not right:
        return None
    if n == 2:
        # Keep nominal and a point on each side on the general candidate grid.
        # The two measurements use only the opposite flanks.
        lo = left[-min(2, len(left))]
        hi = right[min(1, len(right)-1)]
        return lo, hi
    if n == 3:
        if len({left[-1],center,right[0]}) == 3:
            return left[-1],center,right[0]
        if len(left) > 1:
            return left[-2],left[-1],right[0]
        if len(right) > 1:
            return left[-1],right[0],right[1]
    if n == 5 and len(left) >= 2 and len(right) >= 2:
        middle = {left[-2],left[-1],center,right[0],right[1]}
        if len(middle) == 5:
            return tuple(sorted(middle))
        by_distance = sorted(set(range(len(grid))) - middle,
                             key=lambda j: abs(voltage[grid[j]] - target))
        if by_distance:
            return tuple(sorted(middle | {by_distance[0]}))
    return None
