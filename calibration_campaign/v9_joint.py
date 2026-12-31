"""Common-matrix baseline selection and whole-channel suitability.

Only independently observable comparator paths are considered. A common
baseline is not an operating window setting. No automatic masking.
"""
import numpy as np
from collections import defaultdict
from .scans import FIT_OK
from .storage import digest


def strict_centers(features):
    return np.where(np.asarray(features["status"])==FIT_OK,features["center"],np.nan)


def _union(intervals):
    out=[]
    for lo,hi in sorted(intervals):
        if out and lo<=out[-1][1]:
            out[-1]=(out[-1][0],max(out[-1][1],hi))
        else:
            out.append((lo,hi))
    return out


def _intersection(a,b):
    out=[]; i=j=0
    while i<len(a) and j<len(b):
        lo=max(a[i][0],b[j][0]); hi=min(a[i][1],b[j][1])
        if lo<=hi: out.append((lo,hi))
        if a[i][1]<b[j][1]: i+=1
        else: j+=1
    return _union(out)


def optimize_target(centers,tol=2.,manual=None):
    """Exact interval sweep: maximize full-channel hits, then comparator hits.
    Input axes = comparator, physical channel, tested NUM. Missing is not a hit.
    """
    a=np.asarray(centers,float)
    if a.ndim!=3 or not np.isfinite(tol) or tol<=0:
        raise ValueError("Invalid common baseline inputs")
    values=a[np.isfinite(a)]
    if not values.size:
        return None
    if manual is not None:
        return float(manual)
    initial=a[:,:,16] if a.shape[2]>16 else np.array([])
    preferred=float(np.median(initial[np.isfinite(initial)])) if np.isfinite(initial).any() else float(np.median(values))
    events=defaultdict(lambda:np.zeros((2,2),dtype=int))
    def add(intervals,dim):
        for lo,hi in intervals:
            events[lo][0,dim]+=1
            events[hi][1,dim]+=1
    for p in range(a.shape[1]):
        common=None
        for c in range(a.shape[0]):
            v=a[c,p]
            iv=_union([(float(x-tol),float(x+tol)) for x in v[np.isfinite(v)]])
            add(iv,1)
            common=iv if common is None else _intersection(common,iv)
        add(common,0)
    active=np.zeros(2,dtype=int); best=None; bestx=preferred
    points=sorted(events)
    def consider(x,counts):
        nonlocal best,bestx
        score=(int(counts[0]),int(counts[1]),-abs(x-preferred),-x)
        if best is None or score>best:
            best=score; bestx=float(x)
    for i,x in enumerate(points):
        start,end=events[x]
        active+=start
        consider(x,active)
        active-=end
        if i+1<len(points):
            y=points[i+1]
            # Prefer a point strictly within each open interval.
            mid=(x+y)/2
            q=preferred if x<preferred<y else mid
            consider(q,active)
    return bestx


def choose_codes(centers,target):
    a=np.asarray(centers,float)
    delta=np.where(np.isfinite(a),abs(a-target),np.inf)
    q=np.argmin(delta,axis=2)
    valid=np.isfinite(a).any(axis=2)
    predicted=np.take_along_axis(a,q[...,None],axis=2)[...,0]
    return np.where(valid,q,-1),np.where(valid,predicted,np.nan)


def suitability(centers,target,tol):
    a=np.asarray(centers,float)
    valid=np.isfinite(a)
    hit=valid&(abs(a-target)<=tol+1e-10)
    complete=valid.all(0); full_hit=hit.all(0)
    return dict(valid=valid,hit=hit,complete=complete,all_hit=full_hit)


def candidate_cube(campaign,current,comps,reference):
    from .analysis import key
    cube=np.full((len(comps),len(campaign.pixels),32),np.nan)
    for j,c in enumerate(comps):
        m=(c,current)
        if m in reference:
            cube[j]=strict_centers(reference[m])
            continue
        # FAST: only results actually measured during normal verification.
        for meta,arr in campaign.maps(m):
            alias=campaign.store.get(f"verify_map/{key(m)}/{meta['method']}")
            if not alias: continue
            result=campaign.store.get(alias[0]["ref"])
            if not result: continue
            center=strict_centers(result[1]); codes=arr["codes"]
            for i in np.flatnonzero((codes>=0)&np.isfinite(center)):
                cube[j,i,int(codes[i])]=center[i]
    return cube


def calibrate(campaign,current,comps,reference):
    from .analysis import key
    store=campaign.store
    plan=f"joint_plan/{current}"
    opts=campaign.settings
    saved=store.get(plan)
    if saved is None:
        cube=candidate_cube(campaign,current,comps,reference)
        target=optimize_target(cube,opts.joint_tolerance_mv,opts.joint_target_mv)
        if target is None:
            store.put(plan,dict(current=current,comparators=comps,status="no_strict_data"))
            return
        codes,predicted=choose_codes(cube,target)
        installed=np.where(codes<0,16,codes)
        checksum=digest(dict(comps=comps,installed=installed.tolist(),target=target))[:20]
        md=dict(current=current,comparators=comps,target_mv=target,tolerance_mv=opts.joint_tolerance_mv,
                checksum=checksum,status="planned",reference_comparators=[c for c in comps if (c,current) in reference],
                selected_scope=list(comps),unobserved_comparators=[c for c in ("CMP_A","CMP_B","CMP_C","CMP_D") if c not in comps],
                baseline_not_operating_threshold=True,auto_mask=False)
        store.put(plan,md,codes=codes,installed=installed,predicted_mv=predicted)
    md,arr=store.get(plan)
    if md["status"]=="no_strict_data": return
    trims={c:tuple(map(int,arr["installed"][j])) for j,c in enumerate(comps)}
    from .scans import noise_features
    for j,c in enumerate(comps):
        mode=(c,current)
        path=f"joint_verification/{key(mode)}/{md['checksum']}"
        if store.has_item(path): continue
        campaign.scanner.joint_trims=trims
        try:
            profile=campaign.scanner.noise(path,mode,trims[c],campaign.limits.verify_points,
                opts.verification_repeats,center=md["target_mv"],prior_halfwidth=45.)
            store.put(path,dict(mode=mode,checksum=md["checksum"],target_mv=md["target_mv"],
                joint_trims=trims,source=campaign.backend.kind,observed_scope="isolated_comparator_with_all_selected_trims"),
                **noise_features(profile))
        finally:
            campaign.scanner.joint_trims=None
    md["status"]="verified_selected_paths"
    store.put(plan,md,**arr)
    # This is a recommended NUM map, not an operating-window configuration.
    verified=[]
    for j,c in enumerate(comps):
        v=store.get(f"joint_verification/{key((c,current))}/{md['checksum']}")[1]
        verified.append(np.where(arr["codes"][j]>=0,strict_centers(v),np.nan))
    verified=np.asarray(verified)
    suitable=suitability(verified,md["target_mv"],md["tolerance_mv"])
    document=dict(md,verified_selected_scope_only=True,operating_windows_verified=False,
                  qualified_for_selected_baseline=suitable["all_hit"].tolist(),
                  active_coordinates=[list(p) for p in campaign.pixels],
                  selected_codes={c:arr["codes"][j].tolist() for j,c in enumerate(comps)},
                  installed_codes={c:list(trims[c]) for c in comps},
                  verified_center_mv={c:[float(v) if np.isfinite(v) else None for v in verified[j]]
                                      for j,c in enumerate(comps)})
    from .storage import write_json
    write_json(campaign.path/"joint"/f"recommended_trim_{current}.json",document)
