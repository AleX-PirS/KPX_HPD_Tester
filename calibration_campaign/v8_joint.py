"""Read-only post-campaign diagnostics and exact chain optimization.

No result from this module is written to the ASIC. The common baseline is an
effective threshold target, not a simultaneous operating threshold setting.
"""
import numpy as np
from itertools import combinations


def joint_codes(centers, target, tolerance=2., penalty=1.):
    """Lexicographic maximize hits, minimize squared errors plus adjacent penalty.
    centers shape (comparators, NUM). Missing values cannot be selected.
    """
    a=np.asarray(centers,float)
    if a.ndim!=2 or not a.shape[0] or not np.isfinite(target) or penalty<0 or tolerance<0:
        raise ValueError("Invalid joint calibration problem")
    n,k=a.shape
    if not np.all(np.isfinite(a).any(axis=1)):
        return None
    hit=np.abs(a-target)<=tolerance
    err=(a-target)**2
    cost=np.full((n+1,k),np.inf)
    for j in np.flatnonzero(np.isfinite(a[0])):
        cost[int(hit[0,j]),j]=err[0,j]
    backs=[]
    for c in range(1,n):
        new=np.full_like(cost,np.inf)
        back=np.full((n+1,k),-1,int)
        for j in np.flatnonzero(np.isfinite(a[c])):
            # Missing previous values must never make 0*nan or 0*inf valid.
            delta=np.where(np.isfinite(a[c-1]),(a[c,j]-a[c-1])**2,0.)
            for h in range(c+1):
                vals=cost[h]+penalty*delta+err[c,j]
                i=int(np.argmin(vals))
                g=h+int(hit[c,j])
                if np.isfinite(vals[i]):
                    new[g,j]=vals[i]
                    back[g,j]=i
        backs.append(back)
        cost=new
    h=int(np.flatnonzero(np.isfinite(cost).any(axis=1))[-1])
    j=int(np.argmin(cost[h]))
    res=[j]
    for c in range(n-1,0,-1):
        prev=backs[c-1][h,j]
        h-=int(hit[c,j])
        j=int(prev)
        res.append(j)
    return np.array(res[::-1],int)


def mad_z(v):
    v=np.asarray(v,float); f=np.isfinite(v)
    out=np.full(v.shape,np.nan)
    if f.sum()<5:
        return out
    m=np.median(v[f]); scale=1.4826*np.median(np.abs(v[f]-m))
    if scale>0:
        out[f]=(v[f]-m)/scale
    return out


def analyze_joint(reference, pixels, tolerance=2., penalties=(0.,.25,1.,4.), manual_target=None):
    """Estimate common terms from NUM16, choose candidate maps; no physical claims."""
    import pandas as pd
    pix=np.asarray(pixels,int)
    rows=[]; summary=[]; pairs=[]; spatial=[]; anomalies=[]
    for current in sorted({i for c,i in reference}):
        comps=[c for c in ("CMP_B","CMP_C","CMP_D") if (c,current) in reference]
        if len(comps)<2: continue
        a=np.stack([reference[c,current]["center"] for c in comps],axis=1)
        if a.shape[0]!=len(pix): raise ValueError("Reference pixel indexing mismatch")
        base=a[:,:,16]
        complete=np.isfinite(base).all(axis=1)
        # 4x4 checkerboard holdout; choose one target using training channels only.
        hold=((pix[:,0]//4+pix[:,1]//4)%2)==1
        train=complete&~hold
        if not train.any(): continue
        target=float(np.median(base[train])) if manual_target is None else float(manual_target)
        comp_mean=np.nanmedian(base[train],axis=0)
        resid=base-comp_mean
        common=np.full(len(pix),np.nan)
        common[complete]=np.mean(resid[complete],axis=1)
        diff=resid-common[:,None]
        common_z=mad_z(common)
        diff_z=np.column_stack([mad_z(diff[:,j]) for j in range(len(comps))])
        for j,c in enumerate(comps):
            valid=np.isfinite(base[:,j])
            if valid.sum()>=4:
                x,y=pix[valid].T
                design=np.column_stack((np.ones(len(x)),x,y))
                if np.linalg.matrix_rank(design)==3:
                    beta=np.linalg.lstsq(design,base[valid,j],rcond=None)[0]
                    e=base[valid,j]-design@beta
                    spatial.append(dict(current=current,comparator=c,n=int(valid.sum()),column_mv_per_cell=beta[1],
                                        row_mv_per_cell=beta[2],rmse_mv=float(np.sqrt(np.mean(e**2)))))
        for (i,c),(j,d) in combinations(enumerate(comps),2):
            valid=np.isfinite(base[:,i])&np.isfinite(base[:,j])
            if valid.sum()>=3:
                u,v=base[valid,i],base[valid,j]
                p=pd.Series(u); q=pd.Series(v)
                pairs.append(dict(current=current,comparator1=c,comparator2=d,n=int(valid.sum()),
                                  pearson=p.corr(q),spearman=p.rank().corr(q.rank())))
        for p,(x,y) in enumerate(pix):
            if complete[p]:
                score=diff_z[p]
                signal="common_component_candidate" if abs(common_z[p])>=4 else (
                    "individual_comparator_candidate" if np.any(np.abs(score)>=4) else "none")
                anomalies.append(dict(current=current,column=x,row=y,common_mv=common[p],common_robust_z=common_z[p],
                                      classification=signal,auto_mask=False,
                                      **{f"{c}_differential_mv":diff[p,j] for j,c in enumerate(comps)}))
        for lam in penalties:
            count=allhit=0; abs2=[]; adj2=[]; hold_n=hold_hits=0
            for p,(x,y) in enumerate(pix):
                q=joint_codes(a[p],target,tolerance,lam)
                if q is None: continue
                out=a[p,np.arange(len(comps)),q]
                hits=np.abs(out-target)<=tolerance
                count+=1; allhit+=int(hits.all())
                abs2.extend((out-target)**2); adj2.extend(np.diff(out)**2)
                if hold[p]: hold_n+=1; hold_hits+=int(hits.all())
                for j,c in enumerate(comps):
                    rows.append(dict(current=current,column=x,row=y,comparator=c,penalty=lam,
                        target_mv=target,selected_num=q[j],predicted_mv=out[j],holdout=hold[p],physical_verification=False))
            summary.append(dict(current=current,comparators=len(comps),penalty=lam,target_mv=target,
                population=len(pix),n_valid=count,all_within_tolerance=allhit,
                fraction_all=allhit/len(pix),rmse_mv=np.sqrt(np.mean(abs2)) if abs2 else np.nan,
                adjacent_rmse_mv=np.sqrt(np.mean(adj2)) if adj2 else np.nan,
                holdout_population=int(hold.sum()),holdout_valid=hold_n,
                holdout_fraction_all=hold_hits/max(1,int(hold.sum())),
                verification="reference_prediction_only"))
    return {"joint/candidate_maps.csv":rows,"joint/summary.csv":summary,"joint/within_cell_correlations.csv":pairs,
            "joint/spatial_gradients.csv":spatial,"joint/anomaly_candidates.csv":anomalies}


def estimate_remaining(document, *, active_kind=None, active_elapsed_s=0., current_scan_eta_s=0.):
    """Estimate remaining stage durations from observed stages of the same kind.
    Unknown kind => unknown whole-campaign ETA. Deliberately excludes old fixed
    93-stage forecasts, which would mislead a reduced scope or REPLAY campaign.
    """
    plan=document.get("progress_stages",{}).get("by_kind",{})
    if not plan:
        return None
    samples={}
    for name,row in document.get("stages",{}).items():
        if row.get("status")=="complete" and row.get("elapsed_s") is not None:
            samples.setdefault(name.split("/")[0],[]).append(row["elapsed_s"])
    total=0.
    for kind,n in plan.items():
        seen=samples.get(kind,[])
        remaining=max(0,n-len(seen))
        if remaining and not seen:
            return None
        if remaining:
            estimate=float(np.median(seen))
            if kind==active_kind:
                total+=(remaining-1)*estimate + max(0.,estimate-active_elapsed_s,current_scan_eta_s)
            else:
                total+=remaining*estimate
    return total
