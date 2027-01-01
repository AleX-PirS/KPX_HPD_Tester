"""Reproducible, offline whole-channel and analog-path feature tables."""
from itertools import combinations
import numpy as np
import pandas as pd
from .v9_joint import strict_centers,optimize_target,choose_codes,suitability
from .v8_joint import mad_z
from .charge import INJECTION_E_PER_MV


def _rmse(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x*x))) if len(x) else np.nan


def _summary(a,target,tol):
    s=suitability(a,target,tol)
    span=np.where(s["complete"],np.max(a,axis=0)-np.min(a,axis=0),np.nan)
    return dict(population=a.shape[1],comparators=a.shape[0],complete=int(s["complete"].sum()),
        all_within_tolerance=int(s["all_hit"].sum()),fraction_all=float(s["all_hit"].mean()),
        comparator_hits=int(s["hit"].sum()),comparator_population=int(a.size),
        center_rmse_mv=_rmse(a-target),within_channel_span_rmse_mv=_rmse(span))


def _common(a,pixels,current,quantity,method):
    metrics=[]; rows=[]
    valid=np.isfinite(a).all(0)
    if valid.sum()<3: return metrics,rows
    b=a[:,valid]; d=b-np.median(b,axis=1)[:,None]
    avg=d.mean(0); diff=d-avg
    cov=np.cov(b)
    share=float(np.mean(cov[np.triu_indices(len(b),1)])/np.mean(np.diag(cov))) if np.mean(np.diag(cov))>0 else np.nan
    x=pixels[valid]
    X=np.column_stack((np.ones(len(x)),x))
    fit=X@np.linalg.lstsq(X,avg,rcond=None)[0]
    var=np.sum((avg-avg.mean())**2)
    r2=1-np.sum((avg-fit)**2)/var if var>0 else np.nan
    z=mad_z(avg); dz=np.column_stack([mad_z(v) for v in diff])
    metrics.append(dict(bias_code=current,quantity=quantity,method=method,n=int(valid.sum()),
        mean_offdiagonal_covariance_ratio=share,common_spatial_r2=r2,
        common_component_rms=_rmse(avg),differential_component_rms=_rmse(diff)))
    for i,(col,row) in enumerate(x):
        rows.append(dict(bias_code=current,quantity=quantity,method=method,column=int(col),row=int(row),
                        common_component=avg[i],common_robust_z=z[i],
                        max_abs_differential=float(np.max(abs(diff[:,i]))),
                        max_abs_differential_robust_z=float(np.max(abs(dz[i]))) if np.isfinite(dz[i]).all() else np.nan,
                        recommend_review=bool(abs(z[i])>=4 or np.any(abs(dz[i])>=4)),auto_mask=False))
    return metrics,rows


def analyze_v9(db,meta,oracle,active,individual,signals):
    active=np.asarray(active,int)
    ix=pd.MultiIndex.from_arrays(active.T,names=["column","row"])
    results=[]; cells=[]; pairs=[]; common=[]; anomalies=[]; transfer=[]; repeat_rows=[]
    scope=meta.get("config",{}).get("comparators") or sorted({m[0] for m in oracle})
    if not scope and individual: scope=sorted({r["comparator"] for r in individual})
    scope=[c for c in ("CMP_B","CMP_C","CMP_D") if c in scope]
    tol=float(meta.get("config",{}).get("joint_tolerance_mv",2.0))
    df=pd.DataFrame(individual)
    currents=sorted({m[1] for m in oracle}|set(df.get("bias_code",[]))|
                    {int(n.split("/")[-1]) for n in db.names("joint_plan/")})
    def add(current,method,target,values,origin,codes=None,goal="common_baseline"):
        s=_summary(values,target,tol)
        results.append(dict(bias_code=current,method=method,origin=origin,goal=goal,
                            target_mv=float(target) if np.ndim(target)==0 else np.nan,tolerance_mv=tol,
                            comparator_scope=",".join(scope),**s))
        flags=suitability(values,target,tol)
        for i,(col,row) in enumerate(active):
            cells.append(dict(bias_code=current,method=method,origin=origin,column=int(col),row=int(row),
                         goal=goal,target_mv=float(target) if np.ndim(target)==0 else np.nan,
                         all_valid=bool(flags["complete"][i]),all_within_tolerance=bool(flags["all_hit"][i]),
                         **{c+"_mv":values[j,i] for j,c in enumerate(scope)},
                         **({c+"_num":int(codes[j,i]) for j,c in enumerate(scope)} if codes is not None else {})))
    if len(scope)>=2:
        for i in currents:
            cube=np.stack([strict_centers(oracle[c,i]) if (c,i) in oracle else np.full((len(active),32),np.nan) for c in scope])
            plan=db.get(f"joint_plan/{i}")
            target=plan[0].get("target_mv") if plan else None
            if target is None: target=optimize_target(cube,tol)
            base=cube[:,:,16]
            m,r=_common(base,active,i,"noise_center_mv","NUM16_reference");common+=m;anomalies+=r
            if target is None: continue
            if np.isfinite(cube).any():
                q,y=choose_codes(cube,target)
                add(i,"full_NUM_reference",target,y,"in_sample_upper_bound_not_verification",q)
            if plan and "codes" in plan[1]:
                md,arr=plan; add(i,"joint_device",target,arr["predicted_mv"],"candidate_prediction",arr["codes"])
                from .analysis import key
                rows=[]
                for j,c in enumerate(scope):
                    v=db.get(f"joint_verification/{key((c,i))}/{md['checksum']}")
                    y=strict_centers(v[1]) if v else np.full(len(active),np.nan)
                    rows.append(np.where(arr["codes"][j]>=0,y,np.nan))
                add(i,"joint_device",target,np.asarray(rows),"joint_trims_independent_readout_"+meta["source"],arr["codes"])
            if not df.empty:
                sub=df[df.bias_code.eq(i)&df.status_label.eq("strict_fit")&df.selected_num.ge(0)&df.in_evaluation.eq(True)]
                for method,g in sub.groupby("method"):
                    if not set(scope)<=set(g.comparator): continue
                    a=np.stack([g[g.comparator.eq(c)].drop_duplicates(["column","row"]).set_index(["column","row"]).accepted_mv.reindex(ix).to_numpy() for c in scope])
                    add(i,method,target,a,"separately_installed_control_"+meta["source"])
                    goals=np.array([g[g.comparator.eq(c)].nominal_mv.median() for c in scope])[:,None]
                    if np.isfinite(goals).all():
                        add(i,method,goals,a,"separately_installed_control_"+meta["source"],goal="original_per_comparator_nominal")
    # Group by actual method alias, not map hash across comparators.
    sig=pd.DataFrame(signals)
    if not sig.empty:
        aliases=[]
        for name in db.names("signal_map/"):
            md,_=db.get(name); c,i=md["mode"]
            aliases.append(dict(comparator=c,bias_code=i,map_key=md["ref"].split("/")[-1],method=md["method"]))
        if aliases:
            sig=sig.merge(pd.DataFrame(aliases),on=["comparator","bias_code","map_key"],how="inner")
        else: sig["method"]="unlabelled"
        sig=sig[sig.status_code.eq(0)&np.isfinite(sig.v50_mv)&np.isfinite(sig.applied_mv)&sig.applied_mv.gt(0)]
        gain_code=meta.get("charge_context",{}).get("gain_code",meta.get("limits",{}).get("gain"))
        for (c,i,method,col,row),g in sig.groupby(["comparator","bias_code","method","column","row"]):
            z=g.pivot_table(index="applied_mv",columns="side",values=["v50_mv","width_10_90_mv"],aggfunc="first")
            if not all(("v50_mv",q) in z for q in (-1,1)): continue
            z=z.dropna(subset=[("v50_mv",-1),("v50_mv",1)])
            if len(z)<3: continue
            x=z.index.to_numpy(float); left=z["v50_mv",-1].to_numpy(); right=z["v50_mv",1].to_numpy()
            half=(right-left)/2; mid=(right+left)/2
            slope,off=np.polyfit(x,half,1)
            if slope<=0: continue
            gain=slope*1000/INJECTION_E_PER_MV
            widths=[]
            for q in (-1,1):
                if ("width_10_90_mv",q) in z: widths.extend(z["width_10_90_mv",q])
            width=float(np.nanmedian(widths)) if widths else np.nan
            transfer.append(dict(comparator=c,bias_code=i,method=method,column=int(col),row=int(row),
                gain_code=gain_code,n_amplitudes=len(x),gain_mv_per_ke_nominal= gain,offset_mv=off,
                midpoint_mv=float(np.mean(mid)),midpoint_span_mv=float(np.ptp(mid)),
                halfspan_residual_rmse_mv=_rmse(half-(slope*x+off)),
                left_slope_mv_per_mv=float(np.polyfit(x,left,1)[0]),right_slope_mv_per_mv=float(np.polyfit(x,right,1)[0]),
                transition_sigma_e_nominal=width/2.5631031311*1000/gain,
                input_charge_basis="nominal_10fF_and_injection_DAC_LUT_not_measured_REF1_REF2"))
        t=pd.DataFrame(transfer)
        if not t.empty and len(scope)>=2:
            for (i,method),g in t.groupby(["bias_code","method"]):
                for quantity in ("gain_mv_per_ke_nominal","midpoint_mv"):
                    a=np.stack([g[g.comparator.eq(c)].set_index(["column","row"])[quantity].reindex(ix).to_numpy() for c in scope])
                    m,r=_common(a,active,i,quantity,method); common+=m;anomalies+=r
                    for j,k in combinations(range(len(scope)),2):
                        v=np.isfinite(a[j])&np.isfinite(a[k])
                        if v.sum()>=3 and np.std(a[j,v])>0 and np.std(a[k,v])>0:
                            pairs.append(dict(bias_code=i,method=method,quantity=quantity,comparator1=scope[j],
                                  comparator2=scope[k],n=int(v.sum()),pearson=float(np.corrcoef(a[j,v],a[k,v])[0,1])))
    for name in db.names("scurve_state/"):
        md,arr=db.get(name)
        n=md.get("totals",{})
        repeat_rows.append(dict(scan=name,comparator=md["mode"][0],bias_code=md["mode"][1],
            policy=md.get("detail_repeat_policy","fixed_two"),signal_frames=n.get("signal_frames"),logical_frames=n.get("logical_frames"),reused_frames=n.get("reused_frames"),
            background_frames=n.get("background_frames"),n_pixels=n.get("n_pixels"),
            complete=n.get("completed"),omitted_quality_reads=int(np.sum(arr.get("omitted_quality_repeats",0))),
            additional_repeats=int(np.sum(arr.get("additional_repeats",0))),elapsed_s=n.get("elapsed_s")))
    # Ranking is per whole matrix current, not best separate comparator currents.
    ranked=sorted([r for r in results if r["method"]=="joint_device" and r["origin"].startswith("joint_trims")],
                  key=lambda r:(-r["fraction_all"],-r["complete"],r["center_rmse_mv"] if np.isfinite(r["center_rmse_mv"]) else np.inf))
    for j,r in enumerate(ranked,1): r["rank"]=j
    cost=[]
    documents=dict(db.scan_docs())
    for scan,count,seconds in db.db.execute("SELECT scan,COUNT(*),SUM(seconds) FROM attempts WHERE scan LIKE 'joint_verification/%' AND status='complete' GROUP BY scan"):
        doc=documents.get(scan,{})
        if "mode" not in doc: continue
        c,i=doc["mode"]
        cost.append(dict(bias_code=i,comparator=c,scan=scan,successful_physical_or_emulator_frames=count,
                         journal_seconds=seconds,source=meta["source"],scope="joint_verification_only"))
    return {"joint/operational_summary.csv":results,"joint/calibration_cost.csv":cost,"joint/operational_channels.csv":cells,
            "joint/recommended_current.csv":ranked,"joint/common_component.csv":common,"joint/review_channels.csv":anomalies,
            "csa/three_point_transfer.csv":transfer,"csa/within_channel_correlations.csv":pairs,
            "scurves/adaptive_repeat_audit.csv":repeat_rows}


def plot_v9(path,tables):
    """Publication-preparation figures with labelled scope and units."""
    import matplotlib.pyplot as plt
    from pathlib import Path
    out=Path(path)/"figures"; out.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ("svg","png"):
            fig.savefig(out/(name+"."+ext),dpi=250,bbox_inches="tight")
        plt.close(fig)
    df=pd.DataFrame(tables["joint/operational_summary.csv"])
    if not df.empty:
        # Keep distinct origin labels. Measured independent and composite
        # maps are deliberately not mixed with the in-sample upper bound.
        df=df[df.goal.eq("common_baseline")].copy()
        df["label"]=df.method+" / "+df.origin.map(lambda x:
            "joint verification" if x.startswith("joint_trims") else
            "independent" if x.startswith("separately") else "reference estimate")
        df=df.sort_values("fraction_all",ascending=False)
        keep=list(dict.fromkeys(df[df.method.eq("joint_device")|df.method.eq("full_NUM_reference")].label))
        keep+=list(x for x in df.label.unique() if x not in keep)[:5]
        fig,ax=plt.subplots(figsize=(8,4.6))
        for name,g in df[df.label.isin(keep)].groupby("label"):
            g=g.sort_values("bias_code")
            ax.plot(g.bias_code,100*g.fraction_all,marker="o",label=name)
        ax.set(xlabel="Bias DAC code",ylabel="All selected comparators within tolerance, %",ylim=(0,103))
        ax.grid(alpha=.22);ax.legend(fontsize=8,loc="best")
        save(fig,"v9_whole_channel_coverage")
    d=pd.DataFrame(tables["joint/operational_channels.csv"])
    if not d.empty:
        d=d[d.origin.str.startswith("joint_trims")]
        for current,g in d.groupby("bias_code"):
            xs=sorted(g.column.unique());ys=sorted(g.row.unique()); a=np.full((len(ys),len(xs)),np.nan)
            for x in g.itertuples():
                a[ys.index(x.row),xs.index(x.column)]=2 if x.all_within_tolerance else 1 if x.all_valid else 0
            from matplotlib.colors import ListedColormap,BoundaryNorm
            fig,ax=plt.subplots(figsize=(5.2,5.2)); cmap=ListedColormap(["#b1b1b1","#cf7955","#2b8a78"])
            im=ax.imshow(a,origin="lower",extent=[xs[0]-.5,xs[-1]+.5,ys[0]-.5,ys[-1]+.5],
                         cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),interpolation="nearest")
            cb=fig.colorbar(im,ax=ax,ticks=[0,1,2],shrink=.8);cb.ax.set_yticklabels(["incomplete","out of tolerance","within tolerance"])
            ax.set(xlabel="Column",ylabel="Row",title=f"Joint trim verification, DAC {current}")
            save(fig,f"v9_channel_suitability_{current}")
    c=pd.DataFrame(tables["csa/three_point_transfer.csv"])
    if not c.empty:
        c=c[c.method.eq("initial")] if c.method.eq("initial").any() else c
        fig,ax=plt.subplots(figsize=(7,4.3))
        for name,g in c.groupby("comparator"):
            ax.hist(g.gain_mv_per_ke_nominal,bins=36,histtype="step",density=True,linewidth=1.6,label=name)
        ax.set(xlabel="Effective gain, mV / 1000 e (nominal injection)",ylabel="Probability density")
        ax.legend();ax.grid(alpha=.2)
        save(fig,"v9_csa_three_point_gain")
