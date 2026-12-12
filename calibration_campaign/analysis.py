"""Offline summaries. The analyzer never creates a stand connection."""

from pathlib import Path
import hashlib
import json
import tempfile
import zipfile

import numpy as np
import pandas as pd

from .scans import FEATURES, FIT_OK, STATUS_LABELS, load_profile, noise_features
from .settings import TOLERANCES
from .storage import Store, read_json, sha256, write_json

def csv(path, data, columns=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame(data,columns=columns)
    if "bias_code" in table:
        table.insert(list(table.columns).index("bias_code")+1,"bias_nominal_na",table["bias_code"])
    temp = path.with_name(path.name+".tmp")
    table.to_csv(temp,index=False,float_format="%.11g")
    temp.replace(path)


def key(mode):
    return mode[0][-1]+str(mode[1])


def rmse(a):
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a*a))) if len(a) else np.nan


def measure(value,target,population,code,width=None,sat=None):
    good = np.isfinite(value)&(code>=0)
    clean = value[good]
    delta = clean-target
    err = np.abs(delta)
    n = len(clean)
    decision = int((code>=0).sum())
    result = dict(population=population,n_decisions=decision,n_valid=n,coverage=n/population,
                  missing_decisions=population-decision,missing_thresholds=population-n,
                  invalid_or_unknown_fraction=(population-n)/population,
                  mean_mv=float(clean.mean()) if n else np.nan,
                  std_mv=float(clean.std()) if n else np.nan,
                  rmse_mv=rmse(delta),mae_mv=float(err.mean()) if n else np.nan,
                  bias_mv=float(delta.mean()) if n else np.nan,
                  median_abs_mv=float(np.median(err)) if n else np.nan,
                  p95_mv=float(np.quantile(err,.95)) if n else np.nan,
                  p99_mv=float(np.quantile(err,.99)) if n else np.nan,
                  max_abs_mv=float(err.max()) if n else np.nan,
                  edge_codes=int(((code==0)|(code==31)).sum()),
                  edge_fraction=float(((code==0)|(code==31)).sum())/population)
    for tol in TOLERANCES:
        tag = str(tol).replace(".","_")
        h = int(np.sum(err<=tol))
        result[f"hits_{tag}"] = h
        result[f"fraction_{tag}"] = h/population
        result[f"fraction_conditional_{tag}"] = h/n if n else np.nan
    if width is not None:
        w = width[np.isfinite(width)&good]
        result["median_sigma_mv"] = float(np.median(w)) if len(w) else np.nan
    if sat is not None:
        result["saturated_exposure_pixels"] = int(np.nansum(sat))
        result["pixels_with_saturation"] = int(np.count_nonzero(sat>0))
        result["fraction_pixels_saturated"] = result["pixels_with_saturation"]/population
    return result


def reference_path(path, root, entry):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Недопустимый путь эталона")
    local = path/"raw"/"refs"/relative
    return local if local.is_file() else root/"references"/relative


def reference_features(path, root, db, volts, dst):
    data = {}
    refs = []
    for name in db.names("reference/"):
        entry = db.get(name)[0]
        comp = entry["compatibility"]["comparator"]
        curr = entry["compatibility"]["eo"]["DAC_CMP_BIAS_LSB"]
        ref = reference_path(path,root,entry)
        if not ref.is_file() or entry["sha256"] != sha256(ref):
            raise ValueError(f"Контрольная сумма полного эталона не совпала: {ref}")
        refs.append((ref,entry))
        slug = key((comp,curr))
        shape = (len(entry["compatibility"]["pixels"])-len(entry["compatibility"]["masked"]),32)
        target = dst/"features"/f"reference_{slug}.npz"
        target.parent.mkdir(parents=True,exist_ok=True)
        signature = hashlib.sha256((entry["sha256"]+sha256(Path(__file__).with_name("scans.py"))).encode()).hexdigest()
        if target.is_file():
            with np.load(target,allow_pickle=False) as read:
                if str(read["signature"]) == signature:
                    fields = {k: read[k] for k in FEATURES}
                else:
                    fields = None
        else:
            fields = None
        if fields is None:
            fields = {f:np.full(shape,np.nan) for f in FEATURES}
            with Store(ref,read_only=True) as store:
                for scan,doc in store.scan_docs():
                    trim = int(scan.split("/")[-1])
                    p = load_profile(store,scan,doc,volts[comp])
                    for k,v in noise_features(p).items():
                        fields[k][:,trim] = v
            tmp = target.with_name(target.stem+".tmp.npz")
            np.savez_compressed(tmp,signature=signature,**fields)
            tmp.replace(target)
        data[(comp,curr)] = fields
    return data,refs


def collect_scans(db):
    result = {}
    for scan,doc in db.scan_docs():
        result[scan] = doc
    return result


def extract_profile(db,scan_docs,path,volts):
    names = [name for name in (path+"/base",path+"/fine") if name in scan_docs]
    out = None
    for name in names:
        doc = scan_docs[name]
        profile = load_profile(db,name,doc,volts[doc["mode"][0]])
        out = profile if out is None else out.combine(profile)
    return out


def operation_rows(db, phase_prefix=None):
    docs = dict(db.scan_docs())
    row = {}
    for name,g,r,status,utc,elapsed,details in db.attempt_rows():
        phase = name.split("/")[0] if phase_prefix is None else phase_prefix
        d = docs[name]
        mode = tuple(d["mode"])
        source = details.get("source",d["source"])
        bucket = row.setdefault((phase,mode,source),dict(
            stage=phase,comparator=mode[0],bias_code=mode[1],source=source,
            journal_entries=0,successful_exposures=0,failed_unknown=0,native_attempts_known=0,
            simulated_group_exposures=0,exposure_seconds_nominal=0.,wall_s=0.,
            threshold_writes=0,trim_map_commits=0,injection_map_commits=0,ref_write_pairs=0,
            window_configurations=0,mode_initializations=0,pixel_reads=0,
            accepted_readouts=0,unknown_action_costs=0))
        bucket["journal_entries"] += 1
        if status != "complete":
            bucket["failed_unknown"] += 1
            bucket["unknown_action_costs"] += 1
            lost = details.get("adapter_lost_shot") or {}
            bucket["native_attempts_known"] += lost.get("upo_acquisition_attempt_count",0)
            bucket["pixel_reads"] += lost.get("get_pixel_requests",0)
        else:
            bucket["successful_exposures"] += 1
            bucket["simulated_group_exposures"] += details.get("simulated_group_exposures",0)
            for dst,src in (("native_attempts_known","upo_acquisition_attempt_count"),
                            ("threshold_writes","threshold_write"),("trim_map_commits","trim_map_commit"),
                            ("injection_map_commits","injection_map_commit"),("ref_write_pairs","ref_write_pair"),
                            ("window_configurations","window_configuration"),
                            ("mode_initializations","mode_initialization"),("pixel_reads","get_pixel_requests"),
                            ("accepted_readouts","n_valid")):
                bucket[dst] += details.get(src,0)
            bucket["exposure_seconds_nominal"] += details.get("exposure_s",0.)
        bucket["wall_s"] += elapsed or 0.
    return list(row.values())


def oracle_summary(table,target,code):
    truth = table["center"]
    d = abs(truth-target)
    selected = np.where(code>=0, truth[np.arange(len(code)),code.clip(min=0)],np.nan)
    best = np.where(np.isfinite(d),d,np.inf).min(1)
    best[~np.isfinite(best)] = np.nan
    return selected,best,abs(selected-target)-best


def ci_pairs(a,b,threshold,blocks):
    """Paired physical block bootstrap. Estimates remain conditional on this matrix."""
    if len(blocks) < 2:
        return (np.nan,)*4
    rng = np.random.default_rng(62517)
    xa,xb,na,nb = [],[],[],[]
    squares_a,squares_b,support = [],[],[]
    for block in blocks:
        x,y = a[block],b[block]
        ok = np.isfinite(x)&np.isfinite(y)
        squares_a.append(float(np.nansum(x[ok]**2)))
        squares_b.append(float(np.nansum(y[ok]**2)))
        support.append(int(ok.sum()))
        xa.append(float(np.sum(abs(x)<=threshold)))
        xb.append(float(np.sum(abs(y)<=threshold)))
        na.append(len(block))
    ix = rng.integers(0,len(blocks),size=(1200,len(blocks)))
    n = np.asarray(support)[ix].sum(1)
    good = n>0
    delta = (np.array(xa)-np.array(xb))[ix].sum(1)/np.asarray(na)[ix].sum(1)
    z = ((np.sqrt(np.asarray(squares_a)[ix].sum(1)[good]/n[good]))-
         (np.sqrt(np.asarray(squares_b)[ix].sum(1)[good]/n[good])))
    d0,d1 = np.quantile(delta,[.025,.975])
    r0,r1 = np.quantile(z,[.025,.975]) if len(z) else (np.nan,np.nan)
    return d0,d1,r0,r1


def analyze(path, root, settings, update=False):
    """Regenerate tables from raw scans and trajectories, without changing acquisition state."""
    path,root = Path(path),Path(root)
    meta = read_json(path/"metadata"/"campaign.json")
    voltage_doc = read_json(path/"metadata"/"voltages.json")
    if meta is None or voltage_doc is None:
        raise FileNotFoundError("Нет метаданных исходной кампании")
    if not (path/"raw"/"campaign.sqlite").is_file():
        raise FileNotFoundError("В выбранной кампании еще нет измерительных блоков")
    volts = {k:np.asarray(v["mv"],dtype=float) for k,v in voltage_doc.items()}
    active = np.array(meta["active_pixels"])
    pixel_pos = {tuple(p): j for j,p in enumerate(meta["pixels"])}
    phys = np.array([pixel_pos[tuple(p)] for p in active])
    all_px = np.array(meta["pixels"])
    n = len(all_px)
    src = meta["source"]
    metrics, individual, maps, comparisons, reconstruction, characteristics = [],[],[],[],[],[]
    traces, costs, predictions, weights, flags, diagnostics, rates = [],[],[],[],[],[],[]
    references, phase_costs, profiles = [],[],[]
    rows_by_mode = {}
    raw_sql = path/"raw"/"campaign.sqlite"

    with Store(raw_sql,read_only=True) as db:
        oracle,refs = reference_features(path,root,db,volts,path)
        scan_docs = collect_scans(db)
        costs.extend(operation_rows(db))
        for ref,entry in refs:
            if entry["origin_campaign"] == meta["id"]:
                with Store(ref,read_only=True) as saved:
                    costs.extend(operation_rows(saved,"full"))
            references.append(dict(entry,reused=entry["origin_campaign"]!=meta["id"]))
        archived_pending = []
        completed_path = {r["path"] for r in references}
        for item in db.names("pending/"):
            entry = db.get(item)[0]
            if entry["path"] not in completed_path:
                partial = reference_path(path,root,entry)
                if partial.is_file():
                    with Store(partial,read_only=True) as raw:
                        costs.extend(operation_rows(raw,"full_partial"))
                    archived_pending.append((partial,entry))
        for name in db.names("count_ranking/"):
            d,_ = db.get(name)
            for row in d["rows"]:
                profiles.append(dict(row,comparator=d["mode"][0],bias_code=d["mode"][1],
                                     chosen=row["global_code"]==d["chosen"],source=src))
        for prefix in ("pilot/","coordinate/","selected_current/","skip/","count_flags/","fast_done/"):
            for name in db.names(prefix):
                d,_ = db.get(name)
                diagnostics.append(dict(record=name, metadata=json.dumps(d,ensure_ascii=False,sort_keys=True)))
        verify = {}
        for name in db.names("map/"):
            md,a = db.get(name)
            mode = tuple(md["mode"])
            method = md["method"]
            source = dict(comparator=mode[0],bias_code=mode[1],method=method,source=src)
            chosen = a["codes"]
            path_alias = db.get(f"verify_map/{key(mode)}/{method}")
            fit = {k:np.full(len(active),np.nan) for k in FEATURES}
            if path_alias:
                prefix = path_alias[0]["ref"]
                if prefix not in verify:
                    profile = extract_profile(db,scan_docs,prefix,volts)
                    if profile is not None:
                        verify[prefix] = noise_features(profile)
                if prefix in verify:
                    fit = verify[prefix]
            allow = np.ones(len(chosen),bool)
            eval_phys = np.ones(n,bool)
            if "evaluation_px" in md:
                allow = np.isin(np.arange(len(active)),md["evaluation_px"])
                eval_phys = (((all_px[:,0]-16)//4+all_px[:,1]//4)%2==1)
            population = int(eval_phys.sum())
            maps.extend(dict(source,column=int(p[0]),row=int(p[1]),selected_num=int(chosen[j]),
                             installed_num=int(a["installed"][j]),in_evaluation=bool(allow[j]),
                             control_acquired=path_alias is not None,
                         control_complete=bool(path_alias and db.get(path_alias[0]["ref"])))
                        for j,p in enumerate(active))
            maps.extend(dict(source,column=int(p[0]),row=int(p[1]),selected_num=-1,
                             installed_num=None,in_evaluation=bool(eval_phys[pixel_pos[tuple(p)]]),
                             control_acquired=False,masked=True)
                        for p in meta["masked"])
            y = np.where(chosen>=0,fit["center"],np.nan)
            for j,p in enumerate(active):
                individual.append(dict(source,column=int(p[0]),row=int(p[1]),
                    selected_num=int(chosen[j]),installed_num=int(a["installed"][j]),
                    target_mv=md["target"],nominal_mv=md["nominal"],in_evaluation=bool(allow[j]),
                    accepted_mv=float(y[j]),status_label=STATUS_LABELS.get(fit["status"][j],"not_observed"),
                    **{(f if f in ("points","usable_points","repeats","status","saturated","r2","asymmetry")
                       else f+"_mv" if f in ("center","width","uncertainty") else f+"_counts"):
                           val[j] for f,val in fit.items()}))
            rows_by_mode.setdefault(mode,{})[method]=(md,chosen,y)
            for name_goal,target in (("nominal",md["nominal"]),("own",md["target"])):
                selected_scope = chosen[allow]
                d = dict(source,goal=name_goal,target_mv=target,evaluation="independent_control",
                         control_acquired=path_alias is not None,
                         control_complete=bool(path_alias and db.get(path_alias[0]["ref"])))
                row = measure(y[allow],target,population,selected_scope,fit["width"][allow],fit["saturated"][allow])
                row["control_points_per_px"] = float(np.nanmean(fit["points"][allow])) if np.isfinite(fit["points"]).any() else np.nan
                if path_alias and path_alias[0]["ref"] in verify:
                    metrics.append(dict(d,**row))
                table = oracle.get(mode)
                if table is not None:
                    b,r,regret = oracle_summary(table,target,chosen)
                    oo = measure(b[allow],target,population,selected_scope)
                    for tol in TOLERANCES:
                        tag = str(tol).replace(".","_")
                        possible = int((r[allow]<=tol).sum())
                        oo[f"achievable_{tag}"] = possible
                        oo[f"opportunity_fraction_{tag}"] = oo[f"hits_{tag}"]/possible if possible else np.nan
                    metrics.append(dict(d,**oo,mean_regret_mv=float(np.nanmean(regret[allow]))
                                        if np.isfinite(regret[allow]).any() else np.nan,
                                        evaluation="reference_same_observables"))
            count_pts = md.get("count_points")
            phase_costs.append(dict(source,scope="standalone_protocol",count_global_points=count_pts,
                shared_aggregates=len(active)*len(meta["limits"]["trims"])*count_pts if count_pts else None,
                count_group_exposures=count_pts*len(meta["limits"]["trims"])*meta["config"]["fast_repeats"] if count_pts else None,
                effective_queries=md.get("effective_queries"),preparation=md.get("preparation"),
                control_scan=path_alias[0]["ref"] if path_alias else None))
        trace_targets = {}
        prediction_sets = {}
        for name in db.names("trace/"):
            md,a = db.get(name)
            mode = tuple(md["mode"])
            if "status" not in md:
                continue
            src_status = md["status"]
            table = oracle.get(mode)
            paid,y = a["paid"],a["center"]
            source = dict(comparator=mode[0],bias_code=mode[1],method=md["method"],
                          trajectory=src_status,source=src)
            target = md["target"]
            trace_targets[mode] = target
            error = abs(y-target)
            first_hit = np.min(np.where(error<=md["tolerance"],np.arange(1,paid.shape[1]+1),100),axis=1)
            for j,b in enumerate(md["budgets"]):
                c = a["choices"][j]
                seen = np.zeros((len(c),32),bool)
                rr,cc = np.nonzero(paid[:,:b]>=0)
                seen[rr,paid[rr,cc]] = True
                e = np.where(np.isfinite(error[:,:b]),error[:,:b],np.inf)
                best = e.argmin(1)
                est = y[np.arange(len(c)),best]
                est = np.where(np.isfinite(e.min(1)),est,np.nan)
                actions = (paid[:,:b]>=0).sum(1)
                metrics.append(dict(source,budget=b,goal="nominal", target_mv=target,
                    evaluation="paid_prefix_estimate", total_actions=int(actions.sum()),
                    mean_actions=float(actions.sum()/n), **measure(est,target,n,c)))
                for t in range(1,b+1):
                    rates.append(dict(source,budget=b,actions=t,total_actions=int(actions.sum()),
                                      hits=int((first_hit<=t).sum()),first_hit=int((first_hit==t).sum()),
                                      population=n,target_mv=target,tolerance_mv=md["tolerance"]))
                if table:
                    values,achieved,regret = oracle_summary(table,target,c)
                    obt = measure(values,target,n,c)
                    for tol in TOLERANCES:
                        tag = str(tol).replace(".","_")
                        count = int((achieved<=tol).sum())
                        obt[f"achievable_{tag}"] = count
                        obt[f"opportunity_fraction_{tag}"] = obt[f"hits_{tag}"]/count if count else np.nan
                    metrics.append(dict(source,budget=b,goal="nominal",target_mv=target,
                        evaluation="reference_prefix",total_actions=int(actions.sum()),
                        mean_actions=float(actions.sum()/n),mean_regret_mv=float(np.nanmean(regret))
                        if np.isfinite(regret).any() else np.nan,**obt))
                    pred_err = np.where(~seen,a["forecasts"][j]-table["center"],np.nan)
                    prediction_sets.setdefault((mode,src_status,b),{})[md["method"]] = pred_err
                    reconstruction.append(dict(source,budget=b,criterion="unmeasured_own",
                                               n=int(np.isfinite(pred_err).sum()),rmse_mv=rmse(pred_err)))
                forecasts = a["forecasts"][j]
                predictions.append(dict(source,budget=b,target_mv=target, file=f"features/trace_{key(mode)}_{src_status}_{md['method']}.npz"))
                for i,p in enumerate(active):
                    for step in np.flatnonzero(paid[i,:b]>=0):
                        if j != len(md["budgets"])-1:
                            continue
                        traces.append(dict(source,column=int(p[0]),row=int(p[1]),action=step+1,
                            num=int(paid[i,step]),target_mv=target,fit_mv=y[i,step],
                            sigma_mv=a["width"][i,step],u_mv=a["uncertainty"][i,step],
                            status=a["status"][i,step],points=a["points"][i,step],
                            repeats=a["repeats"][i,step],reason=md["reason_by_round"][step],
                            stop_reason=a["stop_reason"][i],
                            first_hit=None if first_hit[i]==100 else int(first_hit[i])))
                    weights.append(dict(source,budget=b,column=int(p[0]),row=int(p[1]),
                                        **{f"posterior_b{k}_mv":a["beta"][j,i,k] for k in range(6)}))
            nominal_name = path/"features"/f"trace_{key(mode)}_{src_status}_{md['method']}.npz"
            nominal_name.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(nominal_name,**a)
            phase_costs.append(dict(source,scope="threshold_trajectory",
                effective_queries=int((paid>=0).sum()),compute_cpu_seconds=md["compute_s"],
                simulated_group_exposures=md.get("simulated_exposures"),
                failed_queries=int(np.sum((paid>=0)&~np.isfinite(y)))))
        for (mode,scope,b),group in prediction_sets.items():
            support = np.logical_and.reduce([np.isfinite(g) for g in group.values()])
            for method,d in group.items():
                reconstruction.append(dict(comparator=mode[0],bias_code=mode[1],method=method,
                    trajectory=scope,source=src,budget=b,criterion="common_unqueried",
                    n=int(support.sum()),rmse_mv=rmse(d[support])))
        for mode,table in oracle.items():
            a = table["center"]
            targets = {trace_targets.get(mode), *[d["target"] for d,_,_ in
                         rows_by_mode.get(mode,{}).values()]} - {None}
            for target in sorted(targets):
                for quality in ("broad","strict"):
                    z = a if quality=="broad" else np.where(table["status"]==FIT_OK,a,np.nan)
                    error = np.where(np.isfinite(z),abs(z-target),np.inf)
                    row = np.arange(len(error))
                    best = np.where(np.isfinite(error.min(1)),error.argmin(1),-1)
                    value = np.where(best>=0,z[row,best.clip(min=0)],np.nan)
                    metrics.append(dict(comparator=mode[0],bias_code=mode[1],method="oracle",
                                        source=src,goal=quality,target_mv=target,evaluation="full_reference",
                                        **measure(value,target,n,best)))
            for i,p in enumerate(active):
                v = a[i]
                use = np.isfinite(v)
                d = np.diff(v)
                finite = np.isfinite(d)
                signs = np.sign(d[finite])
                nz = signs[signs!=0]
                if use.sum() >= 6:
                    from .frozen.models import DESIGN
                    coef, _, rk, _ = np.linalg.lstsq(DESIGN[use], v[use],rcond=None)
                    basis_rmse = rmse(v[use]-DESIGN[use]@coef) if rk==6 else np.nan
                else:
                    basis_rmse = np.nan
                characteristics.append(dict(comparator=mode[0],bias_code=mode[1],source=src,
                    column=int(p[0]),row=int(p[1]),n_working=int(use.sum()),
                    observed_span_mv=float(v[use].max()-v[use].min()) if use.any() else np.nan,
                    median_neighbor_step_mv=float(np.median(abs(d[finite]))) if finite.any() else np.nan,
                    reversals=int(np.sum(nz[1:]!=nz[:-1])),
                    basis_residual_rmse_mv=basis_rmse))
            for j in range(31):
                for i,p in enumerate(active):
                    if np.isfinite(a[i,j:j+2]).all():
                        flags.append(dict(comparator=mode[0],bias_code=mode[1],column=p[0],row=p[1],
                                          num=j,step_mv=a[i,j+1]-a[i,j]))
        tiles = ((all_px[:,0]-16)//4)*32 + all_px[:,1]//4
        blocks = [np.flatnonzero(tiles==k) for k in np.unique(tiles)]
        for mode,group in rows_by_mode.items():
            if "initial" not in group:
                continue
            target = group["initial"][0]["nominal"]
            baseline_names = [m for m in ("initial","maj_original","stat_distance") if m in group]
            for baseline in baseline_names:
                y0 = np.full(n,np.nan)
                y0[phys] = group[baseline][2]-target
                for m,(md,_,v) in group.items():
                    if m == baseline or "evaluation_px" in md:
                        continue
                    a = np.full(n,np.nan)
                    a[phys] = v-target
                    common = np.isfinite(a)&np.isfinite(y0)
                    d0,d1,r0,r1=ci_pairs(a,y0,2.,blocks)
                    comparisons.append(dict(comparator=mode[0],bias_code=mode[1],source=src,
                        method=m,baseline=baseline, nominal_mv=target,n_common=int(common.sum()),
                        rmse_method_mv=rmse(a[common]),rmse_baseline_mv=rmse(y0[common]),
                        paired_hit_fraction_delta=(np.sum(abs(a)<=2.)-np.sum(abs(y0)<=2.))/n,
                        hit_ci_low=d0,hit_ci_high=d1,rmse_ci_low_mv=r0,rmse_ci_high_mv=r1))
        signal_rows, gain, signal_meta = collect_signal(path,db,active,scan_docs,volts,src)
        noise_rows = collect_example_profiles(db,scan_docs,volts,active,meta)
        tables = {
            "metrics/accuracy.csv":metrics,"metrics/paired.csv":comparisons,
            "metrics/first_hits.csv":rates,"features/noise_results.csv":individual,
            "features/num_characteristics.csv":characteristics,"features/neighbor_steps.csv":flags,
            "features/noise_profile_examples.csv":noise_rows,"features/forecasts_index.csv":predictions,
            "features/effective_weights.csv":weights,"features/reconstruction.csv":reconstruction,
            "maps/trim_maps.csv":maps,"scurves/parameters.csv":signal_rows,"scurves/gain.csv":gain,
            "scurves/profile_examples.csv":signal_meta,"timing/operation_totals.csv":costs,
            "timing/standalone_costs.csv":phase_costs,"timing/trajectory_actions.csv":traces,
            "diagnostics/maj_targets.csv":profiles,"diagnostics/decisions.csv":diagnostics}
        for filename, rows in tables.items():
            csv(path/filename,rows)
        write_json(path/"metadata"/"analysis_summary.json",
            dict(source=src,acquisition_status=meta["acquisition_status"], references=references,
                 open_references=[r for _,r in archived_pending],n_modes=len(rows_by_mode),
                 files=list(tables),first_hit="observed_prefix; 2 mV stopping tolerance",
                 approximate_current_labels=True))
        if settings.generate_plots:
            from .figures import build_figures
            build_figures(path,meta,tables)
        if settings.export_analysis_archive:
            build_exports(path,db,refs,archived_pending)
    return tables


def collect_signal(path,db,active,scan_docs,volts,src):
    rows, gains, examples = [],[],[]
    for name in db.names("signal/"):
        md,data = db.get(name)
        mode = tuple(md["mode"])
        prefix = dict(comparator=mode[0],bias_code=mode[1],map_key=name.split("/")[-1],source=src)
        d = pd.DataFrame(data["results"],columns=["pixel","amplitude_index","side","v50_mv",
                          "width_10_90_mv","plateau_count","plateau_to_nominal","points","status_code"])
        for x in d.itertuples(index=False):
            i = int(x.pixel)
            v = md["pulses"][int(x.amplitude_index)]
            rows.append(dict(prefix,**x._asdict(),column=active[i,0],row=active[i,1],
                nominal_mv=v["requested_voltage_step_v"]*1000,
                applied_mv=v["voltage_step_v"]*1000, ref1=v["DAC_TST_REF1"],ref2=v["DAC_TST_REF2"],
                nominal_n=md["nominal_n"],actual_count_status="per_shot_in_raw_database",
                frequency_khz=md["frequency_khz"],high_time_ns=md["high_time_ns"],
                exposure_s=md["exposure_s"],
                status={0:"ok",1:"unresolved_crossing",2:"insufficient_or_high_background"}[int(x.status_code)]))
        for (i,s), group in d.groupby(["pixel","side"]):
            observed = group.dropna(subset=["v50_mv"]).sort_values("amplitude_index")
            if len(observed)<2:
                continue
            x = np.array([md["pulses"][int(k)]["voltage_step_v"]*1000 for k in observed.amplitude_index])
            y = observed.v50_mv.to_numpy()
            slope,off = np.polyfit(x,y,1)
            p = active[int(i)]
            gains.append(dict(prefix,column=p[0],row=p[1],side=s,n_amplitudes=len(y),gain_mv_per_mv=slope,
                              intercept_mv=off,residual_rmse_mv=rmse(y-slope*x-off)))
        for amp in range(len(md["pulses"])):
            subset = [k for k in scan_docs if k.startswith(f"{name}/q{amp}/") and k.endswith("/sig")]
            if not subset:
                continue
            k = sorted(subset)[0]
            info = scan_docs[k]
            sig = load_profile(db,k,info,volts[mode[0]])
            bg_name = k.removesuffix("/sig")+"/bg"
            bg = load_profile(db,bg_name,scan_docs[bg_name],volts[mode[0]])
            fine = k.removesuffix("/sig")+"/sig_fine"
            if fine in scan_docs:
                sig = sig.combine(load_profile(db,fine,scan_docs[fine],volts[mode[0]]))
                bg_f = fine.removesuffix("/sig_fine")+"/bg_fine"
                if bg_f not in scan_docs:
                    continue
                bg = bg.combine(load_profile(db,bg_f,scan_docs[bg_f],volts[mode[0]]))
            m,_,_ = sig.aggregate()
            b,_,_ = bg.aggregate()
            for g,v,y,z in zip(sig.codes,sig.voltage,m[:,0],b[:,0]):
                examples.append(dict(prefix,amplitude_mv=md["pulses"][amp]["voltage_step_v"]*1000,
                                     pixel=int(info["pixel_indices"][0]),global_code=g,voltage_mv=v,
                                     signal_count=y,background_count=z))
    return rows,gains,examples


def collect_example_profiles(db,scan_docs,volts,active,meta):
    rows = []
    for name in db.names("pilot/"):
        d,f = db.get(name)
        if "mode" not in d or not f:
            continue
        mode = d["mode"]
        profile = extract_profile(db,scan_docs,f"pilot/{key(mode)}/noise16",volts)
        if profile is None:
            continue
        average,sem,_ = profile.aggregate()
        candidates = [0]
        if np.isfinite(f["center"]).any():
            candidates.append(int(np.nanargmin(abs(f["center"]-d["typical_center"]))))
        candidates.extend(np.flatnonzero(~np.isfinite(f["center"]))[:1])
        for j in sorted(set(candidates)):
            for k,g in enumerate(profile.codes):
                rows.append(dict(source=meta["source"],comparator=mode[0],bias_code=mode[1],
                       column=active[j,0], row=active[j,1],global_code=int(g),
                       voltage_mv=profile.voltage[k],mean_count=average[k,j],sem_count=sem[k,j]))
    return rows


def build_exports(path,db,refs,pending):
    full, light = path/"analysis_for_chat.zip",path/"analysis_overview.zip"
    all_files = {}
    keep = ("metadata","features","maps","metrics","scurves","timing","diagnostics","figures")
    for group in keep:
        for local in sorted((path/group).rglob("*")):
            if local.is_file() and local.suffix != ".tmp" and not local.name.endswith(".tmp.npz"):
                all_files[local.relative_to(path).as_posix()]=local
    with tempfile.TemporaryDirectory(prefix="export_",dir=path) as temp:
        temp = Path(temp)
        db.copy_database(temp/"campaign.sqlite")
        raw = {"raw/campaign.sqlite":temp/"campaign.sqlite"}
        for file,entry in refs:
            raw[f"raw/refs/{entry['path']}"] = file
        for j,(file,entry) in enumerate(pending):
            with Store(file,read_only=True) as pending_db:
                target = temp/f"partial_{j}.sqlite"
                pending_db.copy_database(target)
                raw[f"raw/refs/{entry['path']}"] = target
        for destination, tables in ((full,{**all_files,**raw}),
                                    (light,{k:v for k,v in all_files.items() if not k.endswith(".npz")})):
            records = []
            tmp = destination.with_suffix(".tmp.zip")
            with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
                for name, file in tables.items():
                    z.write(file,name)
                    records.append((name,sha256(file),file.stat().st_size))
                payload = "path,sha256,bytes\n"+"\n".join(f"{n},{s},{b}" for n,s,b in records)+"\n"
                z.writestr("manifests/files.csv",payload)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None:
                    raise RuntimeError(f"Ошибка проверки архива {destination}")
            tmp.replace(destination)
