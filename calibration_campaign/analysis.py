"""Offline summaries. The analyzer never creates a stand connection."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd

from .scans import FEATURES, FIT_OK, STATUS_LABELS, load_profile, noise_features
from .settings import THRESHOLD_ESTIMATOR, TOLERANCES, V04_NOISE_ESTIMATOR
from .storage import Store, read_json, sha256, write_json

def with_bias_label(table):
    if "bias_code" in table:
        table.insert(list(table.columns).index("bias_code")+1,"bias_nominal_na",table["bias_code"])
    return table


def csv(path, data, columns=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    with_bias_label(pd.DataFrame(data, columns=columns)).to_csv(temp,index=False,float_format="%.11g")
    temp.replace(path)


class CsvBatches:
    def __init__(self, path):
        self.path = path
        self.empty = True

    def append(self, data):
        table = with_bias_label(pd.DataFrame(data))
        if not table.empty:
            table.to_csv(self.path, mode="a", index=False, header=self.empty, float_format="%.11g")
            self.empty = False

    def publish(self, target):
        if self.empty:
            csv(target, [])
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            self.path.replace(target)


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


def reference_features(path, root, db, volts, dst, recompute=False):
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
        active_protocol=entry["compatibility"].get("reference_protocol",{})
        estimator=active_protocol.get("estimator",THRESHOLD_ESTIMATOR)
        signature = hashlib.sha256((entry["sha256"]+estimator).encode()).hexdigest()
        if target.is_file() and not recompute:
            with np.load(target,allow_pickle=False) as read:
                if str(read["signature"]) == signature:
                    fields = {k: read[k] for k in FEATURES}
                else:
                    fields = None
        else:
            fields = None
        if fields is None:
            fields = {f:np.full(shape,np.nan) for f in FEATURES}
            with Store(ref,read_only=True,frozen=True) as store:
                docs = dict(store.scan_docs())
                for scan,doc in docs.items():
                    if not scan.startswith("full/"):
                        continue
                    trim = int(scan.split("/")[-1])
                    p = load_profile(store,scan,doc,volts[comp])
                    extension = f"anchor/{trim:02d}"
                    if extension in docs:
                        p = p.combine(load_profile(store,extension,docs[extension],volts[comp]))
                    f=noise_features(p)
                    for k in FEATURES:
                        fields[k][:,trim]=f[k]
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
    names = [path] if path in scan_docs else [name for name in (path+"/base",path+"/fine") if name in scan_docs]
    out = None
    for name in names:
        doc = scan_docs[name]
        profile = load_profile(db,name,doc,volts[doc["mode"][0]])
        out = profile if out is None else out.combine(profile)
    return out


def operation_rows(db, phase_prefix=None, resource=None):
    docs = dict(db.scan_docs())
    row = {}
    v04=any(d.get("measurement_kernel")=="v04" for d in docs.values())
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
        if v04:
            bucket["partial_exposures"]=bucket.get("partial_exposures",0)+int(status=="partial")
        if resource is not None:
            data = resource.setdefault((phase,mode,source),dict(attempts=0, uncertain_attempts=0,
                attempts_with_transport=0, sent=0, wire_responses=0, uncertain_commands=0,
                adapter_recovery_count=0, logical_operations=Counter()))
            data["attempts"] += 1
            data["uncertain_attempts"] += int(status not in ("complete","partial"))
            transport = details.get("transport")
            if transport is not None:
                data["attempts_with_transport"] += 1
                data["sent"] += transport.get("sent",0)
                data["wire_responses"] += transport.get("responses",0)
                data["uncertain_commands"] += transport.get("uncertain",0)
            data["adapter_recovery_count"] += len(details.get("adapter_recovery_events",[]))
            for label in ("threshold_write","trim_map_commit","injection_map_commit",
                          "ref_write_pair","window_configuration","mode_initialization"):
                known = details if status in ("complete","partial") else details.get("known_operations",{})
                if label in known:
                    data["logical_operations"][label] += known[label]
        if status not in ("complete","partial"):
            bucket["failed_unknown"] += 1
            bucket["unknown_action_costs"] += 1
            lost = details.get("adapter_lost_shot") or {}
            bucket["native_attempts_known"] += lost.get("upo_acquisition_attempt_count",0)
            bucket["pixel_reads"] += lost.get("get_pixel_requests",0)
        else:
            bucket["successful_exposures"] += int(status=="complete")
            bucket["simulated_group_exposures"] += details.get("simulated_group_exposures",0)
            for dst,src in (("native_attempts_known","upo_acquisition_attempt_count"),
                            ("threshold_writes","threshold_write"),("trim_map_commits","trim_map_commit"),
                            ("injection_map_commits","injection_map_commit"),("ref_write_pairs","ref_write_pair"),
                            ("window_configurations","window_configuration"),
                            ("mode_initializations","mode_initialization"),("pixel_reads","get_pixel_requests"),
                            ("accepted_readouts","n_valid")):
                bucket[dst] += details.get(src,0) if dst!="accepted_readouts" or status=="complete" else 0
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


def common_support_rows(predictions, source):
    rows = []
    for (mode,scope,budget), group in predictions.items():
        support = np.logical_and.reduce([np.isfinite(g) for g in group.values()])
        for method,error in group.items():
            rows.append(dict(comparator=mode[0],bias_code=mode[1],method=method,
                             trajectory=scope,source=source,budget=budget,
                             criterion="common_unqueried",n=int(support.sum()),
                             rmse_mv=rmse(error[support])))
    return rows


def analyze(path, root, settings, update=False, *, destination=None, profiler=None):
    """Regenerate tables from raw scans and trajectories, without changing acquisition state."""
    path,root = Path(path),Path(root)
    origin = path
    recompute = update or getattr(settings,"recompute_profiles",False)
    path = Path(destination) if destination is not None else origin
    path.mkdir(parents=True, exist_ok=True)
    meta = read_json(origin/"metadata"/"campaign.json")
    voltage_doc = read_json(origin/"metadata"/"voltages.json")
    if meta is None or voltage_doc is None:
        raise FileNotFoundError("Нет метаданных исходной кампании")
    if not (origin/"raw"/"campaign.sqlite").is_file():
        raise FileNotFoundError("В выбранной кампании еще нет измерительных блоков")
    volts = {k:np.asarray(v["mv"],dtype=float) for k,v in voltage_doc.items()}
    active = np.array(meta["active_pixels"])
    all_px = active
    phys = np.arange(len(active))
    n = len(all_px)
    src = meta["source"]
    metrics, individual, maps, comparisons, reconstruction, characteristics = [],[],[],[],[],[]
    costs, predictions, diagnostics, rates = [],[],[],[]
    references, phase_costs, profiles = [],[],[]
    rows_by_mode = {}
    measured_resources = {}
    stat_reserve = []
    raw_sql = origin/"raw"/"campaign.sqlite"

    with tempfile.TemporaryDirectory(prefix="analysis_", dir=path) as spool, \
            Store(raw_sql,read_only=True,frozen=destination is not None) as db:
        traces = CsvBatches(Path(spool)/"traces")
        weights = CsvBatches(Path(spool)/"weights")
        steps = CsvBatches(Path(spool)/"neighbor_steps")
        oracle,refs = reference_features(origin,root,db,volts,path,recompute)
        scan_docs = collect_scans(db)
        count_actual=Counter()
        adaptive_count_scans={name:tuple(doc["mode"]) for name,doc in scan_docs.items() if doc.get("role")=="counts"}
        if adaptive_count_scans:
            for name,g,r,status,*_ in db.attempt_rows():
                if name in adaptive_count_scans and status in ("complete","partial"):
                    count_actual[adaptive_count_scans[name],g]+=1
        costs.extend(operation_rows(db, resource=measured_resources))
        for ref,entry in refs:
            if entry["origin_campaign"] == meta["id"]:
                with Store(ref,read_only=True,frozen=True) as saved:
                    costs.extend(operation_rows(saved,"full",measured_resources))
            references.append(dict(entry,reused=entry["origin_campaign"]!=meta["id"]))
        archived_pending = []
        completed_path = {r["path"] for r in references}
        for item in db.names("pending/"):
            entry = db.get(item)[0]
            if entry["path"] not in completed_path:
                partial = reference_path(origin,root,entry)
                if partial.is_file():
                    with Store(partial,read_only=True,frozen=destination is not None) as raw:
                        costs.extend(operation_rows(raw,"full_partial",measured_resources))
                    archived_pending.append((partial,entry))
        for name in db.names("count_ranking/"):
            d,_ = db.get(name)
            for row in d["rows"]:
                profiles.append(dict(row,comparator=d["mode"][0],bias_code=d["mode"][1],
                                     chosen=row["global_code"]==d["chosen"],source=src))
        for prefix in ("pilot/","coordinate/","selected_current/","skip/","count_flags/","fast_done/","shared_anchor/"):
            for name in db.names(prefix):
                d,_ = db.get(name)
                diagnostics.append(dict(record=name, metadata=json.dumps(d,ensure_ascii=False,sort_keys=True)))
        verify, completed_controls = {}, {}
        for name in db.names("map/"):
            md,a = db.get(name)
            mode = tuple(md["mode"])
            method = md["method"]
            source = dict(comparator=mode[0],bias_code=mode[1],method=method,source=src,calibration_origin=md.get("calibration_origin","legacy_or_live"))
            chosen = a["codes"]
            if method == "count_stat_reserve":
                stat_reserve.append(dict(comparator=mode[0],bias_code=mode[1],
                                         effective_queries=md.get("effective_queries")))
            path_alias = db.get(f"verify_map/{key(mode)}/{method}")
            fit = {k:np.full(len(active),np.nan) for k in FEATURES}
            control_complete = False
            if path_alias:
                prefix = path_alias[0]["ref"]
                if prefix not in completed_controls:
                    completed_controls[prefix] = db.has_item(prefix)
                control_complete = completed_controls[prefix]
                if prefix not in verify:
                    saved = db.get(prefix) if control_complete and not recompute else None
                    if saved and saved[0].get("threshold_estimator") in (THRESHOLD_ESTIMATOR,V04_NOISE_ESTIMATOR):
                        names=(prefix,) if prefix in scan_docs else (prefix+"/base",prefix+"/fine")
                        plans = [(name, db.frame_count(name)) for name in names
                                 if name in scan_docs]
                        if saved[0].get("frames") == [list(pair) for pair in plans]:
                            verify[prefix] = saved[1]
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
                         control_complete=control_complete)
                        for j,p in enumerate(active))

            y = np.where(chosen>=0,fit["center"],np.nan)
            for j,p in enumerate(active):
                individual.append(dict(source,column=int(p[0]),row=int(p[1]),
                    selected_num=int(chosen[j]),installed_num=int(a["installed"][j]),
                    target_mv=md["target"],nominal_mv=md["nominal"],in_evaluation=bool(allow[j]),
                    accepted_mv=float(y[j]),status_label=STATUS_LABELS.get(fit["status"][j],"not_observed"),
                    **{(f if f in ("points","usable_points","repeats","status","saturated","r2","asymmetry")
                       else f+"_mv" if f in ("center","width","uncertainty") else f+"_counts"):
                           fit[f][j] for f in FEATURES}))
            rows_by_mode.setdefault(mode,{})[method]=(md,chosen,y)
            for name_goal,target in (("nominal",md["nominal"]),("own",md["target"])):
                selected_scope = chosen[allow]
                if population == 0:
                    continue
                d = dict(source,goal=name_goal,target_mv=target,evaluation="independent_control",
                         control_acquired=path_alias is not None,
                         control_complete=control_complete)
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
            count_frames=(count_pts*len(meta["limits"]["trims"])*meta["config"]["fast_repeats"] if count_pts else None)
            if count_pts and mode in adaptive_count_scans.values():
                count_frames=sum(count_actual[mode,g] for g in md["global_grid"])
            phase_costs.append(dict(source,scope="standalone_protocol",count_global_points=count_pts,
                shared_aggregates=len(active)*len(meta["limits"]["trims"])*count_pts if count_pts else None,
                count_group_exposures=count_frames,
                effective_queries=md.get("effective_queries"),preparation=md.get("preparation"),
                control_scan=path_alias[0]["ref"] if path_alias else None))
        trace_targets = {}
        prediction_sets = {}
        common_reconstruction = []
        previous_mode = None
        for name in db.names("trace/"):
            md,a = db.get(name)
            mode = tuple(md["mode"])
            if "status" not in md:
                continue
            if mode != previous_mode:
                common_reconstruction.extend(common_support_rows(prediction_sets,src))
                prediction_sets.clear()
                previous_mode = mode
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
                predictions.append(dict(source,budget=b,target_mv=target, file=f"features/trace_{key(mode)}_{src_status}_{md['method']}.npz"))
                if j == len(md["budgets"])-1:
                    pixel, step = np.nonzero(paid[:,:b]>=0)
                    traces.append(dict(source,column=active[pixel,0],row=active[pixel,1],
                        action=step+1,num=paid[pixel,step],target_mv=target,fit_mv=y[pixel,step],
                        sigma_mv=a["width"][pixel,step],u_mv=a["uncertainty"][pixel,step],
                        status=a["status"][pixel,step],points=a["points"][pixel,step],
                        repeats=a["repeats"][pixel,step],reason=np.asarray(md["reason_by_round"])[step],
                        stop_reason=a["stop_reason"][pixel],
                        first_hit=np.where(first_hit[pixel]==100,np.nan,first_hit[pixel])))
                weights.append(dict(source,budget=b,column=active[:,0],row=active[:,1],
                                    **{f"posterior_b{k}_mv":a["beta"][j,:,k] for k in range(6)}))
            nominal_name = path/"features"/f"trace_{key(mode)}_{src_status}_{md['method']}.npz"
            nominal_name.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(nominal_name,**a)
            phase_costs.append(dict(source,scope="threshold_trajectory",
                effective_queries=int((paid>=0).sum()),compute_cpu_seconds=md["compute_s"],
                simulated_group_exposures=md.get("simulated_exposures"),virtual_requests=md.get("virtual_requests"),trajectory_wall_s=md.get("trajectory_wall_s"),
                failed_queries=int(np.sum((paid>=0)&~np.isfinite(y)))))
        reconstruction.extend(common_reconstruction)
        reconstruction.extend(common_support_rows(prediction_sets,src))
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
            changes = np.diff(a,axis=1).T
            valid = np.isfinite(a[:,:-1]) & np.isfinite(a[:,1:])
            code,pixel = np.nonzero(valid.T)
            steps.append(dict(comparator=mode[0],bias_code=mode[1],column=active[pixel,0],
                              row=active[pixel,1],num=code,step_mv=changes[code,pixel]))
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
            "features/num_characteristics.csv":characteristics,"features/neighbor_steps.csv":steps,
            "features/noise_profile_examples.csv":noise_rows,"features/forecasts_index.csv":predictions,
            "features/effective_weights.csv":weights,"features/reconstruction.csv":reconstruction,
            "maps/trim_maps.csv":maps,"scurves/parameters.csv":signal_rows,"scurves/gain.csv":gain,
            "scurves/profile_examples.csv":signal_meta,"timing/operation_totals.csv":costs,
            "timing/standalone_costs.csv":phase_costs,"timing/trajectory_actions.csv":traces,
            "diagnostics/maj_targets.csv":profiles,"diagnostics/decisions.csv":diagnostics}
        collect_v04(db,refs,active,volts,Path(spool),tables,settings)
        if meta.get("software_version") in ("v8.0","v8.1","v8.2","v8.3","v9.0","v10.0","v10.1","v10.2","v10.3","v10.4","v10.5") and oracle:
            from .v8_joint import analyze_joint
            tables.update(analyze_joint(oracle,active,tolerance=2.))
        from .analysis_v9 import analyze_v9
        tables.update(analyze_v9(db,meta,oracle,active,individual,signal_rows))
        figure_tables = {}
        for filename, rows in tables.items():
            if isinstance(rows, CsvBatches):
                rows.publish(path/filename)
                figure_tables[filename] = path/filename
            else:
                csv(path/filename,rows)
                figure_tables[filename] = rows
        write_json(path/"metadata"/"analysis_summary.json",
            dict(source=src,acquisition_status=meta["acquisition_status"], references=references,
                 open_references=[r for _,r in archived_pending],n_modes=len(rows_by_mode),
                 files=list(tables),first_hit="observed_prefix; 2 mV stopping tolerance",
                 approximate_current_labels=True))
        coverage = []
        for (stage,mode,source), entry in measured_resources.items():
            if not entry["attempts_with_transport"]:
                entry.update(sent=None,wire_responses=None,uncertain_commands=None)
            coverage.append(dict(stage=stage,comparator=mode[0],bias_code=mode[1],source=source,**entry))
        write_json(path/"timing"/"resource_coverage.json",dict(coverage=coverage,
            stat_reserve=stat_reserve,counts_are_observed_subset=True,
            timing_scope="attempts.seconds through encoding; sessions include commit when recorded"))
        if settings.generate_plots:
            from .figures import build_figures
            started = time.perf_counter()
            build_figures(path,meta,figure_tables)
            from .analysis_v9 import plot_v9
            plot_v9(path,figure_tables)
            if profiler:
                profiler.interval("figures",time.perf_counter()-started)
        if settings.export_analysis_archive:
            started = time.perf_counter()
            build_exports(path,db,refs,archived_pending,frozen=destination is not None)
            if profiler:
                profiler.interval("export",time.perf_counter()-started)
    return tables


def collect_signal(path,db,active,scan_docs,volts,src):
    rows, gains, examples = [],[],[]
    for name in db.names("signal/"):
        md,data = db.get(name)
        mode = tuple(md["mode"])
        prefix = dict(comparator=mode[0],bias_code=mode[1],map_key=name.split("/")[-1],source=src)
        verification = db.get(f"joint_verification/{key(mode)}/{prefix['map_key'][6:]}") if prefix["map_key"].startswith("joint-") else db.get(f"verification/{key(mode)}/{prefix['map_key']}")
        baseline = verification[1]["center"] if verification and "center" in verification[1] else np.full(len(active),np.nan)
        def ref_for(i):
            return dict(noise_center_mv=baseline[i],column=int(active[i,0]),row=int(active[i,1]))
        d = pd.DataFrame(data["results"],columns=["pixel","amplitude_index","side","v50_mv",
                          "width_10_90_mv","plateau_count","plateau_to_nominal","points","status_code"])
        for x in d.itertuples(index=False):
            i = int(x.pixel)
            v = md["pulses"][int(x.amplitude_index)]
            rows.append(dict(prefix,**x._asdict(),**ref_for(i),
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
            if md.get("scurve_protocol")=="v05":
                base=k.removesuffix("/sig")
                for tail,meaning in (("/search","coarse"),("/noise_probe","noise_probe"),
                                     ("/sig","detailed"),("/sig_extension","extension"),("/sig_quality_rescue","quality_rescue"),
                                     ("/bg_sparse","direct_background")):
                    sid=base+tail
                    if sid not in scan_docs:
                        continue
                    q=load_profile(db,sid,scan_docs[sid],volts[mode[0]]) if tail!="/sig" else sig
                    for j,r in np.argwhere(np.isfinite(q.counts[:,:,0])):
                        b=meaning=="direct_background"
                        examples.append(dict(prefix,amplitude_mv=md["pulses"][amp]["voltage_step_v"]*1000,
                            pixel=int(info["pixel_indices"][0]),**ref_for(int(info["pixel_indices"][0])),global_code=int(q.codes[j]),voltage_mv=q.voltage[j],
                            signal_count=np.nan if b else q.counts[j,r,0],
                            background_count=q.counts[j,r,0] if b else np.nan,
                            sample_role=meaning,repeat=int(r)))
                continue
            if md.get("measurement_kernel")=="v04":
                merged=sig.counts.copy()
                sat=sig.saturated.copy()
                for tail in ("/search","/sig_extension"):
                    sid=k.removesuffix("/sig")+tail
                    if sid not in scan_docs:
                        continue
                    extra=load_profile(db,sid,scan_docs[sid],volts[mode[0]])
                    for j,g in enumerate(extra.codes):
                        where=np.flatnonzero(sig.codes==g)[0]
                        v=extra.counts[j]
                        block=merged[where,:v.shape[0]]
                        block[:]=np.where(np.isfinite(v),v,block)
                        sat[where,:v.shape[0]] |= extra.saturated[j]
                from .scans import Profile
                m,_,_=Profile(sig.codes,sig.voltage,merged,sat).aggregate()
                bg_key=k.removesuffix("/sig")+"/bg_sparse"
                b,_,_=load_profile(db,bg_key,scan_docs[bg_key],volts[mode[0]]).aggregate()
                for g,v,y,z in zip(sig.codes,sig.voltage,m[:,0],b[:,0]):
                    if np.isfinite(y) or np.isfinite(z):
                        examples.append(dict(prefix,amplitude_mv=md["pulses"][amp]["voltage_step_v"]*1000,
                            pixel=int(info["pixel_indices"][0]),**ref_for(int(info["pixel_indices"][0])),global_code=g,voltage_mv=v,signal_count=y,
                            background_count=z,background_scope="direct_control"))
                continue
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
                                     pixel=int(info["pixel_indices"][0]),**ref_for(int(info["pixel_indices"][0])),global_code=g,voltage_mv=v,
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
                origin={}
                if profile.origin is not None:
                    from .observations import Origin
                    origin=dict(repeat0=Origin(profile.origin[k,0,j]).name.lower(),
                                repeat1=Origin(profile.origin[k,1,j]).name.lower())
                rows.append(dict(source=meta["source"],comparator=mode[0],bias_code=mode[1],
                       column=active[j,0], row=active[j,1],global_code=int(g),
                       voltage_mv=profile.voltage[k],noise_center_mv=f["center"][j],mean_count=average[k,j],sem_count=sem[k,j],**origin))
    return rows


def collect_v04(db,refs,active,volts,spool,tables,settings):
    from .adaptive_noise import DIAGNOSTICS, STATE_NAMES, estimator
    from .adaptive_scurve import SIDE_FIELDS, SIGNAL_STATES
    from .scurve_estimation import DETAIL_FIELDS

    def save_noise(source):
        for name in source.names("noise_state/"):
            md,a=source.get(name)
            px=active[md["pixel_indices"]]
            row=dict(comparator=md["mode"][0],bias_code=md["mode"][1],scan=name.removeprefix("noise_state/"),
                     column=px[:,0],row=px[:,1],estimation_method=md["estimator"],
                     state=np.asarray(STATE_NAMES)[a["state"]],g_first=a["first"],g_peak=a["peak"],
                     g_end=a["end"],readouts=a["reads"],skipped_readouts=a["skipped_reads"])
            noise.append(dict(row,**{k:a[k] for k in (*DIAGNOSTICS,"center","width") if k in a}))

    noise=CsvBatches(spool/"adaptive_noise")
    signal=CsvBatches(spool/"adaptive_signal")
    signal_v05=CsvBatches(spool/"three_stage_signal")
    plan_v05=CsvBatches(spool/"three_stage_plan")
    save_noise(db)
    if settings.new_estimator:
        secondary=CsvBatches(spool/"additional_estimator")

    def supplement(source):
        for name,doc in source.scan_docs():
            if doc.get("measurement_kernel")=="v04" or doc["amplitude"] is not None:
                continue
            if not name.startswith(("full/","anchor/","pilot/","verification/","current_pilot/")):
                continue
            comp,bias=doc["mode"]
            f=estimator(load_profile(source,name,doc,volts[comp]))
            px=active[doc["pixel_indices"]]
            secondary.append(dict(scan=name,comparator=comp,bias_code=bias,column=px[:,0],row=px[:,1],
                estimator="measured-lobe-v04-descriptive-existing-grid",**{k:f[k] for k in DIAGNOSTICS}))

    if settings.new_estimator:
        supplement(db)
    for path,entry in refs:
        if entry["compatibility"].get("reference_protocol",{}).get("revision")=="noise-v04" or settings.new_estimator:
            with Store(path,read_only=True,frozen=True) as ref:
                save_noise(ref)
                if settings.new_estimator:
                    supplement(ref)
    for name in db.names("scurve_state/"):
        md,a=db.get(name)
        px=active[md["pixel_indices"]]
        if md.get("scurve_protocol")=="v05":
            common=dict(scan=name.removeprefix("scurve_state/"),comparator=md["mode"][0],bias_code=md["mode"][1],
                        column=px[:,0],row=px[:,1],amplitude_index=md["amplitude"],
                        noise_prior_source=md.get("noise_prior_source"),background_policy=md["background_policy"])
            plan=dict(detail_mode=a["detail_mode"],plan_reason=a["plan_reason"],
                      initial_plan_reason=a["initial_plan_reason"],center_code=a["center_code"],
                      mandatory_codes=a["mandatory_codes"],probed_pixels=a["probed_pixels"])
            for j,label in enumerate(("z1","p1","p1_inner","z1_margin","z2","p2","p2_inner","z2_margin")):
                plan[label]=a["anchor_codes"][:,j]
            for j in range(3):
                plan[f"interval_{j+1}_lo"]=a["intervals"][:,j,0]
                plan[f"interval_{j+1}_hi"]=a["intervals"][:,j,1]
            plan_v05.append(dict(common,**plan))
            for j,side in enumerate((-1,1)):
                signal_v05.append(dict(common,side=side,
                    **{k:a[k][j] for k in (*SIDE_FIELDS,*DETAIL_FIELDS,"status","reason","method")},
                    plateau_to_nominal=a["plateau_to_nominal"][j] if "plateau_to_nominal" in a else
                        a["plateau"][j]/md.get("nominal_n",np.nan),
                    **{k:a[k] for k in ("physical_complete","profile_status","profile_complete","central_complete",
                        "asymmetry","noise_center","noise_center_measured","noise_width","noise_amplitude",
                        "background_measured","background_requested","background_valid","real_signal_points",
                        "additional_repeats","unstable_points","central_signal_max")},
                    **{k:a[k] for k in ("prior_noise_center","noise_center_source") if k in a}))
            continue
        for j,side in enumerate((-1,1)):
            signal.append(dict(scan=name.removeprefix("scurve_state/"),comparator=md["mode"][0],
                bias_code=md["mode"][1],column=px[:,0],row=px[:,1],side=side,amplitude_index=md["amplitude"],
                state=np.asarray(SIGNAL_STATES)[a["signal_state"]],background_policy=md["background_policy"],
                **{k:a[k][j] for k in SIDE_FIELDS},
                **{k:a[k] for k in ("asymmetry","central_complete","profile_complete","noise_center",
                   "background_measured","background_requested","background_valid","central_signal_max")}))
    if not noise.empty:
        tables["features/adaptive_noise_v04.csv"]=noise
    if not signal.empty:
        tables["scurves/adaptive_detail_v04.csv"]=signal
    if not signal_v05.empty:
        tables["scurves/detail_v05.csv"]=signal_v05
        tables["scurves/plan_v05.csv"]=plan_v05
    if settings.new_estimator:
        tables["features/additional_estimator_v04.csv"]=secondary


def build_exports(path,db,refs,pending,*,frozen=False,raw_compression=zipfile.ZIP_DEFLATED):
    full, light = path/"analysis_for_chat.zip",path/"analysis_overview.zip"
    all_files = {}
    keep = ("metadata","features","maps","metrics","scurves","timing","diagnostics","figures","joint","csa","analysis")
    for group in keep:
        for local in sorted((path/group).rglob("*")):
            if local.is_file() and local.suffix not in (".tmp",".lock") and local.name not in ("monitor.log",) and not local.name.endswith(".tmp.npz"):
                all_files[local.relative_to(path).as_posix()]=local
    with tempfile.TemporaryDirectory(prefix="export_",dir=path) as temp:
        temp = Path(temp)
        db.copy_database(temp/"campaign.sqlite")
        raw = {"raw/campaign.sqlite":temp/"campaign.sqlite"}
        for file,entry in refs:
            raw[f"raw/refs/{entry['path']}"] = file
        for j,(file,entry) in enumerate(pending):
            with Store(file,read_only=True,frozen=frozen) as pending_db:
                target = temp/f"partial_{j}.sqlite"
                pending_db.copy_database(target)
                raw[f"raw/refs/{entry['path']}"] = target
        verified = {f"raw/refs/{entry['path']}": entry["sha256"] for _,entry in refs}
        for destination, tables in ((full,{**all_files,**raw}),
                                    (light,{k:v for k,v in all_files.items() if not k.endswith(".npz")})):
            records = []
            tmp = destination.with_suffix(".tmp.zip")
            with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
                for name, file in tables.items():
                    digest = hashlib.sha256()
                    info = zipfile.ZipInfo.from_file(file,name)
                    info.compress_type = raw_compression if name.startswith("raw/") else zipfile.ZIP_DEFLATED
                    info._compresslevel = 3
                    expected_size = info.file_size
                    size = 0
                    with file.open("rb") as source, z.open(info,"w",force_zip64=True) as packed:
                        for chunk in iter(lambda:source.read(1024*1024),b""):
                            digest.update(chunk)
                            packed.write(chunk)
                            size += len(chunk)
                    checksum = digest.hexdigest()
                    if size != expected_size or (name in verified and checksum != verified[name]):
                        raise RuntimeError(f"Файл изменился при экспорте: {name}")
                    records.append((name,checksum,size))
                payload = "path,sha256,bytes\n"+"\n".join(f"{n},{s},{b}" for n,s,b in records)+"\n"
                z.writestr("manifests/files.csv",payload)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None:
                    raise RuntimeError(f"Ошибка проверки архива {destination}")
            tmp.replace(destination)
