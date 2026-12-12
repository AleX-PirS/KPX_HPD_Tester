"""Measure both sides of the PWM response over complete transition intervals."""

from collections import Counter
from time import perf_counter

import numpy as np

from .observations import FrameLedger, Origin


# One field per side. The two sides of one PWM scan are not two commanded
# REF polarities.
SIDE_FIELDS=("v10_mv","v50_mv","v90_mv","width_mv","plateau","sample_count",
             "g_zero","g_plateau","complete")

(SEARCH,FIRST_ZERO,FIRST_TRANSITION,FIRST_PLATEAU,CENTRAL,SECOND_PLATEAU,SECOND_TRANSITION,
 FINAL_ZERO,QUALITY_CHECK,COMPLETE,NEEDS_EXTENSION,INCOMPLETE,ANOMALOUS) = range(13)
SIGNAL_STATES=("search","first_zero","first_transition","first_plateau","central_noise",
               "second_plateau","second_transition","final_zero","quality_check","complete",
               "needs_extension","incomplete","anomalous")


def dense_layout(codes, coarse, signal, pad, individual):
    overall=np.asarray(codes)
    bounds=np.zeros((signal.shape[1],2),dtype=int)
    for i,c in enumerate(signal.T):
        good=np.isfinite(c)&(c>0)
        if not good.any() or not individual:
            bounds[i]=(overall.min(),overall.max())
        else:
            measured=coarse[good]
            bounds[i]=(max(overall.min(),measured.min()-pad),min(overall.max(),measured.max()+pad))
    return bounds


def side_features(codes, voltage, count, center, polarity, repeat_count=None):
    """Use adjacent measured codes and discrete zero/plateau evidence."""
    records=dict.fromkeys(SIDE_FIELDS,np.nan)
    records["complete"]=0.
    use=np.flatnonzero(np.isfinite(count)&np.isfinite(voltage)&((voltage-center)*polarity>0))
    if len(use)<8:
        return records
    order=use[np.argsort(-polarity*voltage[use],kind="stable")]
    g,v,y=codes[order],voltage[order],count[order]
    records["sample_count"]=float(len(y))
    nz=np.flatnonzero(y>0)
    if not len(nz) or nz[0]<2 or not (y[:nz[0]]==0).all():
        return records
    zero=int(nz[0])-1
    # Prefer the highest sustained plateau. Isolated central noise maxima
    # and incomplete flanks cannot determine normalization.
    triples=np.lib.stride_tricks.sliding_window_view(y,3)
    med=np.median(triples,axis=1)
    stable=(med>0)&(np.ptp(triples,axis=1)<=np.maximum(2.,.08*med))
    stable[:nz[0]]=False
    if not stable.any():
        return records
    highest=float(med[stable].max())
    plateau=int(np.flatnonzero(stable & (med>=.90*highest))[0])
    stop=plateau+2
    # Voltage order defines the estimator. Coverage is checked separately
    # in DAC code order so local reversals of the LUT cannot make a
    # physically measured step of one appear sparse.
    low,high=int(g[zero:stop+1].min()),int(g[zero:stop+1].max())
    span=(codes>=low)&(codes<=high)
    if span.sum()!=high-low+1 or not np.isfinite(count[span]).all():
        return records
    if repeat_count is not None and np.any(repeat_count[span]<2):
        return records
    level=float(med[plateau])
    records.update(plateau=level,g_zero=float(g[zero]),g_plateau=float(g[plateau]))
    crossings=[]
    for f in (.1,.5,.9):
        target=f*level
        a=np.flatnonzero((y[zero:stop]<target)&(y[zero+1:stop+1]>=target))
        b=np.flatnonzero((y[zero:stop]>=target)&(y[zero+1:stop+1]<target))
        if len(a)!=1 or len(b)!=0:
            crossings.append(np.nan)
            continue
        j=zero+int(a[0])
        crossings.append(float(v[j]+(v[j+1]-v[j])*(target-y[j])/(y[j+1]-y[j])))
    if np.isfinite(crossings).all():
        records.update(v10_mv=crossings[0],v50_mv=crossings[1],v90_mv=crossings[2],
                       width_mv=abs(crossings[2]-crossings[0]),complete=1.)
    return records


def characterize(profile, center):
    mean,_,repeat_count=profile.aggregate()
    codes,voltage=profile.codes,profile.voltage
    n=mean.shape[1]
    result={k:np.full((2,n),np.nan) for k in SIDE_FIELDS}
    for i in range(n):
        for j,side in enumerate((-1,1)):
            for k,val in side_features(codes,voltage,mean[:,i],center[i],side,repeat_count[:,i]).items():
                result[k][j,i]=val
    central=np.zeros(n,bool)
    asymmetry=np.full(n,np.nan)
    noise_max=np.full(n,np.nan)
    for i in range(n):
        if not (result["complete"][:,i]==1).all():
            continue
        low,high=sorted(result["g_plateau"][:,i].astype(int))
        span=(codes>=low)&(codes<=high)
        if span.sum()!=high-low+1 or not (repeat_count[span,i]>=2).all():
            continue
        if not (np.nanmin(voltage[span])<=center[i]<=np.nanmax(voltage[span])):
            continue
        central[i]=True
        a,b=abs(result["v50_mv"][:,i]-center[i])
        if a+b:
            asymmetry[i]=(b-a)/(a+b)
        noise_max[i]=np.max(mean[span,i])
    result.update(central_complete=central,asymmetry=asymmetry,central_signal_max=noise_max)
    return result


class AdaptiveScurveScanner:
    def __init__(self, scanner):
        self.scanner=scanner

    def acquire(self,name,mode,trim,pixels,amplitude,center,nominal,*,noise_amplitude=None,noise_width=None):
        from .scans import profile_buffer, set_sample

        sc=self.scanner
        pixels=tuple(pixels)
        n=len(pixels)
        codes=tuple(reversed(sc.limits.globals))
        volt=np.asarray(sc.prepared["voltage"][mode[0]])
        coarse=tuple(dict.fromkeys((*codes[::sc.settings.scurve_search_step],codes[-1])))
        common=dict(amplitude=amplitude,tile=pixels)
        search=FrameLedger(sc,name+"/search",mode,trim,coarse,pixels,
                           role="signal_search",repeats=1,signal=True,policy="fixed",**common)
        fine=FrameLedger(sc,name+"/sig",mode,trim,codes,pixels,role="signal_fine",
                         signal=True,policy="fixed",**common)
        profile=profile_buffer(fine.doc,volt)
        position={g:i for i,g in enumerate(codes)}
        idx=np.arange(n,dtype=int)
        last=perf_counter()
        state=np.full(n,SEARCH,np.uint8)
        center=np.asarray(center,dtype=float)
        usable_center=np.isfinite(center)
        center=np.where(usable_center,center,float(nominal))
        active_counts=[n]
        fine_done=[0]
        fitted={}
        pending={}
        pool=sc.backend if hasattr(sc.backend,"work") else None

        def place(end, observed):
            for key,vals in observed.items():
                if key not in fitted:
                    fitted[key]=np.empty((*vals.shape[:-1],n),dtype=vals.dtype)
                fitted[key][...,end]=vals
            ready=(observed["complete"]==1).all(0)&observed["central_complete"]
            state[end]=np.where(ready,QUALITY_CHECK,NEEDS_EXTENSION)

        def results(wait=False):
            for key,end in tuple(pending.items()):
                if wait or pool.pending[key].done():
                    place(end,pool.collect(key))
                    del pending[key]

        def progress(ledger,g,i,total,phase,force=False):
            nonlocal last
            now=perf_counter()
            if now-last<sc.limits.report_interval_s and not force:
                return
            last=now
            metrics=dict(states=dict(Counter(SIGNAL_STATES[k] for k in state)),group=n,
                         examined=n if i else 0,left=0 if phase=="finished" else int((state!=COMPLETE).sum()),
                         read_slots=active_counts[0],
                         frames=ledger.actual_frames,readouts=ledger.actual_reads,
                         skipped_readouts=max(0,fine_done[0]*2*n-fine.actual_reads) if phase=="detail" else 0,
                         skipped_shots=0,stage=phase,workers_busy=len(pending),save_queue=0,
                         hardware_s=getattr(pool,"hardware_s",None),
                         float_wait_s=getattr(pool,"compute_wait_s",None))
            meta=dict(mode=mode,kernel="v04",role="signal",pixel_indices=ledger.doc["pixel_indices"],
                      phase=phase,code=g,diagnostics=metrics)
            sc.store.put(f"adaptive_state/{ledger.name}",meta,state=state)
            if sc.progress:
                sc.progress(ledger.name,mode,g,1,i,total,0.,store=sc.store,
                            scan=dict(ledger.doc,adaptive_progress=metrics),frame_s=None)

        for i,g in enumerate(coarse):
            frame=search.read(g,0,idx,reason="coarse_full_range")
            if frame is not None:
                set_sample(profile,position[g],0,frame)
            else:
                profile.origin[position[g],0]=Origin.INVALID
            progress(search,g,i+1,len(coarse),"search")
        coarse_y=profile.counts[[position[g] for g in coarse],0]
        bounds=dense_layout(codes,np.asarray(coarse),coarse_y,2*sc.settings.scurve_search_step,
                            sc.settings.scurve_individual_pixel_completion)
        physical=volt[list(codes)]
        center_g=np.array([codes[np.nanargmin(abs(physical-v))] for v in center])
        fitted_width=np.full(n,np.nan) if noise_width is None else np.asarray(noise_width,float)
        center_band=np.where(np.isfinite(fitted_width),np.clip(2*fitted_width,1.,8.),2.)
        coverage_ends=np.zeros(n,bool)

        def measure_details(ledger, targets, width, phase):
            # Sweep one code at a time through the union of each pixel's
            # measured interval. Both interleaved repetitions use one mask
            # for the entire shutter and an independent physical attempt.
            for i,g in enumerate(codes):
                results()
                row=position[g]
                if phase=="detail" and coverage_ends.all():
                    break
                inside=idx[targets&(g>=width[:,0])&(g<=width[:,1])]
                active_counts[0]=len(inside)
                if not inside.size:
                    continue
                any_issued=False
                for r in (0,1):
                    absent=inside[~np.isin(profile.origin[row,r,inside],(Origin.MEASURED,Origin.MEASURED_ZERO))]
                    if not absent.size:
                        continue
                    frame=ledger.read(g,r,absent,reason=phase)
                    any_issued=True
                    if frame is not None:
                        set_sample(profile,row,r,frame)
                    else:
                        profile.origin[row,r,absent]=Origin.INVALID
                v=profile.counts[row,0,inside]
                first=g>=center_g[inside]
                plateau=v>=.8*sc.prepared["nominal_n"]
                loc=np.where(first,np.where(v==0,FIRST_ZERO,np.where(plateau,FIRST_PLATEAU,FIRST_TRANSITION)),
                             np.where(v==0,FINAL_ZERO,np.where(plateau,SECOND_PLATEAU,SECOND_TRANSITION)))
                loc[abs(volt[g]-center[inside])<=center_band[inside]]=CENTRAL
                state[inside]=loc
                end=inside[width[inside,0]==g]
                if end.size and phase=="detail":
                    subset=ProfileView(profile,end)
                    key=(name,"sig",g)
                    if pool and pool.work(key,characterize,subset,center[end]):
                        pending[key]=end
                    else:
                        place(end,characterize(subset,center[end]))
                    coverage_ends[end]=True
                fine_done[0]+=int(any_issued)
                progress(ledger,g,i+1,len(codes),phase)

        measure_details(fine,np.ones(n,bool),bounds,"detail")
        results(wait=True)
        # A reduced emulator grid can lack a candidate endpoint.
        open_slots=np.flatnonzero(~coverage_ends)
        if open_slots.size:
            place(open_slots,characterize(ProfileView(profile,open_slots),center[open_slots]))
        info=fitted
        incomplete=~((info["complete"]==1).all(axis=0)&info["central_complete"])
        extension=None
        if incomplete.any() and np.any((bounds[incomplete,0]>codes[-1])|(bounds[incomplete,1]<codes[0])):
            state[incomplete]=NEEDS_EXTENSION
            extension=FrameLedger(sc,name+"/sig_extension",mode,trim,codes,pixels,role="signal_extension",
                                  signal=True,policy="fixed",**common)
            # One bounded extension pass. The original profiles remain and
            # only still-missing observations are requested.
            all_codes=np.tile((codes[-1],codes[0]),(n,1))
            measure_details(extension,incomplete,all_codes,"extension")
            targets=np.flatnonzero(incomplete)
            place(targets,characterize(ProfileView(profile,targets),center[targets]))
        state[:]=QUALITY_CHECK

        measured=np.isfinite(profile.counts).any(1)
        bg=np.zeros((len(codes),n),bool)
        for j in range(n):
            if not sc.settings.scurve_adaptive_background:
                bg[:,j]=measured[:,j]
                continue
            # No value is copied from the pre-injection noise scan. Its
            # effective center is used only to choose comparison points.
            valid=np.flatnonzero(measured[:,j]&np.isfinite(volt[list(codes)]))
            if not len(valid):
                continue
            span=center_band[j]
            levels=np.r_[center[j]+np.array([-span,0.,span]),info["v50_mv"][:,j],
                         info["v10_mv"][:,j],info["v90_mv"][:,j]]
            axis=profile.voltage[valid]
            for v in levels[np.isfinite(levels)]:
                bg[valid[np.argmin(abs(axis-v))],j]=True
            for g in np.r_[info["g_zero"][:,j],info["g_plateau"][:,j]]:
                if np.isfinite(g):
                    bg[position[int(g)],j]=True
            for side in range(2):
                plateau=info["g_plateau"][side,j]
                if np.isfinite(plateau):
                    g=int(plateau)+(1 if center_g[j]>plateau else -1)*3
                    if g in position and measured[position[g],j]:
                        bg[position[g],j]=True

        background=FrameLedger(sc,name+"/bg_sparse",mode,trim,codes,pixels,role="signal_background",
                               policy="adaptive_nonzero",**common)
        observed_bg=profile_buffer(background.doc,volt)
        for row,g in enumerate(codes):
            slots=np.flatnonzero(bg[row])
            if not slots.size:
                continue
            first=background.read(g,0,slots,reason="direct_background_control")
            if first is not None:
                set_sample(observed_bg,row,0,first)
            if first is None or first.details["reference_frame_status"]!="zero":
                second=background.read(g,1,slots,reason="background_repeat_positive_or_invalid")
                if second is not None:
                    set_sample(observed_bg,row,1,second)
            active_counts[0]=len(slots)
            progress(background,g,row+1,len(codes),"background")
        b,_,_=observed_bg.aggregate()
        bg_valid=(~bg|np.isfinite(b)).all(0)&bg.any(0)
        high_bg=np.zeros(n,bool)
        for j in range(n):
            for side in range(2):
                borders=info["g_zero"][side,j],info["g_plateau"][side,j]
                if all(np.isfinite(borders)):
                    lo,hi=sorted(borders)
                    near=(profile.codes>=lo)&(profile.codes<=hi)
                    high_bg[j] |= np.any(b[near,j] >= .01*sc.prepared["nominal_n"])
        accepted=(info["complete"]==1).all(0)&info["central_complete"]&usable_center&bg_valid&~high_bg
        state[:]=np.where(accepted,COMPLETE,INCOMPLETE)
        state[profile.saturated.any(axis=(0,1))|high_bg]=ANOMALOUS
        accepted &= state==COMPLETE
        info.update(profile_complete=accepted,background_measured=np.isfinite(b).sum(0),
                    background_requested=bg.sum(0),background_valid=bg_valid,
                    background_high_at_transition=high_bg,noise_center=center,
                    noise_center_measured=usable_center,
                    noise_amplitude=np.full(n,np.nan) if noise_amplitude is None else noise_amplitude,
                    real_signal_points=np.isfinite(profile.counts).sum(axis=(0,1)),
                    signal_state=state)
        totals=dict(signal_frames=search.actual_frames+fine.actual_frames+(extension.actual_frames if extension else 0),
                    signal_reads=search.actual_reads+fine.actual_reads+(extension.actual_reads if extension else 0),
                    background_frames=background.actual_frames,background_reads=background.actual_reads,
                    completed=int(accepted.sum()),n_pixels=n,search_points=len(coarse),
                    refined_points=fine_done[0])
        sc.store.put(f"scurve_state/{name}",dict(mode=mode,pixel_indices=fine.doc["pixel_indices"],
                     estimator="measured-sides-v04",scope="two_sides_one_PWM",
                     background_use="same_configuration_controls_signal_reported_without_subtraction",
                     background_policy="sparse" if sc.settings.scurve_adaptive_background else "dense",
                     amplitude=amplitude,totals=totals,phase=list(pixels)),**info)
        progress(fine,codes[-1],len(codes),len(codes),"finished",True)
        return profile,info


def ProfileView(profile,columns=slice(None)):
    """Fresh aggregation cache while the builder still inserts observations."""
    from .scans import Profile
    return Profile(profile.codes,profile.voltage,profile.counts[:,:,columns],profile.saturated[:,:,columns])
