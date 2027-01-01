"""Step-one noise acquisition with per-pixel completion on the actual voltage LUT."""

from collections import Counter, deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .observations import FrameLedger, Origin
from .reference import ReferencePlan


SEARCH,RISING,PEAK,FALLING,ZERO_CONFIRMATION,COMPLETE,NEEDS_EXTENSION,ANOMALOUS,NO_RESPONSE,INCOMPLETE,READ_ERROR,UNAVAILABLE = range(12)
STATE_NAMES=("search","rising","peak","falling","zero_confirmation","complete","needs_extension",
             "anomalous","no_response","incomplete_profile","read_error","unavailable")

DIAGNOSTICS=("peak_center","centroid_center","fit_center","fit_sigma","fit_amplitude","fit_r2",
             "profile_complete","fit_status","anomalous_profile","noise_response_detected",
             "measured_support","inferred_support","left_boundary","right_boundary")


@dataclass(frozen=True)
class StopRule:
    tail: int
    guard: float

    def contract(self):
        return dict(version="noise-v04.1",tail=self.tail,guard_mv=self.guard,
                    min_subpeak_points_per_side=1,min_leading_zero=1,
                    nonmonotone="remaining_calibrated_voltage_range",
                    inferred="main_grid_r0_after_confirmed_working_lobe")


def remaining_voltage(codes, voltage):
    values=np.asarray(voltage)[list(codes)]
    invalid=~np.isfinite(values)
    lower=np.minimum.accumulate(np.r_[np.where(invalid,-np.inf,values),np.inf][::-1])[::-1][1:]
    upper=np.maximum.accumulate(np.r_[np.where(invalid,np.inf,values),-np.inf][::-1])[::-1][1:]
    return lower,upper


class NoiseState:
    """Arrays are indexed by the original read group throughout a logical scan."""

    def __init__(self, n, rule, expected=None, prior_halfwidth=23.):
        self.rule=rule
        self.expected=np.full(n,np.nan) if expected is None else np.broadcast_to(np.asarray(expected,float),(n,)).copy()
        self.prior_halfwidth=prior_halfwidth
        self.state=np.full(n,SEARCH,np.uint8)
        self.finished=np.zeros(n,bool)
        self.response=np.zeros(n,bool)
        self.saturated=np.zeros(n,bool)
        self.anomalous=np.zeros(n,bool)
        self.error_n=np.zeros(n,np.int32)
        self.measured=np.zeros(n,np.int32)
        self.first=np.full(n,-1,np.int32)
        self.peak=np.full(n,-1,np.int32)
        self.end=np.full(n,-1,np.int32)
        self.left=np.full(n,-1,np.int32)
        self.right=np.full(n,-1,np.int32)
        self.peak_v=np.full(n,np.nan)
        self.max_count=np.zeros(n)
        self.min_v=np.full(n,np.inf)
        self.max_v=np.full(n,-np.inf)
        self.tail=np.zeros(n,np.int32)
        self.n_positive=np.zeros(n,np.int32)
        self.rise=np.zeros(n,np.int32)
        self.fall=np.zeros(n,np.int32)
        self.has_leading=np.zeros(n,bool)
        self.last_zero=np.full(n,-1,np.int32)
        self.gap=np.zeros(n,bool)
        self.pending_gap=np.zeros(n,bool)
        self.ignored=np.zeros(n,bool)
        self.last_g=np.full(n,-1,np.int32)

    def update(self, code, voltage, remain_min, remain_max, slots, values, saturated):
        if not len(slots):
            return slots
        active=~self.finished[slots]
        slots,values,saturated=slots[active],values[active],saturated[active]
        valid=np.isfinite(values) & np.isfinite(voltage)
        missing=slots[~valid]
        self.error_n[missing]+=1
        self.tail[missing]=0
        self.pending_gap[missing]=True
        self.state[missing]=READ_ERROR
        good=slots[valid]
        selected=values[valid]
        sat=saturated[valid]
        self.measured[good]+=1
        self.saturated[good] |= sat
        self.pending_gap[good] |= (self.last_g[good]>=0) & (abs(code-self.last_g[good])!=1)
        self.last_g[good]=code
        positive=(selected>0)|sat
        pos=good[positive]
        mag=selected[positive]
        zero=good[~positive]
        seen=self.response[pos]
        prior_span=self.max_v[pos]-self.min_v[pos]
        # An actually observed separated lobe is diagnostic, regardless of
        # whether a later prior makes one region an identifiable working lobe.
        separated = seen & (self.tail[pos]>=self.rule.tail) & (
            abs(voltage-self.peak_v[pos])>np.maximum(2*self.rule.guard,1.5*prior_span))
        self.anomalous[pos[separated]]=True
        prefer_new=separated & np.isfinite(self.expected[pos]) & (
            abs(voltage-self.expected[pos]) + self.rule.guard < abs(self.peak_v[pos]-self.expected[pos]))
        replace=pos[prefer_new]
        self.n_positive[replace]=self.rise[replace]=self.fall[replace]=0
        self.min_v[replace]=np.inf
        self.max_v[replace]=-np.inf
        self.max_count[replace]=0
        self.left[replace]=self.last_zero[replace]
        self.has_leading[replace]=self.left[replace]>=0
        self.gap[replace]=False
        self.ignored[pos[separated & ~prefer_new]]=True
        self.ignored[replace]=False
        use=~self.ignored[pos]
        working=pos[use]
        counts=mag[use]
        first=pos[~seen]
        self.first[first]=code
        self.left[first]=self.last_zero[first]
        self.has_leading[first]=self.left[first]>=0
        self.response[pos]=True
        self.gap[working] |= self.pending_gap[working] & ((self.n_positive[working]>0) |
            (self.has_leading[working] & (abs(code-self.left[working])>1)))
        self.pending_gap[pos]=False
        self.min_v[working]=np.minimum(self.min_v[working],voltage)
        self.max_v[working]=np.maximum(self.max_v[working],voltage)
        prior_max=self.max_count[working]
        greater=(counts>prior_max)|(self.n_positive[working]==0)
        lesser=~greater & (counts<prior_max)
        stronger=working[greater]
        weaker=working[lesser]
        self.rise[stronger]=self.n_positive[stronger]
        self.fall[stronger]=0
        self.fall[weaker]+=1
        self.max_count[stronger]=counts[greater]
        self.peak[stronger]=code
        self.peak_v[stronger]=voltage
        self.n_positive[working]+=1
        self.tail[pos]=0
        self.state[pos]=RISING
        self.state[stronger]=PEAK
        self.state[weaker]=FALLING
        self.last_zero[zero]=code
        self.pending_gap[zero[~self.response[zero]]]=False
        flank=zero[self.response[zero]]
        next_tail=self.tail[flank]+1
        new_flank=flank[(next_tail==1)&~self.ignored[flank]]
        self.right[new_flank]=code
        self.tail[flank]=next_tail
        self.state[flank]=ZERO_CONFIRMATION
        if not len(flank):
            return flank
        low,high=self.min_v[flank],self.max_v[flank]
        margin=np.maximum(self.rule.guard,.15*(high-low))
        away=(voltage>high+margin)|(voltage<low-margin)
        suffix_safe=(remain_min>high+margin)|(remain_max<low-margin)
        expected=self.expected[flank]
        plausible=~np.isfinite(expected)|(abs(self.peak_v[flank]-expected)<=self.prior_halfwidth)
        pending_expected=(remain_min<=expected+self.prior_halfwidth)&(remain_max>=expected-self.prior_halfwidth)
        ready=(self.has_leading[flank]&(self.n_positive[flank]>=3)&(self.rise[flank]>=1)&
               (self.fall[flank]>=1)&(self.tail[flank]>=self.rule.tail)&~self.gap[flank]&
               ~self.saturated[flank]&away&suffix_safe&(plausible|~pending_expected)&
               (~self.anomalous[flank]|(np.isfinite(expected)&plausible)))
        done=flank[ready]
        self.finished[done]=True
        self.end[done]=code
        self.state[done]=COMPLETE
        return done

    def finalize(self):
        pending=~self.finished
        self.state[pending]=INCOMPLETE
        self.state[pending & ~self.response & (self.error_n==0)]=NO_RESPONSE
        self.state[pending & (self.measured==0)]=UNAVAILABLE
        self.state[pending & ((self.error_n>0)&(self.measured>0))]=READ_ERROR
        self.state[pending & (self.anomalous|self.saturated)]=ANOMALOUS

    def arrays(self):
        return dict(state=self.state,first=self.first,peak=self.peak,end=self.end,left=self.left,
                    right=self.right,reads=self.measured,errors=self.error_n,response=self.response,
                    saturation=self.saturated,anomalous=self.anomalous,complete=self.finished)


def estimator(profile, evidence=None):
    """Fit original measured lobe support; keep robust descriptions separate."""
    from .scans import FIT_BROAD, FIT_OK, OUTSIDE, Profile, legacy_noise_features

    filtered=profile.counts.copy()
    widths=profile.saturated.copy()
    G=profile.codes
    if evidence is not None:
        for i,(left,right) in enumerate(zip(evidence["left"],evidence["right"])):
            if left>=0 and right>=0:
                outside=(G<min(left,right))|(G>max(left,right))
                filtered[outside,:,i]=np.nan
                widths[outside,:,i]=False
    actual=Profile(G,profile.voltage,filtered,widths)
    f=legacy_noise_features(actual, interval_baseline=True)
    mean,_,_=actual.aggregate()
    observed=np.isfinite(profile.counts)
    shape=mean.shape[1]
    peak=np.full(shape,np.nan)
    cent=peak.copy()
    for i in range(shape):
        ok=np.isfinite(mean[:,i])&np.isfinite(profile.voltage)
        x,y=profile.voltage[ok],mean[ok,i]
        if len(y)==0 or not np.any(y>0):
            continue
        order=np.argsort(x,kind="stable")
        x,y=x[order],y[order]
        peak[i]=x[np.argmax(y)]
        weight=np.maximum(0.,y-(f["background"][i] if np.isfinite(f["background"][i]) else 0.))
        if len(x)>1:
            mass=np.trapezoid(weight,x)
            if mass>0:
                cent[i]=np.trapezoid(weight*x,x)/mass
    complete=np.zeros(shape,bool) if evidence is None else evidence["complete"]
    anomaly=np.zeros(shape,bool) if evidence is None else evidence["anomalous"]
    detected=np.any((profile.counts>0)|profile.saturated,axis=(0,1))
    inferred=np.count_nonzero(profile.origin==Origin.INFERRED_ZERO,axis=(0,1)) if profile.origin is not None else np.zeros(shape,int)
    # A descriptive estimate remains useful even when the complete-shape or
    # regression contract prevents this point from entering the model.
    fit=f["center"].copy()
    f["points"]=np.isfinite(profile.counts).any(1).sum(0).astype(float)
    invalid=~complete if evidence is not None else np.zeros(shape,bool)
    f["center"][invalid]=np.nan
    f["status"][invalid & np.isin(f["status"],(FIT_OK,FIT_BROAD))]=OUTSIDE
    f.update(peak_center=peak,centroid_center=cent,fit_center=fit,
             fit_sigma=f["width"].copy(),fit_amplitude=f["amplitude"].copy(),fit_r2=f["r2"].copy(),
             profile_complete=complete.astype(float),fit_status=f["status"].copy(),
             anomalous_profile=anomaly.astype(float),noise_response_detected=detected.astype(float),
             measured_support=observed.sum(axis=(0,1)).astype(float),inferred_support=inferred.astype(float),
             left_boundary=(evidence["left"].astype(float) if evidence is not None else np.full(shape,np.nan)),
             right_boundary=(evidence["right"].astype(float) if evidence is not None else np.full(shape,np.nan)))
    return f


class AdaptiveNoiseScanner:
    def __init__(self, scanner):
        self.scanner=scanner
        self.rule=StopRule(scanner.settings.noise_tail_points,scanner.settings.noise_guard_mv)

    def acquire(self,name,mode,trim,*,pixels=None,center=None,prior_halfwidth=23.,expand=False,codes=None):
        from .scans import profile_buffer, set_sample

        sc=self.scanner
        pixels=sc.pixels if pixels is None else tuple(pixels)
        base=ReferencePlan.from_settings(sc.settings,sc.limits).codes if codes is None else tuple(codes)
        if not base:
            raise ValueError(f"Пустой шумовой диапазон {name}")
        low=tuple(g for g in sc.limits.globals if g<base[0]) if expand else ()
        high=tuple(g for g in sc.limits.globals if g>base[-1]) if expand else ()
        extra=low+high
        grid=base+extra
        volts=np.asarray(sc.prepared["voltage"][mode[0]])
        n=len(pixels)
        expected=None if center is None else [float(x) if np.isfinite(x) else None for x in
                                              np.broadcast_to(np.asarray(center,float),(n,))]
        coarse=bool(sc.settings.noise_start_policy=="coarse" and name.startswith("full/")
                    and not sc.settings.csa_scan and sc.backend.kind!="replay"
                    and len(base)>16 and all(b==a+1 for a,b in zip(base,base[1:])))
        ledger=FrameLedger(sc,name,mode,trim,grid,pixels,role="noise",extra=dict(
            base_grid=base,extension_grid=extra,noise_contract=self.rule.contract(),
            expected_mv=expected,prior_halfwidth=float(prior_halfwidth),
            **({"start_policy":"coarse_8_backtrack_16_v102"} if coarse else {})))
        profile=profile_buffer(ledger.doc,volts)
        position={g:i for i,g in enumerate(grid)}
        tracker=NoiseState(n,self.rule,center,prior_halfwidth)
        pool=sc.backend if hasattr(sc.backend,"work") else None
        pending={}
        saved_fits={}
        finished_fits=[]
        if pool:
            from .scans import Profile
        elapsed=deque(maxlen=32)
        samples_skipped=shots_skipped=repeat_skipped=0
        measured_points=search_points=0
        synchronous_s=0.
        measure_all=np.arange(n,dtype=np.intp)
        last_time=perf_counter()

        def apply_ready():
            if pool:
                for ident in tuple(pending):
                    if pool.pending[ident].done():
                        saved_fits[ident]=pool.collect(ident)
                        finished_fits.append((pending.pop(ident),saved_fits.pop(ident)))

        def publish(code,i,phase,force=False):
            nonlocal last_time
            now=perf_counter()
            if not force and now-last_time<sc.limits.report_interval_s:
                return
            last_time=now
            counts=Counter(STATE_NAMES[j] for j in tracker.state)
            metrics=dict(states=dict(counts), group=n, examined=int((tracker.measured>0).sum()),
                         left=0 if phase=="finished" else int((~tracker.finished).sum()),
                         read_slots=current_len[0], frames=ledger.actual_frames, readouts=ledger.actual_reads,
                         skipped_readouts=samples_skipped, skipped_shots=shots_skipped,
                         skipped_repeats=repeat_skipped, points_measured=measured_points,
                         coarse_controls=coarse_controls,unmeasured_prefix=len(skipped_start),
                         points_planned=len(grid), stage=phase, compute_s=synchronous_s,
                         hardware_s=getattr(pool,"hardware_s",None),float_wait_s=getattr(pool,"compute_wait_s",None),
                         workers_busy=len(getattr(pool,"pending",{})), save_queue=0)
            meta=dict(mode=mode,kernel="v04",role="noise",pixel_indices=ledger.doc["pixel_indices"],
                      grid=grid,base_grid=base,diagnostics=metrics,
                      phase=phase,code=code,terminal=phase=="finished")
            snapshot=tracker.arrays()
            snapshot["reads"]=np.isin(profile.origin,(Origin.MEASURED,Origin.MEASURED_ZERO)).sum(axis=(0,1))
            snapshot["skipped_reads"]=(profile.origin[:,0]==Origin.INFERRED_ZERO).sum(0)
            if phase=="primary" and sc.settings.noise_individual_pixel_completion:
                cuts=np.where(tracker.finished,tracker.end,-1)
                skipped=(np.asarray(base)[:,None]>cuts)&(np.asarray(base)[:,None]<=code)&(cuts>=0)
                snapshot["inferred_end"]=cuts
                snapshot["skipped_reads"]=np.sum(skipped,axis=0)
            sc.store.put(f"adaptive_state/{name}",meta,**snapshot)
            if sc.progress:
                frame_s=sum(elapsed)/len(elapsed) if elapsed else None
                scale=ledger.actual_frames/max(1,measured_points)
                total=len(base) if phase in ("primary","coarse_start") else len(grid) if phase=="extension" else i
                sc.progress(name,mode,code,1,min(i,total),total,
                            max(0,total-i)*(frame_s or 0.)*scale,
                            store=sc.store,scan=dict(ledger.doc,adaptive_progress=metrics),frame_s=frame_s)

        current_len=[n]
        lower,upper=remaining_voltage(base,volts)

        sampled={}
        def point(g,slots):
            nonlocal measured_points,repeat_skipped,samples_skipped
            i=position[g]
            if g in sampled:
                prev,y,s=sampled[g]
                lookup={int(p):j for j,p in enumerate(prev)}
                if not all(int(p) in lookup for p in slots):
                    raise RuntimeError("Noise control mask changed")
                ix=[lookup[int(p)] for p in slots]
                return y[ix],s[ix]
            a=ledger.read(g,0,slots,reason="first_noise_observation")
            if a is not None:
                set_sample(profile,i,0,a)
            else:
                profile.origin[i,0,slots]=Origin.INVALID
            possible = a is None or a.details["reference_frame_status"]!="zero"
            if possible:
                b = ledger.read(g,1,slots,reason="positive_or_unknown_noise")
                if b is not None:
                    set_sample(profile,i,1,b)
                else:
                    profile.origin[i,1,slots]=Origin.INVALID
            else:
                profile.origin[i,1,slots]=Origin.SKIPPED_REPEAT
                repeat_skipped+=1
            samples_skipped+=(n-len(slots))*(1+int(possible))
            measured_points+=int(a is not None)
            v=profile.counts[i][:,slots]
            origins=profile.origin[i][:,slots]
            expected=np.full(len(slots),2 if possible else 1)
            if ledger.replay:
                model_tail=origins[0]==Origin.INFERRED_ZERO
                v=np.where(origins==Origin.INFERRED_ZERO,0.,v)
                expected=np.where(model_tail|(origins[1]==Origin.SKIPPED_REPEAT),1,expected)
            a1=np.where(np.isfinite(v),v,0.)
            size=np.isfinite(v).sum(0)
            y=np.divide(a1.sum(0),size,out=np.full(len(slots),np.nan),where=size==expected)
            s=profile.saturated[i][:,slots].any(0)
            sampled[g]=(slots.copy(),y.copy(),s.copy())
            return y,s

        # The leading control observations are real frames. Unknown or absent
        # response requires a dense start; no missing code is labelled zero.
        start_index=0
        coarse_controls=0
        skipped_start=[]
        if coarse:
            for i in range(0,len(base),8):
                g=base[i]
                stamp=perf_counter()
                y,s=point(g,measure_all)
                elapsed.append(perf_counter()-stamp)
                coarse_controls+=1
                publish(g,i+1,"coarse_start")
                if not np.isfinite(y).all():
                    break
                if np.any((y>0)|s):
                    start_index=max(0,i-16)
                    break
        skipped_start=[g for g in base[:start_index] if g not in sampled]
        for i,g in enumerate(base):
            if i<start_index and g not in sampled:
                continue
            apply_ready()
            live=np.flatnonzero(~tracker.finished)
            if not live.size and sc.settings.noise_early_scan_termination:
                shots_skipped+=len(base)-i
                samples_skipped+=(len(base)-i)*n
                break
            if sc.settings.noise_individual_pixel_completion and not skipped_start:
                # A witness keeps every planned G exercised when global
                # termination is explicitly disabled for comparison.
                slots=live if live.size else measure_all[:1]
            else:
                slots=measure_all
            current_len[0]=len(slots)
            start=perf_counter()
            y,s=point(g,slots)
            acquired=perf_counter()
            done=tracker.update(g,volts[g],lower[i],upper[i],slots,y,s)
            synchronous_s+=perf_counter()-acquired
            elapsed.append(acquired-start)
            search_points=i+1
            if pool and done.size and sc.settings.noise_individual_pixel_completion and not skipped_start:
                ident=(name,i)
                slice_profile=Profile(profile.codes,profile.voltage,profile.counts[:,:,done].copy(),
                                      profile.saturated[:,:,done].copy(),profile.origin[:,:,done].copy())
                if pool.work(ident,estimator,slice_profile,{k:v[done].copy() for k,v in tracker.arrays().items()}):
                    pending[ident]=done
            publish(g,i+1,"primary")

        fallback=False
        if skipped_start and not tracker.finished.all():
            # A partially resolved group does not certify the skipped prefix.
            # Fill the original all-channel prefix and recompute in code order
            # before extension/estimation. Existing observations are immutable.
            fallback=True
            for i,g in enumerate(skipped_start):
                point(g,measure_all)
                publish(g,i+1,"coarse_fallback")
            tracker=NoiseState(n,self.rule,center,prior_halfwidth)
            for i,g in enumerate(base):
                if g not in sampled:
                    continue
                actual,y,s=sampled[g]
                tracker.update(g,volts[g],lower[i],upper[i],actual,y,s)
            skipped_start=[]
        extension_pixels=np.flatnonzero(~tracker.finished & (tracker.measured>0))
        if extra and extension_pixels.size:
            tracker.state[extension_pixels]=NEEDS_EXTENSION
            current_len[0]=len(extension_pixels)
            for i,g in enumerate(extra):
                point(g,extension_pixels)
                publish(g,len(base)+i+1,"extension")
            # Evidence may bracket a peak across a boundary between passes.
            # Reconstruct only extended columns in G order using paid values.
            revisit=NoiseState(len(extension_pixels),self.rule,
                               tracker.expected[extension_pixels],prior_halfwidth)
            order=tuple(sorted(grid))
            gl,gu=remaining_voltage(order,volts)
            for i,g in enumerate(order):
                j=position[g]
                c=profile.counts[j][:,extension_pixels]
                expected=np.where(profile.origin[j,1,extension_pixels]==Origin.SKIPPED_REPEAT,1,2)
                valid=np.isfinite(c).sum(0)
                v=np.divide(np.nansum(c,axis=0),valid,out=np.full(len(extension_pixels),np.nan),
                            where=valid==expected)
                sat=profile.saturated[j][:,extension_pixels].any(0)
                revisit.update(g,volts[g],gl[i],gu[i],np.arange(len(extension_pixels),dtype=int),v,sat)
            revisit.finalize()
            for field in ("state","first","peak","end","left","right","error_n","response","saturated","anomalous","finished"):
                getattr(tracker,field)[extension_pixels]=getattr(revisit,field)
        else:
            extension_pixels=np.array([],int)

        # Unobserved leading grid points stay NOT_MEASURED, never inferred zeros.
        shots_skipped+=len(skipped_start)
        samples_skipped+=len(skipped_start)*n
        # The inferred interval belongs only to the initial band and R0.
        # An extension that actually read a point cannot replace its record.
        primary_idx=np.arange(len(base))
        inferred=(np.asarray(base)[:,None]>tracker.end[None,:])&tracker.finished[None,:]
        inferred[:,extension_pixels]=False
        infer=inferred&(profile.origin[primary_idx,0]==Origin.NOT_MEASURED)
        profile.origin[primary_idx,0]=np.where(infer,Origin.INFERRED_ZERO,profile.origin[primary_idx,0])
        if extra:
            excluded=np.ones(n,bool)
            excluded[extension_pixels]=False
            row_idx=np.arange(len(base),len(grid))
            profile.origin[row_idx[:,None],:,np.flatnonzero(excluded)[None,:]]=Origin.OUTSIDE_RANGE
        tracker.finalize()
        # Align the arrays with measured support rather than binary status.
        evidence=tracker.arrays()
        evidence["reads"]=np.isin(profile.origin,(Origin.MEASURED,Origin.MEASURED_ZERO)).sum(axis=(0,1))
        evidence["skipped_reads"]=(profile.origin[:,0]==Origin.INFERRED_ZERO).sum(0)
        for ident,done in pending.items():
            finished_fits.append((done,pool.collect(ident)))
        features={}
        completed=np.concatenate([done for done,*_ in finished_fits]) if finished_fits else np.empty(0,int)
        unresolved=np.setdiff1d(measure_all,completed,assume_unique=True)
        for indices,f in finished_fits:
            for k,val in f.items():
                features.setdefault(k,np.full(n,np.nan))[indices]=val
        if unresolved.size or not features:
            from .scans import Profile
            sub=Profile(profile.codes,profile.voltage,profile.counts[:,:,unresolved],
                        profile.saturated[:,:,unresolved],profile.origin[:,:,unresolved])
            out=estimator(sub,{k:v[unresolved] for k,v in evidence.items()})
            for k,val in out.items():
                features.setdefault(k,np.full(n,np.nan))[unresolved]=val
        features["inferred_support"][:]=np.sum(profile.origin==Origin.INFERRED_ZERO,axis=(0,1))
        profile.learned=features
        profile.evidence=evidence
        meta=dict(mode=mode,kernel="v04",role="noise",pixel_indices=ledger.doc["pixel_indices"],
                  base_grid=base,extension_grid=extra,extended_pixels=extension_pixels.tolist(),
                  estimator="measured-lobe-v04",completion_policy=self.rule.contract(),
                  coverage=dict(points_measured=measured_points,points_allowed=len(grid),frames=ledger.actual_frames,
                                readouts=ledger.actual_reads,skipped_readouts=samples_skipped,
                                skipped_shots=shots_skipped,skipped_repeats=repeat_skipped,
                                unavailable_frames=ledger.invalid_slots,first_count=search_points,
                                start_policy="coarse" if coarse else "full",
                                coarse_controls=coarse_controls,coarse_fallback=fallback,
                                unmeasured_prefix_codes=list(skipped_start),
                                inferred_zeros=int(infer.sum()),
                                status_counts=dict(Counter(STATE_NAMES[j] for j in tracker.state))))
        inferred_end=np.where(tracker.finished,tracker.end,-1).copy()
        inferred_end[extension_pixels]=-1
        sc.store.put(f"noise_state/{name}",meta,**evidence,
                     **{k:features[k] for k in (*DIAGNOSTICS,"center","width")},inferred_end=inferred_end)
        publish(base[min(search_points,len(base))-1],search_points+len(extra)*int(extension_pixels.size>0),
                "finished",force=True)
        return profile
