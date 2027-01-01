"""Three-stage S-curve acquisition using the existing hardware owner and Store."""

from collections import Counter
from dataclasses import replace
from time import perf_counter

import numpy as np

from .adaptive_scurve import (ANOMALOUS, COMPLETE, INCOMPLETE, QUALITY_CHECK, SEARCH,
                              SIGNAL_STATES, NEEDS_EXTENSION)
from .observations import FrameLedger, Origin
from .scans import profile_buffer, set_sample
from .scurve_estimation import characterize_pixel, observations
from .scurve_plan import mask_intervals, plan_pixel


class ScurveScanner:
    def __init__(self, scanner):
        self.scanner=scanner

    def acquire(self, name, mode, trim, pixels, amplitude, center, nominal, *, noise_amplitude=None,
                noise_width=None, noise_bounds=None, noise_source=None):
        sc=self.scanner
        opts=sc.settings
        pixels=tuple(pixels)
        n=len(pixels)
        slots=np.arange(n)
        codes=np.asarray(sc.limits.globals[::-1],int)
        position={int(g):j for j,g in enumerate(codes)}
        lut=np.asarray(sc.prepared["voltage"][mode[0]])
        volts=lut[codes]
        coarse=np.asarray(tuple(dict.fromkeys((*codes[::opts.scurve_search_step],codes[-1]))),int)
        steps=np.array([position[g] for g in coarse])
        main=opts.scurve_fine_repeats
        max_repeats=opts.scurve_fine_repeats_max
        quality=bool(opts.scurve_quality_repeats and opts.signal_policy=="adaptive")
        common=dict(amplitude=amplitude,tile=pixels,extra=dict(scurve_protocol="v05",
                    **({"detail_policy":"guarded_flat_regions_v9"} if quality else {})))
        pool=sc.backend if hasattr(sc.backend,"work") else None
        state=np.full(n,SEARCH,np.uint8)
        chosen=None
        counters={}
        start=last=perf_counter()

        def parallel(stage, function):
            if pool is None or n<16:
                return [function(j) for j in slots]
            output={}
            pending={}
            for i,chunk in enumerate(np.array_split(slots, min(n,max(2,pool.capacity)))):
                key=(name,stage,i)
                def compute(ix):
                    return [(j,function(j)) for j in ix]
                if pool.work(key,compute,chunk):
                    pending[key]=chunk
                else:
                    output.update(compute(chunk))
            for key in pending:
                output.update(pool.collect(key))
            return [output[j] for j in slots]

        def make(suffix, grid, role, count, signal=True, policy="fixed"):
            ledger=FrameLedger(sc,name+"/"+suffix,mode,trim,grid,pixels,role=role,
                               repeats=count,policy=policy,signal=signal,**common)
            counters[suffix]=ledger
            return ledger

        def on_frame(ledger, profile, row, g, r, live, reason):
            f=ledger.read(int(g),r,live,reason=reason)
            if f is None:
                profile.origin[row,r,live]=Origin.INVALID
            else:
                set_sample(profile,row,r,f)
            return f

        def publish(ledger, g, count, total, did_read, reason, *, force=False, summary=None):
            nonlocal last
            clock=perf_counter()
            if not sc.progress or not force and clock-last<sc.limits.report_interval_s:
                return
            last=clock
            read=sum(row.actual_reads for row in counters.values())
            frames=sum(row.actual_frames for row in counters.values())
            metrics=dict(stage=reason,group=n,examined=n,
                         left=int(np.count_nonzero(~np.isin(state,(COMPLETE,INCOMPLETE,ANOMALOUS)))),
                         read_slots=did_read,frames=frames,readouts=read,skipped_readouts=max(0,frames*n-read),
                         skipped_shots=0,workers_busy=len(pool.pending) if pool else 0,save_queue=0,
                         hardware_s=getattr(pool,"hardware_s",None),states=dict(Counter(SIGNAL_STATES[x] for x in state)))
            if chosen is not None:
                metrics.update(separated=sum(p.kind=="SEPARATED" for p in chosen),
                               continuous=sum(p.kind=="CONTINUOUS" for p in chosen))
            if summary:
                metrics.update(summary)
            scan=dict(ledger.doc,adaptive_progress=metrics)
            sc.store.put("adaptive_state/"+ledger.name,dict(mode=mode,kernel="v04",role="signal",phase=reason,
                         code=int(g),pixel_indices=ledger.doc["pixel_indices"],diagnostics=metrics),state=state)
            sc.progress(ledger.name,mode,int(g),1,count,total,0.,store=sc.store,scan=scan,frame_s=None)

        search=make("search",coarse,"signal_search",1)
        search_data=profile_buffer(search.doc,lut)
        for row,g in enumerate(coarse):
            on_frame(search,search_data,row,g,0,slots,"coarse_full_range")
            publish(search,g,row+1,len(coarse),n,"coarse")
        cw=np.full(n,np.nan) if noise_width is None else np.asarray(noise_width,float)
        amp=np.full(n,np.nan) if noise_amplitude is None else np.asarray(noise_amplitude,float)
        center=np.asarray(center,float)

        def plan(j, seen=False):
            supplied=noise_bounds is not None and np.isfinite(noise_bounds[j]).all() and np.isfinite(center[j])
            return plan_pixel(coarse,volts[steps],search_data.counts[:,0,j],search_data.origin[:,0,j],
                search_data.saturated[:,0,j],codes,lut,center=center[j],
                noise_bounds=noise_bounds[j] if supplied else None,plateau_points=opts.scurve_plateau_points,
                margin=opts.scurve_fine_margin_coarse_steps,search_step=opts.scurve_search_step,
                strategy=opts.scurve_detail_strategy,fallback=opts.scurve_continuous_fallback,
                probe_seen=seen,prior_supplied=supplied)

        chosen=parallel("plan",plan)
        probe_mask=np.column_stack([mask_intervals(codes,(p.probe,)) if p.probe is not None else
                                    np.zeros(len(codes),bool) for p in chosen])
        original=tuple(chosen)
        inner=np.flatnonzero(probe_mask.any(axis=0))
        if inner.size:
            # Skip already visited coarse codes. Intermediate observations
            # are localization evidence, independent of the two detailed shots.
            for j in inner:
                rows=np.flatnonzero(probe_mask[:,j])
                probe_mask[:,j]=False
                use=rows[::opts.scurve_noise_search_step]
                use=use[~np.isin(use,steps)]
                probe_mask[use,j]=True
            probe=make("noise_probe",codes,"signal_noise_probe",1)
            data=profile_buffer(probe.doc,lut)
            for i in np.flatnonzero(probe_mask.any(1)):
                live=np.flatnonzero(probe_mask[i]) if opts.scurve_individual_pixel_completion else slots
                on_frame(probe,data,i,codes[i],0,live,"inner_noise_search")
                publish(probe,codes[i],i+1,len(codes),len(live),"noise_probe")
            for j in inner:
                p=chosen[j]
                points=probe_mask[:,j]&np.isfinite(data.counts[:,0,j])&~data.saturated[:,0,j]
                vals=data.counts[points,0,j]
                if len(vals)>=3 and np.ptp(vals)>max(6.,.08*np.median(vals)):
                    g_peak=int(codes[points][int(np.argmax(vals))])
                    if p.probe[0]<g_peak<p.probe[1]:
                        chosen[j]=replace(p,center_code=g_peak,reason=p.reason+"_probe_peak")
                elif p.kind=="SEPARATED" and opts.scurve_continuous_fallback:
                    chosen[j]=replace(p,kind="CONTINUOUS",reason="noise_probe_unresolved",intervals=(p.bounds,))
        required=np.column_stack([mask_intervals(codes,p.intervals) for p in chosen])
        fine=make("sig",codes,"signal_fine",max_repeats)
        detailed=profile_buffer(fine.doc,lut)
        state[:]=QUALITY_CHECK

        omitted=np.zeros_like(required)

        def estimates(stage, preliminary=False):
            y,nread,unstable=observations(detailed.counts,detailed.saturated)
            sat=detailed.saturated.any(1)
            def estimate(j):
                pt=chosen[j]
                v=lut[pt.center_code] if pt.reason.endswith("_probe_peak") or not np.isfinite(center[j]) else center[j]
                return characterize_pixel(codes,volts,y[:,j],nread[:,j],unstable[:,j],sat[:,j],pt,
                    center=v,width=cw[j],minimum=1 if quality else 2,
                    critical_minimum=1 if preliminary else 2)
            return parallel(stage,estimate)

        def execute_detail(ledger, mask, phase):
            if not quality:
                for i in np.flatnonzero(mask.any(1)):
                    base=np.flatnonzero(mask[i]) if opts.scurve_individual_pixel_completion else slots
                    for r in range(main):
                        live=base[detailed.origin[i,r,base]==Origin.NOT_MEASURED]
                        if len(live):
                            on_frame(ledger,detailed,i,codes[i],r,live,phase)
                    publish(ledger,codes[i],i+1,len(codes),len(base),phase)
                return
            # Reconstruct the fixed first-pass mask on restart. Only directly
            # observed stable flat regions outside BOTH measured transition spans
            # can lose a second exposure. Never infer a repeat or skip a peak.
            for i in np.flatnonzero(mask.any(1)):
                base=np.flatnonzero(mask[i]) if opts.scurve_individual_pixel_completion else slots
                live=base[detailed.origin[i,0,base]==Origin.NOT_MEASURED]
                if len(live):
                    on_frame(ledger,detailed,i,codes[i],0,live,phase+"_first")
                publish(ledger,codes[i],i+1,len(codes),len(live),phase+"_first")
            # Deliberately use only R0, even when resuming an existing R1.
            first=detailed.counts[:,0,:]
            provisional=[]
            for j in slots:
                pt=chosen[j]
                v=lut[pt.center_code] if pt.reason.endswith("_probe_peak") or not np.isfinite(center[j]) else center[j]
                y=first[:,j]
                valid=np.isfinite(y)&~detailed.saturated[:,0,j]
                provisional.append(characterize_pixel(codes,volts,y,valid.astype(int),
                    np.zeros(len(codes),bool),detailed.saturated[:,0,j],pt,center=v,width=cw[j],
                    minimum=1,critical_minimum=1))
            for j,(sides,shape) in enumerate(provisional):
                if not shape["physical_complete"] or not all(q["levels_reliable"] for q in sides):
                    continue
                lo=min(q["g_transition_lo"] for q in sides)
                hi=max(q["g_transition_hi"] for q in sides)
                zeros=(first[:,j]==0)&~detailed.saturated[:,0,j]&mask[:,j]
                run=zeros&np.r_[False,zeros[:-1]]&np.r_[zeros[1:],False]
                # Guard code neighbours and LUT reversals: protect the
                # transition voltage interval as well as the raw code range.
                vlow=min(q["v50_mv"] for q in sides)
                vhigh=max(q["v50_mv"] for q in sides)
                exterior=run&((codes<lo-2)|(codes>hi+2))&((volts<vlow)|(volts>vhigh))
                # Stable internal plateaus: five directly measured adjacent
                # points, near a strict provisional plateau; keep every
                # fourth point as a repeated guard, plus all transition spans
                # and the near-noise-center region.
                y=first[:,j]
                flat=np.zeros(len(codes),bool)
                if len(codes)>=5:
                    from numpy.lib.stride_tricks import sliding_window_view
                    local=sliding_window_view(y,5)
                    usable=(sliding_window_view(mask[:,j],5).all(1)&np.isfinite(local).all(1)&
                        ~sliding_window_view(detailed.saturated[:,0,j],5).any(1))
                    for side in sides:
                        level=side["plateau"]
                        eps=max(4.,.025*level)
                        flat[2:-2]|=usable&(np.max(abs(local-level),axis=1)<=eps)&(np.ptp(local,axis=1)<=eps)
                guard=np.zeros(len(codes),bool)
                for side in sides:
                    guard|=(codes>=side["g_transition_lo"]-2)&(codes<=side["g_transition_hi"]+2)
                center_v=shape["noise_center"]
                noise_guard=max(3.,4*cw[j]) if np.isfinite(cw[j]) else 5.
                plateau=flat&~guard&(abs(volts-center_v)>noise_guard)&(np.arange(len(codes))%4!=0)
                omitted[:,j]|=exterior|plateau
            for i in np.flatnonzero(mask.any(1)):
                base=np.flatnonzero(mask[i]) if opts.scurve_individual_pixel_completion else slots
                live=base[(detailed.origin[i,1,base]==Origin.NOT_MEASURED)&~omitted[i,base]]
                # A shutter is matrix-wide: collecting extra active words is cheap.
                # Never save a physical repeat by omitting only some pixels.
                if len(live):
                    live=base[detailed.origin[i,1,base]==Origin.NOT_MEASURED]
                    omitted[i,base]=False
                if len(live):
                    on_frame(ledger,detailed,i,codes[i],1,live,phase+"_confirm")
                publish(ledger,codes[i],i+1,len(codes),len(live),phase+"_confirm")

        execute_detail(fine,required,"detail")

        current=estimates("first_fit")
        extension=np.zeros_like(required)
        if opts.scurve_continuous_fallback:
            for j,(sides,result) in enumerate(current):
                p=chosen[j]
                # Wider acquisition can repair a missed bracket. A
                # complete continuous overlap needs no further shutter.
                if p.kind=="SEPARATED" and (not result["physical_complete"] or not all(s["complete"] for s in sides)):
                    chosen[j]=replace(p,kind="CONTINUOUS",reason="separated_extended",intervals=(p.bounds,))
                elif result["profile_status"]=="INCOMPLETE_TRANSITION" and not all(np.isfinite(s["g_zero"]) for s in sides):
                    low,high=p.bounds
                    pad=2*opts.scurve_search_step
                    bounds=(max(int(codes[-1]),low-pad),min(int(codes[0]),high+pad))
                    chosen[j]=replace(p,kind="CONTINUOUS",reason="exterior_extended",intervals=(bounds,),bounds=bounds)
                extension[:,j]=mask_intervals(codes,chosen[j].intervals)&~required[:,j]
        if extension.any():
            ext=make("sig_extension",codes,"signal_extension",max_repeats)
            state[extension.any(0)]=NEEDS_EXTENSION
            execute_detail(ext,extension,"extension")
            required|=extension
        if quality and omitted.any():
            check=estimates("quality_check")
            failed=np.array([not shape["physical_complete"] or not all(q["levels_reliable"] for q in sides)
                             for sides,shape in check])
            _,_,disagreement=observations(detailed.counts,detailed.saturated)
            failed|=(disagreement&required).any(0)
            rescue_mask=omitted&failed[None,:]&(detailed.origin[:,1,:]==Origin.NOT_MEASURED)
            if rescue_mask.any():
                rescue=make("sig_quality_rescue",codes,"signal_quality_rescue",max_repeats)
                for i in np.flatnonzero(rescue_mask.any(1)):
                    live=np.flatnonzero(rescue_mask[i])
                    on_frame(rescue,detailed,i,codes[i],1,live,"restore_exterior_confirmation")
                    publish(rescue,codes[i],i+1,len(codes),len(live),"quality_rescue")
        # Extra repeats only test locally inconsistent observations. The
        # same immutable pixel mask is reconstructed after restart.
        for r in range(main,max_repeats):
            _,nread,unstable=observations(detailed.counts,detailed.saturated)
            needs=required&unstable&(nread==r)
            for row in np.flatnonzero(needs.any(1)):
                read=np.flatnonzero(needs[row])
                on_frame(fine,detailed,row,codes[row],r,read,"addressed_repeat_disagreement")
                publish(fine,codes[row],row+1,len(codes),len(read),"extra_repeat")
        result=estimates("final_fit")
        checks=np.zeros_like(required)
        _,_,unstable=observations(detailed.counts,detailed.saturated)
        for j,(sides,shape) in enumerate(result):
            known=np.flatnonzero(required[:,j]&np.isfinite(volts))
            if not opts.scurve_adaptive_background:
                checks[known,j]=True
                continue
            if not len(known):
                continue
            checks[known[unstable[known,j]],j]=True
            c=shape["noise_center"]
            scale=np.clip(2*cw[j],1.,8.) if np.isfinite(cw[j]) else 2.
            levels=[c-scale,c,c+scale]
            for s in sides:
                levels.extend((s["v10_mv"],s["v50_mv"],s["v90_mv"],s["descriptive_v50_mv"]))
                for field in ("g_zero","g_zero_check","g_plateau","g_plateau_check"):
                    g=s[field]
                    if np.isfinite(g):
                        checks[position[int(g)],j]=True
            for v in levels:
                if np.isfinite(v):
                    checks[known[np.argmin(abs(volts[known]-v))],j]=True
        background=make("bg_sparse",codes,"signal_background",2,False,"adaptive_nonzero")
        bg=profile_buffer(background.doc,lut)
        for i in np.flatnonzero(checks.any(1)):
            reads=np.flatnonzero(checks[i]) if opts.scurve_individual_pixel_completion else slots
            first=on_frame(background,bg,i,codes[i],0,reads,"direct_background_control")
            if first is None or first.details["reference_frame_status"]!="zero":
                on_frame(background,bg,i,codes[i],1,reads,"background_repeat_positive_or_invalid")
            publish(background,codes[i],i+1,len(codes),len(reads),"background")
        bg_mean,_,_=bg.aggregate()
        out={}
        bg_control=np.isfinite(bg_mean)&checks
        high=np.zeros(n,bool)
        acceptable=np.zeros(n,bool)
        for j,(sides,current) in enumerate(result):
            for side,s in enumerate(sides):
                if s["levels_reliable"]:
                    limits=sorted((s["v10_mv"],s["v90_mv"]))
                    q=(volts>=limits[0])&(volts<=limits[1])&checks[:,j]
                    targets=np.flatnonzero(checks[:,j])
                    if not q.any() and len(targets):
                        q[targets[np.argmin(abs(volts[targets]-s["v50_mv"]))]]=True
                    opening=max(5.,.05*(s["plateau"]-s["lower_count"]))
                    excess=bool(np.any(bg_mean[q,j]>opening))
                    incomplete=not (q.any() and np.all(bg_control[checks[:,j],j]))
                    high[j]|=excess
                    if excess or incomplete or current["profile_status"]=="SATURATION":
                        s.update(levels_reliable=0.,status="COMPLETE_BUT_AMBIGUOUS",
                                 reason="background_at_transition" if excess else "background_incomplete" if incomplete else "saturated_profile")
                        for k in ("v10_mv","v50_mv","v90_mv","width_mv"):
                            s[k]=np.nan
                for k,v in s.items():
                    if k not in out:
                        out[k]=np.empty((2,n),dtype="U64" if isinstance(v,str) else float)
                    out[k][side,j]=v
            acceptable[j]=current["physical_complete"] and all(s["levels_reliable"] for s in sides)
            if current["profile_status"]=="COMPLETE_AND_VALID" and not acceptable[j]:
                current["profile_status"]="COMPLETE_BUT_AMBIGUOUS"
            for k,v in current.items():
                if k not in out:
                    out[k]=np.empty(n,dtype="U64" if isinstance(v,str) else type(v))
                out[k][j]=v
        state[:]=np.where(out["physical_complete"],COMPLETE,INCOMPLETE)
        state[detailed.saturated.any(axis=(0,1))|high]=ANOMALOUS
        offsets=np.full((n,3,2),-1,dtype=np.int16)
        for j,p in enumerate(chosen):
            offsets[j,:len(p.intervals)]=p.intervals
        real=np.isfinite(detailed.counts)
        anchor_flags=np.array([p.anchors for p in chosen],dtype=np.int16)
        from_prior=np.isfinite(center)&np.isclose(out["noise_center"],center,rtol=0.,atol=1.e-9)
        out.update(profile_complete=acceptable,noise_width=cw,noise_amplitude=amp,
            prior_noise_center=center,noise_center_measured=from_prior,
            noise_center_source=np.where(from_prior,"independent_noise","signal_localization"),
            background_measured=bg_control.sum(0),
            background_requested=checks.sum(0),background_valid=(~checks|bg_control).all(0)&checks.any(0),
            background_high_at_transition=high,additional_repeats=real[:,main:].sum(axis=(0,1)),
            real_signal_points=real.sum(axis=(0,1)),unstable_points=(unstable&required).sum(0),
            signal_state=state,detail_mode=np.array([p.kind for p in chosen]),
            plateau_to_nominal=out["plateau"]/sc.prepared["nominal_n"],
            plan_reason=np.array([p.reason for p in chosen]),initial_plan_reason=np.array([p.reason for p in original]),
            intervals=offsets,anchor_codes=anchor_flags,coarse_codes=coarse,
            coarse_class=np.column_stack([p.classes for p in chosen]),center_code=np.array([p.center_code for p in chosen]),
            mandatory_codes=required.sum(0),probed_pixels=probe_mask.any(0),
            omitted_quality_repeats=(omitted & ~real[:,1,:]).sum(0),
            quality_omitted_mask=omitted & ~real[:,1,:],
            quality_grid_codes=codes,
            omitted_zero_repeats=(omitted & ~real[:,1,:] & (detailed.counts[:,0,:]==0)).sum(0))
        plan_md=dict(mode=mode,pixel_indices=fine.doc["pixel_indices"],amplitude=amplitude,phase=list(pixels),
            estimator="bounded-local-isotonic-v05",scope="two_sides_one_PWM",scurve_protocol="v05",
            detail_repeat_policy="guarded_flat_regions_v9" if quality else "fixed_two",
            noise_prior_source=noise_source,nominal_n=sc.prepared["nominal_n"],
            background_policy="sparse" if opts.scurve_adaptive_background else "dense",
            background_use="direct_controls_with_separately_labeled_noise_prior",
            totals=dict(signal_frames=sum(x.actual_frames for k,x in counters.items() if k!="bg_sparse"),
                signal_reads=sum(x.actual_reads for k,x in counters.items() if k!="bg_sparse"),
                background_frames=background.actual_frames,background_reads=background.actual_reads,
                coarse_frames=search.actual_frames,noise_probe_frames=counters["noise_probe"].actual_frames
                if "noise_probe" in counters else 0,
                statistics_extra_frames=sum(r>=main for key in ("sig","sig_extension") if key in counters
                                           for _,r in counters[key].saved),
                physical_completed=int(out["physical_complete"].sum()),completed=int(acceptable.sum()),
                n_pixels=n,search_points=len(coarse),refined_points=int(required.any(1).sum()),
                issued_by_stage={k:x.actual_frames for k,x in counters.items()},elapsed_s=perf_counter()-start))
        sc.store.put("scurve_state/"+name,plan_md,**out)
        summary=dict(first_complete=int((out["complete"][0]==1).sum()),second_complete=int((out["complete"][1]==1).sum()),
            additional_repeats=int(out["additional_repeats"].sum()),background_frames=background.actual_frames,
            physical=int(out["physical_complete"].sum()),strict_both=int(acceptable.sum()),
            ambiguous=int(np.sum(out["physical_complete"]&~acceptable)),
            reasons=dict(Counter(out["profile_status"].tolist())))
        publish(fine,codes[-1],len(codes),len(codes),0,"finished",force=True,summary=summary)
        return detailed,out
