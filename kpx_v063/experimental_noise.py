"""Temporary operator-only experiments for v7.4c. Not part of science campaigns.

All coordinates here are row, column. A failure at an unqualified clock uses
normal QuickOwner fail-closed recovery. Never retry a failed physical shot.
"""
from dataclasses import asdict, replace
from pathlib import Path
import csv
import json
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from calibration_campaign.settings import Limits, SPECS, prepare
from calibration_campaign.storage import write_json
from calibration_campaign.scans import Profile, legacy_noise_features, STATUS_LABELS, FIT_OK
from mgpd_direct.kpx import Controls
from mgpd_direct.matrix import COUNTERS, index, update_mifi
from mgpd_direct.protocol import SpiClocks, SafetyError, Opcode
from mgpd_direct.sequence_plan import ClockPlan, BIAS, kipix_target
from .check import get_settings
from .session import BASE, FULL_FAST
from .spatial import OWNED, image_for

REFERENCE = Path(__file__).with_name('experimental_pixels.json')
CLOCK_PAIRS = ((1,5), (5,25), (10,50), (20,100))  # SCLK, FCLK MHz
DL_VALUES = (16,63)
EXPOSURES_US = (10000,5000,2000)
DL_GRID = tuple(range(464,561))
REPEATS = 2
SIGNAL_GRID = (540,560,580,600)


def reference_pixels(masked=()):
    doc = json.loads(REFERENCE.read_text(encoding='utf-8'))
    masked = {(r,c) for c,r in masked}  # science uses column,row
    rows = [p for p in doc['pixels'] if (p['row'],p['column']) not in masked]
    if not rows or len({(p['row'],p['column']) for p in rows}) != len(rows):
        raise ValueError('Нет корректных опорных пикселей после учета постоянной маски')
    if any((p['row'],p['column']) not in OWNED or not 20 <= p['center_code'] <= 1003 for p in rows):
        raise ValueError('Некорректный список опорных пикселей')
    return doc, rows


def clock_grid(rows):
    return tuple(sorted({g for p in rows for g in range(p['center_code']-20,p['center_code']+21)}))


def clock_options(sclk,fclk):
    if (sclk,fclk) not in CLOCK_PAIRS:
        raise ValueError('Непредусмотренная экспериментальная пара частот')
    # Fixed FCLK in all frame phases, no CFG write at experimental rates.
    return replace(FULL_FAST,clocks=ClockPlan(fclk,fclk,fclk,100,SpiClocks(sclk,sclk,sclk),fclk))


def _finite(x):
    x=float(x)
    return x if np.isfinite(x) else None


def _csv(path, rows):
    if not rows:
        return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def features(codes,counts,sat,pixels,voltage,exposure_us,centers=None):
    """Use same frozen v05 fit for code and calibrated voltage; no inferred zeros.
    The clock experiment fits only each pixel's own +/-20 window.
    """
    codes=np.asarray(codes,dtype=int)
    counts=np.asarray(counts,dtype=float); sat=np.asarray(sat,dtype=bool)
    result=[]
    for i,(r,c) in enumerate(pixels):
        keep=np.ones(len(codes),bool) if centers is None else abs(codes-centers[(r,c)])<=20
        g=codes[keep]; n=counts[keep,:,i:i+1].copy(); clipped=sat[keep,:,i:i+1]
        n[n<0]=np.nan
        pc=Profile(g,g.astype(float),n,clipped)
        pv=Profile(g,voltage[g],n,clipped)
        f=legacy_noise_features(pc); v=legacy_noise_features(pv)
        usable=np.isfinite(n)&~clipped
        nvalid=int(usable.sum()); invalid=int((~np.isfinite(n)).sum()); saturation=int(clipped.sum())
        means=pc.aggregate()[0][:,0]; good=np.isfinite(means)
        peak_idx=int(np.argmax(np.where(good,means,-np.inf))) if good.any() else None
        peak_code=int(g[peak_idx]) if peak_idx is not None and means[peak_idx]>0 else None
        # All 41 requested points and repeats must be acquired for an eligible strict result.
        full=bool(np.all(usable) and (centers is None or len(g)==41))
        status=STATUS_LABELS[int(f['status'][0])]
        strict=bool(full and int(f['status'][0])==FIT_OK and int(v['status'][0])==FIT_OK)
        result.append(dict(row=r,column=c,reference_code=None if centers is None else centers[(r,c)],
            first_code=int(g[0]),last_code=int(g[-1]),points=len(g),valid_samples=nvalid,
            invalid_samples=invalid,saturated_samples=saturation,peak_code=peak_code,
            peak_rate_hz=_finite(means[peak_idx]*1e6/exposure_us) if peak_code is not None else None,
            center_code=_finite(f['center'][0]),sigma_code=_finite(f['width'][0]),
            fwhm_code=_finite(2.354820045*f['width'][0]),center_mv=_finite(v['center'][0]),
            sigma_mv=_finite(v['width'][0]),fwhm_mv=_finite(2.354820045*v['width'][0]),
            r2=_finite(v['r2'][0]),fit_status=status,voltage_fit_status=STATUS_LABELS[int(v['status'][0])],
            strict_complete=strict,edge_peak=bool(peak_code in (int(g[0]),int(g[-1])))))
    return result


def _plot(path,codes,counts,sat,pixels,centers,exposure):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    f=Figure(figsize=(11,8),layout='constrained');FigureCanvasAgg(f)
    ax=f.subplots(4,4).ravel()
    for a,(r,c) in zip(ax,pixels):
        i=pixels.index((r,c)); g=np.asarray(codes); n=counts[:,:,i].astype(float); s=sat[:,:,i]
        keep=abs(g-centers[(r,c)])<=20 if centers else np.ones(len(g),bool)
        n[(n<0)|s]=np.nan
        for j in range(n.shape[1]): a.plot(g[keep],n[keep,j]*1e6/exposure,'.-',ms=2,lw=.7)
        bad=np.any(s,axis=1)&keep
        a.scatter(g[bad],np.full(bad.sum(),65534*1e6/exposure),marker='x',color='red',s=12)
        a.set_title(f'R{r} C{c}',fontsize=9);a.set_xlabel('GLOBAL',fontsize=8);a.set_ylabel('counts/s',fontsize=8)
    for a in ax[len(pixels):]:a.set_visible(False)
    f.savefig(path,dpi=130)


def _run(owner,settings,kind,controls,notify):
    if kind not in ('dl_exposure','clock_noise'):
        raise ValueError('unknown temporary experiment')
    if controls.pol!=0:
        raise ValueError('Эксперимент использует только POL=0, как в опорных данных')
    if kind=='clock_noise' and controls.shutter_us not in EXPOSURES_US:
        raise ValueError('Для частотного теста выберите экспозицию 2, 5 или 10 мс')
    cfg=get_settings(settings,shutter_us=10000)
    limits=Limits();prep=prepare(cfg,limits);spec=SPECS['CMP_D'];upper=prep['upper']['CMP_D']
    if int(upper)!=1023:
        raise ValueError('Верхний порог CD отличается от исторического пилота (1023)')
    source,rows=reference_pixels(prep['masked'])
    sample=tuple((p['row'],p['column']) for p in rows); centers={(p['row'],p['column']):p['center_code'] for p in rows}
    mask={(r,c) for c,r in prep['masked']}; all_pixels=tuple(p for p in OWNED if p not in mask)
    grid=clock_grid(rows) if kind=='clock_noise' else DL_GRID
    pairs=(*CLOCK_PAIRS,CLOCK_PAIRS[0])  # final reference checks drift
    total=(len(grid)*REPEATS*len(pairs) if kind=='clock_noise' else
           len(grid)*REPEATS*len(DL_VALUES)*len(EXPOSURES_US)+len(DL_VALUES)*len(SIGNAL_GRID)*REPEATS*2)
    initial=Controls(0,controls.dac_code_dl if kind=='clock_noise' else 16,controls.shutter_us if kind=='clock_noise' else 10000)
    owner.apply(initial,FULL_FAST)
    with owner._manual():
        def work(engine):
            path=owner._out/'temporary_experiments'/kind;path.mkdir(parents=True,exist_ok=False)
            started=perf_counter();frames=0
            report=dict(version='v7.4c',temporary=True,kind=kind,state='running',planned_frames=total,
                confirmed_frames=0,profile=dict(pol=0,num=16,bias=300,gain=4,upper=int(upper),channel='CD'),
                clocks_measured=False,server_memory_fix_verified=False,reference_pixels=rows,groups=[],
                working_cfg=engine.snapshot.digest,source=engine.origin,restored=False)
            write_json(path/'reference_pixels.json',source)
            write_json(path/'calibration.json',prep['document'])
            def save():
                report.update(confirmed_frames=frames,elapsed_s=perf_counter()-started)
                write_json(path/'report.json',report)
            save()
            def stopped():return owner.stop is not None and owner.stop.is_set()
            def message(s):
                if notify:notify(f'{s} · {frames}/{total}')
            def dacs(changes):
                current=engine.expected_kipix
                engine.apply_kipix(expected=current,target=kipix_target(current,changes))
            def set_image(pixels,inject=()):
                # CFG stays on validated 5 MHz SCLK and 100 MHz configure FCLK.
                engine.switch_options(FULL_FAST); engine._set_frequency(FULL_FAST.clocks.configure)
                im=image_for(engine.snapshot,pixels)
                if inject:
                    im=im.update_owned({p:update_mifi(im.words[index(*p)],TST_EN=1) for p in inject})
                if not im.preserves_other_half(engine.snapshot):raise SafetyError('NIISI CFG changed')
                engine.staged=im;engine.commit();engine.clock.sleep(limits.map_settle_s)
            def analog():
                engine.set_scientific_vb5();dacs({BIAS:300,**spec.fixed_threshold_codes(upper)})
                engine.clock.sleep(limits.mode_settle_s)
            def set_dl(dl):
                engine.switch_options(BASE);owner._restore_measurement(engine)
                engine.set_manual_dl(dl);engine.switch_options(FULL_FAST);analog()
            def set_pair(sclk,fclk):
                # Clock rates are changed only at a known idle boundary, using
                # safe SPI before switching transport to the trial rates.
                engine._manual_idle();engine.switch_options(BASE);engine._set_frequency(fclk)
                engine.switch_options(clock_options(sclk,fclk));engine.clock.sleep(limits.mode_settle_s)
                engine._manual_idle()
                if engine.transport.spi_read(Opcode.READ_ARRAY,0x8000,60)!=engine.expected_kipix:
                    raise SafetyError('KIPIX readback differs at trial SCLK')
            def acquire_group(label,dl,exposure,pixels,codes,*,pair=None,signal_test=False):
                nonlocal frames
                group=dict(name=label,dl=dl,exposure_us=exposure,codes=list(codes),repeats=REPEATS,
                    pixels=len(pixels),clocks=asdict(engine.plan.clocks),signal_test=signal_test,
                    state='running',frames=0)
                if pair:group.update(sclk_mhz=pair[0],fclk_mhz=pair[1])
                report['groups'].append(group);save()
                engine.authorize_exposure(exposure)
                nrep=REPEATS*(2 if signal_test else 1)
                data=np.full((len(codes),nrep,len(pixels)),-1,np.int32);sat=np.zeros(data.shape,bool)
                raw=np.zeros(data.shape,np.uint16);present=np.zeros((len(codes),nrep),bool)
                group_start=perf_counter()
                try:
                    with (path/(label+'_frames.csv')).open('w',newline='',encoding='utf-8') as file:
                        writer=csv.writer(file);writer.writerow(['global_code','repeat','stimulus','attempt_id','host_seconds','icr_ready','icr_after']);file.flush()
                        for gi,g in enumerate(codes):
                            if stopped():break
                            dacs({spec.threshold_dac:g});engine.clock.sleep(cfg.threshold_settling_s)
                            for j in range(nrep):
                                if stopped():break
                                if pair and engine.installed_digest!=engine.staged.digest:
                                    raise SafetyError('Экспериментальная частота не допускает повторную запись CFG')
                                stim=bool(signal_test and j%2)
                                message(f'{label} GLOBAL={g} повтор {j+1}/{nrep}')
                                engine.point=f'{label}/G{g}/{j}'
                                frame=engine.acquire(stimulus=stim,duration_us=exposure)
                                owner._completed_frames+=1;frames+=1;group['frames']+=1
                                for i,(r,c) in enumerate(pixels):
                                    value,s=frame.count(COUNTERS[0],r,c)
                                    raw[gi,j,i]=frame.raw(COUNTERS[0],r,c);data[gi,j,i]=-1 if value is None else value;sat[gi,j,i]=s
                                present[gi,j]=True
                                writer.writerow([g,j//2 if signal_test else j,int(stim),frame.metadata['attempt_id'],frame.metadata.get('host_monotonic_seconds'),frame.metadata['icr_ready'],frame.metadata['icr_after']]);file.flush()
                            save()
                    group['state']='complete' if present.all() else 'stopped'
                except BaseException:
                    group['state']='failed';raise
                finally:
                    group['elapsed_s']=perf_counter()-group_start
                    np.savez_compressed(path/(label+'.npz'),codes=np.asarray(codes),pixels=np.asarray(pixels),count=data,saturated=sat,raw=raw,present=present)
                    save()
            try:
                if kind=='clock_noise':
                    analog();set_image(sample)
                    for i,(s,f) in enumerate(pairs):
                        if stopped():break
                        label=f'clock_{i+1}_{s}_{f}'
                        set_pair(s,f)
                        acquire_group(label,initial.dac_code_dl,initial.shutter_us,sample,grid,pair=(s,f))
                else:
                    for dl in DL_VALUES:
                        if stopped():break
                        set_dl(dl);set_image(all_pixels)
                        for us in EXPOSURES_US:
                            if stopped():break
                            acquire_group(f'dl{dl}_{us}us',dl,us,all_pixels,grid)
                        if stopped():break
                        # Known calibrated 80 mV reference pair; same selected pixels,
                        # same mask and exposure for paired dark/injection samples.
                        pulse=prep['pulses'][cfg.scurve_amplitudes_mv.index(80)]
                        dacs({k:int(pulse[k]) for k in ('DAC_TST_REF1','DAC_TST_REF2')})
                        engine.clock.sleep(limits.pulse_settle_s);set_image(sample,inject=sample)
                        acquire_group(f'dl{dl}_injection',dl,10000,sample,SIGNAL_GRID,signal_test=True)
                message('Восстановление штатного профиля')
                owner._finish_stock(engine);owner._config=None
                report.update(state='stopped' if stopped() else 'complete',restored=True);save()
            except BaseException as e:
                report.update(state='failed',error=str(e));save();raise
            return path,report
        path,report=owner._call(work)
    # No hardware operations in postprocessing. Raw frames and checkpoints
    # survive analysis failure; a plot error must not trigger hardware recovery.
    try:
        analyze(path,report,prep['voltage']['CMP_D'],centers)
    except Exception as e:
        report['analysis_error']=str(e);write_json(path/'report.json',report)
    return report,owner._out


def analyze(path,report,voltage,centers):
    rows=[];signals=[];summary=[]
    for group in report['groups']:
        if group['state']!='complete':continue
        with np.load(path/(group['name']+'.npz')) as z:
            codes=z['codes'];pixels=tuple(map(tuple,z['pixels'].tolist()));n=z['count'];sat=z['saturated']
        if group['signal_test']:
            for i,(r,c) in enumerate(pixels):
                for j,g in enumerate(codes):
                    valid=(n[j,:,i]>=0)&~sat[j,:,i];pairs=valid[::2]&valid[1::2]
                    net=(n[j,1::2,i]-n[j,::2,i])[pairs]
                    signals.append(dict(group=group['name'],dl=group['dl'],row=r,column=c,global_code=int(g),
                        valid_pairs=int(pairs.sum()),net_counts=float(net.mean()) if len(net) else None,
                        exposure_us=10000,nominal_injections=1000,actual_injections=None))
            continue
        ref=centers if report['kind']=='clock_noise' else None
        f=features(codes,n,sat,pixels,voltage,group['exposure_us'],ref)
        for v in f: rows.append(dict(group=group['name'],dl=group['dl'],exposure_us=group['exposure_us'],
              sclk_mhz=group.get('sclk_mhz',5),fclk_mhz=group.get('fclk_mhz',25),**v))
        strict=[v for v in f if v['strict_complete']]
        summary.append(dict(group=group['name'],pixels=len(f),strict_count=len(strict),
            saturated_pixels=sum(v['saturated_samples']>0 for v in f),invalid_pixels=sum(v['invalid_samples']>0 for v in f),
            saturated_samples=sum(v['saturated_samples'] for v in f),
            valid_samples=sum(v['valid_samples'] for v in f),
            invalid_samples=sum(v['invalid_samples'] for v in f),
            median_peak_rate_hz=float(np.median([v['peak_rate_hz'] for v in f if v['peak_rate_hz'] is not None])) if any(v['peak_rate_hz'] is not None for v in f) else None,
            median_sigma_mv=float(np.median([v['sigma_mv'] for v in strict])) if strict else None,
            median_center_code=float(np.median([v['center_code'] for v in strict])) if strict else None,
            seconds_per_frame=group['elapsed_s']/group['frames']))
        try:
            if report['kind']=='clock_noise':_plot(path/(group['name']+'.png'),codes,n,sat,pixels,ref,group['exposure_us'])
            else:
                ps=tuple(p for p in centers if p in pixels);ix=[pixels.index(p) for p in ps]
                _plot(path/(group['name']+'.png'),codes,n[:,:,ix],sat[:,:,ix],ps,None,group['exposure_us'])
        except Exception as e:
            report.setdefault('plot_errors',[]).append(dict(group=group['name'],error=str(e)))
    _csv(path/'noise_features.csv',rows);_csv(path/'signal_pairs.csv',signals);_csv(path/'summary.csv',summary)
    # Matched-pixel changes only, never compare different strict-fit populations.
    from itertools import combinations
    complete_groups=[x['group'] for x in summary]
    by_group={name:{(v['row'],v['column']):v for v in rows if v['group']==name and v['strict_complete']} for name in complete_groups}
    if report['kind']=='clock_noise':
        comparisons=[('clock_1_1_5',name) for name in complete_groups if name!='clock_1_1_5']
        if 'clock_5_1_5' in complete_groups:
            comparisons.extend(('clock_5_1_5',name) for name in complete_groups if name not in ('clock_1_1_5','clock_5_1_5'))
    else:
        comparisons=list(combinations(complete_groups,2))
    delta=[];paired=[]
    for base_name,name in comparisons:
        base=by_group.get(base_name,{});current=by_group.get(name,{})
        values=[]
        for p in sorted(base.keys()&current.keys()):
            old,v=base[p],current[p]
            item=dict(group=name,reference=base_name,row=p[0],column=p[1],
                delta_center_code=v['center_code']-old['center_code'],delta_center_mv=v['center_mv']-old['center_mv'],
                delta_sigma_mv=v['sigma_mv']-old['sigma_mv'],sigma_ratio=v['sigma_mv']/old['sigma_mv'])
            values.append(item);delta.append(item)
        paired.append(dict(group=name,reference=base_name,matched_strict_pixels=len(values),
            median_delta_center_mv=float(np.median([v['delta_center_mv'] for v in values])) if values else None,
            median_abs_delta_center_mv=float(np.median([abs(v['delta_center_mv']) for v in values])) if values else None,
            median_sigma_ratio=float(np.median([v['sigma_ratio'] for v in values])) if values else None))
    _csv(path/'paired_deltas.csv',delta);_csv(path/'paired_summary.csv',paired)
    report['summary']=summary;report['paired_results']=len(delta);write_json(path/'report.json',report)


def run_dl_exposure(owner,settings,controls,notify=None):
    return _run(owner,settings,'dl_exposure',controls,notify)


def run_clock_noise(owner,settings,controls,notify=None):
    return _run(owner,settings,'clock_noise',controls,notify)


def archive_experiment(folder,kind):
    folder=Path(folder);archive=folder.parent/(folder.name+'-v7.4c-'+kind+'.zip')
    with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder).as_posix())
    return archive
