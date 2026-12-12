"""Scenario duration with independent exposure, transport, storage and analysis terms."""

import argparse
import json
from pathlib import Path

# Counts from the v01 audit, sections 6.1 and 6.3. Adaptive entries are scenarios.
# N, P, Q, PX commits beyond initialization, explicit settling seconds, new references.
PLANS = {
    "fast": (79965,40466397,41300000,793,43.9,0),
    "full_single": (395664,202580000,204860000,198,201.9,6),
    "full_all": (1186992,607740000,614590000,594,605.7,18),
    "statistical": (447648,212260000,214870000,390,222.2,6),
    "neural": (490848,217450000,220300000,534,238.1,6),
    "verification": (14844,7600000,7700000,57,6.1,0),
    "scurves": (140484,5470000,6310000,109,81.3,0),
    "semifull": (704285,127300000,131790000,1293,387.7,2),
    "allinclusive": (4037373,768790000,792780000,4123,2181.7,18),
    "analysis": (0,0,0,0,0.,0),
}
REFERENCE_SHOTS = 32 * 1024 * 2
REFERENCE_PIXELS = REFERENCE_SHOTS * 512
REFERENCE_COMMANDS = REFERENCE_PIXELS + 4*REFERENCE_SHOTS + 3*32*1024 + 32*513
REFERENCE_SETTLE = 32*1024*.001 + 32*.010

# Scenario inputs from the v04 synthetic measurements. Scans with more
# unresolved pixels can have a substantially different cost.
V04_FAST = (56225,19662767,48504,794)
V04_VERIFICATION = (34749/3,10323807/3,32561/3,141/3)
V04_REFERENCE = (4326,2356628/4898,32)
V04_PILOT = (174,86552,143,3)
V04_SIGNALS = {
    "all": (315*3,35280*4*3,1),
    "tile_2x2": (1256*3,35280*4*3,4),
    "tile_4x4": (4966*3,35280*4*3,16),
    "tile_8x8": (18479*3,35276*4*3,64),
}
SIGNAL_MAPS = {"scurves":6,"semifull":28,"allinclusive":216}


def estimate(mode, *, pixel_ms=.25, other_ms=.25, shot_ms=20., commit_ms=.25,
             sqlite_ms=.5, decode_ms=.002, analysis_s=0., profiling_ms=0.,
             error_rate=0., recovery_s=1., reused=0):
    # shot_ms already includes the nominal exposure and internal UPO latency.
    n,p,q,c,settle,refs = PLANS[mode]
    if not 0 <= reused <= refs:
        raise ValueError(f"{mode}: число повторно используемых эталонов от 0 до {refs}")
    if min(pixel_ms,other_ms,shot_ms,commit_ms,sqlite_ms,decode_ms,analysis_s,profiling_ms,
           error_rate,recovery_s)<0 or error_rate>1:
        raise ValueError("Допустимы неотрицательные длительности и частота отказов 0-1")
    n -= reused*REFERENCE_SHOTS
    p -= reused*REFERENCE_PIXELS
    q -= reused*REFERENCE_COMMANDS
    c = max(0,c-reused*32)
    settle = max(0,settle-reused*REFERENCE_SETTLE)
    other = max(0,q-n-p-c)
    terms = dict(shot_s=n*shot_ms/1000,pixels_s=p*pixel_ms/1000,other_commands_s=other*other_ms/1000,
                 commits_s=c*commit_ms/1000,settle_s=settle,sqlite_s=n*sqlite_ms/1000,
                 decode_s=p*decode_ms/1000,analysis_s=analysis_s,profiling_s=n*profiling_ms/1000,
                 modeled_recovery_s=n*error_rate*recovery_s)
    return dict(frames=n,pixel_requests=p,other_commands=other,px_commits=c,
                reused_references=reused,terms=terms,total_hours=sum(terms.values())/3600)


def estimate_v03(mode, *, p_positive=.35, anchor_extra=0, anchor_p=None, reused=0,
                 reference_points=11232, gui_overhead=0., **options):
    n_refs=PLANS[mode][-1]
    if not 0<=reused<=n_refs:
        raise ValueError("Недопустимое число переиспользуемых эталонов")
    if not 0<=p_positive<=1 or not 0<=anchor_extra<=673 or reference_points<1:
        raise ValueError("Проверьте число точек и долю первых положительных кадров")
    anchor_p=p_positive if anchor_p is None else anchor_p
    if not 0<=anchor_p<=1 or gui_overhead<0:
        raise ValueError("Некорректная поправка расширения или GUI")
    base=estimate(mode,reused=n_refs,**options)
    total_new=n_refs-reused
    frames=(reference_points*(1+p_positive)+anchor_extra*(1+anchor_p))*total_new
    pixel=frames*512
    focus=(reference_points+anchor_extra)*total_new
    extra=3*focus+3*frames+512*32*total_new
    commits=32*total_new
    terms=dict(shot_s=frames*options.get("shot_ms",20.)/1000,
               pixels_s=pixel*options.get("pixel_ms",.25)/1000,
               other_commands_s=extra*options.get("other_ms",.25)/1000,
               commits_s=commits*options.get("commit_ms",.25)/1000,
               settle_s=focus*.001+commits*.010,
               sqlite_s=frames*options.get("sqlite_ms",.5)/1000,
               decode_s=pixel*options.get("decode_ms",.002)/1000,
               profiling_s=frames*options.get("profiling_ms",0.)/1000,
               modeled_recovery_s=frames*options.get("error_rate",0.)*options.get("recovery_s",1.))
    base["frames"]+=frames
    base["pixel_requests"]+=pixel
    base["other_commands"]+=extra
    base["px_commits"]+=commits
    for term,val in terms.items():
        base["terms"][term]+=val
    base["terms"]["gui_scenario_s"]=gui_overhead*(sum(base["terms"].values())-base["terms"]["analysis_s"])
    base.update(total_hours=sum(base["terms"].values())/3600,reused_references=reused,
                new_references=total_new,reference_exposures=frames,p_positive=p_positive,
                extra_anchor_points_per_reference=anchor_extra)
    return base


def measured_options(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["backend"] != "hardware":
        raise ValueError("Для аппаратной модели требуются результаты аппаратного profiling")
    commands=report["commands"]
    times=report["intervals"]
    pixel=commands.get("fixed_full/GET_PIXEL")
    shot=commands.get("fixed_full/GET_SHOT")
    if not pixel or not shot:
        raise ValueError("Для модели не хватает измерений GET_SHOT и GET_PIXEL")
    values = dict(pixel_ms=1000*pixel["mean_s"],shot_ms=1000*shot["mean_s"])
    for kind,key in (("commit_ms","vary_tiles/WRITE_TO_CHIP"),("other_ms","fixed_full/SET_FCLK")):
        if key in commands:
            values[kind] = 1000*commands[key]["mean_s"]
    sqlite = ("sqlite_started","blob_compress","sqlite_write","sqlite_commit")
    values["sqlite_ms"] = 1000*sum(times.get(f"fixed_full/{p}",{}).get("mean_s",0.) for p in sqlite)
    if "fixed_full/counter_decode" in times and shot["n"]:
        n_pixel = pixel["n"]/shot["n"]
        values["decode_ms"] = 1000*times["fixed_full/counter_decode"]["mean_s"]/n_pixel
    return values


def estimate_v04(mode, *, injection="all", reused=0, p_positive=.35, anchor_extra=0,
                 reference_points=V04_REFERENCE[0], reference_group=V04_REFERENCE[1],
                 signal_maps=None, signal_frames_per_map=None, signal_reads_per_map=None,
                 pixel_ms=.25, other_ms=.25, shot_ms=20., commit_ms=.25, sqlite_ms=.5,
                 decode_ms=.002, analysis_s=0., profiling_ms=0., error_rate=0., recovery_s=1.,
                 sync_ms=.15, background_ms=.675, overlap=.03, gui_overhead=0.):
    refs=PLANS[mode][-1]
    if not 0<=reused<=refs or not 0<=p_positive<=1 or not 0<=anchor_extra<=673:
        raise ValueError("Недопустимый сценарий эталона")
    if (not 0<=overlap<=1 or not 0<=error_rate<=1 or not 1<=reference_group<=512
        or not 1<=reference_points<=11232 or min(sync_ms,background_ms,gui_overhead,pixel_ms,other_ms,
            shot_ms,commit_ms,sqlite_ms,decode_ms,analysis_s,profiling_ms,recovery_s)<0):
        raise ValueError("Недопустимый параметр модели времени v04")
    frames=reads=writes=map_commits=signal_commits=0.

    def add(source, weight=1):
        nonlocal frames,reads,writes,map_commits
        n,p,g,m=source
        frames+=n*weight
        reads+=p*weight
        writes+=g*weight
        map_commits+=m*weight

    if mode in ("fast","semifull","allinclusive"):
        add(V04_FAST)
    if mode=="verification":
        add(V04_VERIFICATION)
    active=refs-reused
    g=reference_points+anchor_extra
    n=g*(1+p_positive)
    p=reference_points*(1+p_positive)*reference_group+anchor_extra*(1+p_positive)*512
    add((n,p,g,V04_REFERENCE[2]),active)
    if mode in ("full_single","full_all"):
        add(V04_PILOT,active)
    if mode in ("statistical","neural","semifull","allinclusive"):
        # Compare model workloads with the v01 plan after excluding full
        # references and any separately accounted signal/FAST stages.
        n0,p0,_,m0,_,ref0=PLANS["neural" if mode!="statistical" else "statistical"]
        factor=(refs/6)*.8
        add((n0-ref0*REFERENCE_SHOTS,p0-ref0*REFERENCE_PIXELS,(n0-ref0*REFERENCE_SHOTS)*.55,
             max(0,m0-ref0*32)),factor)
    if mode in SIGNAL_MAPS:
        maps=SIGNAL_MAPS[mode] if signal_maps is None else signal_maps
        sg,sp,phases=V04_SIGNALS[injection]
        sg=sg if signal_frames_per_map is None else signal_frames_per_map
        sp=sp if signal_reads_per_map is None else signal_reads_per_map
        if min(sg,sp,maps)<0:
            raise ValueError("Недопустимый сценарий инжекции")
        add((sg,sp,sg*.7,0),maps)
        signal_commits=phases*maps
        if mode=="scurves":
            add(V04_PILOT,maps)
    else:
        maps=0
    other=3*frames+3*writes+512*(map_commits+signal_commits)
    terms=dict(shot_s=frames*shot_ms/1000,pixels_s=reads*pixel_ms/1000,
        other_commands_s=other*other_ms/1000,commits_s=(map_commits+signal_commits)*commit_ms/1000,
        settle_s=writes*.001+(map_commits+signal_commits)*.010,
        sqlite_s=frames*sqlite_ms/1000,decode_s=reads*decode_ms/1000,
        critical_compute_s=frames*sync_ms/1000,background_compute_s=frames*background_ms/1000,
        profiling_s=frames*profiling_ms/1000,modeled_recovery_s=frames*error_rate*recovery_s,
        analysis_s=analysis_s)
    terms["hidden_by_hardware_s"]=-min(terms["background_compute_s"]*overlap,
                                      terms["shot_s"]+terms["pixels_s"]+terms["other_commands_s"])
    terms["gui_scenario_s"]=gui_overhead*(sum(terms.values())-analysis_s)
    return dict(frames=round(frames),pixel_requests=round(reads),other_commands=round(other),
                total_command_estimate=round(frames+reads+other+map_commits+signal_commits),
                px_commits=round(map_commits+signal_commits),threshold_writes=round(writes),
                terms=terms,total_hours=sum(terms.values())/3600,signal_maps=maps,injection=injection,
                reference_exposures=round(n*active),reused_references=reused,
                scenario="synthetic_observation_counts_plus_assumed_latency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=PLANS)
    parser.add_argument("--reuse",type=int,default=0,help="Число готовых эталонов для указанного режима")
    parser.add_argument("--profile",type=Path,help="JSON аппаратного профилирования")
    parser.add_argument("--parameters",type=Path,help="JSON с пользовательскими параметрами модели")
    parser.add_argument("--protocol",choices=("adaptive","bounded","strict"),default="adaptive")
    parser.add_argument("--injection",choices=V04_SIGNALS,default="all")
    parser.add_argument("--positive",type=float,default=.35,help="Доля первых кадров с откликом")
    parser.add_argument("--anchor-extra",type=int,default=0,help="Число дополнительных кодов G при NUM=16")
    parser.add_argument("--gui-overhead",type=float,default=0.,help="Относительная надбавка GUI, например 0.01")
    args = parser.parse_args()
    if args.reuse and not args.mode:
        parser.error("--reuse требует --mode")
    values = measured_options(args.profile) if args.profile else {}
    if args.parameters:
        values.update(json.loads(args.parameters.read_text(encoding="utf-8")))
    modes = (args.mode,) if args.mode else PLANS
    if args.protocol=="strict":
        result={mode:estimate(mode,reused=args.reuse,**values) for mode in modes}
    elif args.protocol=="bounded":
        result={mode:estimate_v03(mode,reused=args.reuse,p_positive=args.positive,
                                  anchor_extra=args.anchor_extra,gui_overhead=args.gui_overhead,
                                  **values) for mode in modes}
    else:
        options=dict(reused=args.reuse,p_positive=args.positive,anchor_extra=args.anchor_extra,
                     gui_overhead=args.gui_overhead,injection=args.injection)
        options.update(values)
        result={mode:estimate_v04(mode,**options) for mode in modes}
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
