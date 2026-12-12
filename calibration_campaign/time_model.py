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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=PLANS)
    parser.add_argument("--reuse",type=int,default=0,help="Число готовых эталонов для указанного режима")
    parser.add_argument("--profile",type=Path,help="JSON аппаратного профилирования")
    parser.add_argument("--parameters",type=Path,help="JSON с пользовательскими параметрами модели")
    parser.add_argument("--protocol",choices=("adaptive","strict"),default="adaptive")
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
    else:
        result={mode:estimate_v03(mode,reused=args.reuse,p_positive=args.positive,
                                  anchor_extra=args.anchor_extra,gui_overhead=args.gui_overhead,
                                  **values) for mode in modes}
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
