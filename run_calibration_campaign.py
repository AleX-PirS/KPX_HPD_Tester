"""Run a configured calibration experiment or process a saved campaign."""

import argparse
from dataclasses import replace
import os
import subprocess
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable,"1")

from calibration_campaign import (
    run_allinclusive, run_analysis, run_fast, run_full_all, run_full_single,
    run_neural, run_scurves, run_semifull, run_statistical, run_verification,
)
from calibration_campaign.settings import Limits, MEASUREMENT_PROFILES, MODES, Settings, full_plan
from calibration_campaign.reference import ReferencePlan

RUN = dict(zip(MODES, (run_fast,run_full_single,run_full_all,run_statistical,run_neural,
                      run_scurves,run_verification,run_semifull,run_allinclusive,run_analysis)))


def launch_monitor(path, root):
    script = Path(__file__).with_name("run_campaign_monitor.py").resolve()
    cmd = [sys.executable,str(script),"--results-dir",str(root),"--campaign",str(path)]
    options = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
               } if os.name=="nt" else {"start_new_session":True}
    log = path/"metadata"/"monitor.log"
    with log.open("ab") as output:
        return subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=output,stderr=output,**options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=(*MODES,"profiling"),help="Разово переопределить MODE")
    parser.add_argument("--source",help="Каталог исходной кампании для анализа или повторных измерений карт")
    parser.add_argument("--plan",action="store_true",help="Показать план FULL_ALL без подключения УПО")
    parser.add_argument("--results-dir",help="Корневой каталог кампаний, эталонов и результатов")
    parser.add_argument("--resume-from",help="Каталог остановленной совместимой кампании для продолжения")
    parser.add_argument("--hardware",action="store_true",help="Явно подключить УПО в режиме profiling")
    parser.add_argument("--samples",type=int,default=100,help="Кадров на серию в режиме profiling")
    parser.add_argument("--tcp-nodelay",action="store_true",help="Экспериментальный TCP_NODELAY для аппаратного profiling")
    parser.add_argument("--conservative",action="store_true",help="Отключить экспериментальную запись PX")
    parser.add_argument("--recompute-profiles",action="store_true",help="Выполнить подгонку из первичных кадров")
    parser.add_argument("--strict-reference",action="store_true",help="Эталон G=0-1023 и фиксированные повторы")
    parser.add_argument("--profile",choices=MEASUREMENT_PROFILES,help="Общий протокол измерений")
    parser.add_argument("--scurve-protocol",choices=("v04","v05"),help="Алгоритм адаптивного измерения S-кривых")
    parser.add_argument("--no-pipeline",action="store_true",help="Последовательные измерения для диагностики")
    parser.add_argument("--new-estimator",action="store_true",help="Отдельный перерасчет прежних профилей при analysis")
    parser.add_argument("--no-gui",action="store_true",help="Запуск без монитора")
    args = parser.parse_args()
    settings = Settings.from_user()
    if args.results_dir:
        settings = replace(settings,results_dir=args.results_dir)
    if args.recompute_profiles:
        settings = replace(settings,recompute_profiles=True)
    if args.conservative:
        settings = replace(settings,experimental_delta_tiles=False)
    if args.no_gui:
        settings = replace(settings,enable_live_gui=False)
    if args.profile:
        settings=replace(settings,measurement_profile=args.profile)
    if args.scurve_protocol:
        settings=replace(settings,scurve_protocol=args.scurve_protocol)
    if args.strict_reference:
        settings=replace(settings,noise_profile="strict")
    if args.no_pipeline:
        settings=replace(settings,enable_pipeline=False)
    if args.new_estimator:
        if (args.mode or settings.mode)!="analysis":
            parser.error("--new-estimator действует только при --mode analysis")
        settings=replace(settings,new_estimator=True)
    if args.plan:
        plan=ReferencePlan.from_settings(settings,Limits())
        points=len(plan.trims)*len(plan.codes)
        low=points if plan.adaptive else points*plan.repeats
        high=points*plan.repeats
        print(" | ".join(f"{c}/{i}" for c,i in full_plan()))
        if settings.noise_policy=="adaptive":
            print(f"Плановых точек на режим: {points:,}. Верхняя граница FULL_ALL без расширения "
                  f"и повторных попыток: {len(full_plan())*high:,} экспозиций.")
        else:
            print(f"Уникальных точек на режим: {points:,}. Экспозиций FULL_ALL: "
                  f"{len(full_plan())*low:,}-{len(full_plan())*high:,}, до расширения NUM.")
        return 0
    mode = args.mode or settings.mode
    try:
        if mode == "profiling":
            from calibration_campaign.profiling import profile
            if args.resume_from:
                raise ValueError("Профилирование всегда создает новую серию")
            path = profile(settings,hardware=args.hardware,samples=args.samples,
                           tcp_nodelay=args.tcp_nodelay,analysis_source=args.source)
        else:
            if args.hardware or args.tcp_nodelay:
                raise ValueError("--hardware и --tcp-nodelay действуют только в profiling")
            if args.resume_from and mode == "analysis":
                raise ValueError("Укажите источник для analysis через --source")
            path = RUN[mode](config=settings,source_path=args.source,resume_from=args.resume_from,
                             monitor=launch_monitor if settings.enable_live_gui else None)
    except KeyboardInterrupt:
        print("Прервано. Для продолжения запустите повторно с той же конфигурацией.",file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Кампания остановлена. {error}",file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
