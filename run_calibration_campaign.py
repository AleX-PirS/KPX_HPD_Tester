"""Run a configured calibration experiment or process a saved campaign."""

import argparse
from dataclasses import replace
import sys

from calibration_campaign import (
    run_allinclusive, run_analysis, run_fast, run_full_all, run_full_single,
    run_neural, run_scurves, run_semifull, run_statistical, run_verification,
)
from calibration_campaign.settings import MODES, Settings, full_plan

RUN = dict(zip(MODES, (run_fast,run_full_single,run_full_all,run_statistical,run_neural,
                      run_scurves,run_verification,run_semifull,run_allinclusive,run_analysis)))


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
    args = parser.parse_args()
    settings = Settings.from_user()
    if args.results_dir:
        settings = replace(settings,results_dir=args.results_dir)
    if args.recompute_profiles:
        settings = replace(settings,recompute_profiles=True)
    if args.conservative:
        settings = replace(settings,experimental_delta_tiles=False)
    if args.plan:
        per_mode = 32*1024*settings.full_repeats
        print(" | ".join(f"{c}/{i}" for c,i in full_plan()))
        print(f"Эталонных групповых экспозиций: {len(full_plan())*per_mode:,}. "
              f"Индивидуальных отсчетов до применения маски: {len(full_plan())*per_mode*512:,}.")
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
            path = RUN[mode](config=settings,source_path=args.source,resume_from=args.resume_from)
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
