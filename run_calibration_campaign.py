"""Run a configured calibration experiment or process a saved campaign."""

import argparse
from dataclasses import replace
import os
import signal
import subprocess
import sys
from pathlib import Path
from threading import Event

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable,"1")

from calibration_campaign import (
    run_allinclusive, run_analysis, run_fast, run_full_all, run_full_single,
    run_neural, run_scurves, run_semifull, run_statistical, run_verification,
)
from calibration_campaign.settings import Limits, MEASUREMENT_PROFILES, MODES, Settings, full_plan
from calibration_campaign.reference import ReferencePlan
from calibration_campaign.interfaces import BACKENDS, StopRequested, select_backend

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
    parser.add_argument("--backend",choices=BACKENDS,help="Аппаратный интерфейс")
    parser.add_argument("--nominal-bias",type=int,help="Номинальный код пилота, 600 для исторической уставки")
    parser.add_argument("--shutter-us",type=int,help="Время экспозиции в микросекундах")
    parser.add_argument("--legacy-pol",type=int,choices=(0,1),help="Физический POL по показаниям MGPDLab")
    parser.add_argument("--legacy-dl",type=int,choices=range(64),metavar="0..63",help="DAC_code_DL по показаниям MGPDLab")
    parser.add_argument("--confirm-legacy-settings",action="store_true",
                        help="Подтвердить Auto, длительность и указанные POL/DL в штатном MGPDLab")
    parser.add_argument("--bench",type=Path,help="Рабочая папка аппаратной приемки DIRECT")
    parser.add_argument("--direct-setup",type=Path,help="Профиль, сохраненный панелью управления")
    parser.add_argument("--authorize-direct",action="store_true",
                        help="Подтвердить завершение FAST v01 и закрытие оригинального MGPDLab")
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
    if args.nominal_bias is not None:
        settings=replace(settings,nominal_bias_lsb=args.nominal_bias)
    if args.shutter_us is not None:
        settings=replace(settings,exposure_s=args.shutter_us/1e6)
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
    if args.resume_from and not args.mode:
        from calibration_campaign.storage import read_json
        prior = read_json(Path(args.resume_from)/"metadata"/"campaign.json")
        if prior is not None:
            mode = prior["mode"]
    explicit = args.backend or ("SIMULATION" if mode == "profiling" and not args.hardware else "LEGACY")
    stop = Event()
    owner = None
    previous_signal = signal.signal(signal.SIGINT,lambda *_: stop.set())
    try:
        backend = None
        if mode != "analysis":
            if explicit.startswith("DIRECT"):
                from calibration_campaign.direct_setup import DirectSetup
                from mgpd_direct.sequence_plan import RunOptions
                if args.bench is None or not args.authorize_direct:
                    raise ValueError("Для DIRECT укажите --bench и --authorize-direct")
                setup = DirectSetup.load(args.direct_setup) if args.direct_setup else DirectSetup(options=RunOptions(mode=explicit))
                if setup.options.mode != explicit:
                    raise ValueError("Аппаратный режим файла профиля расходится с --backend")
                if args.shutter_us is not None:
                    setup = replace(setup,controls=replace(setup.controls,shutter_us=args.shutter_us))
                settings = replace(settings,exposure_s=setup.controls.shutter_us/1e6,experimental_delta_tiles=False)
                owner = select_backend(explicit,work=args.bench,authorized=True,stop=stop)
                owner.connect()
                owner.apply(setup.controls,setup.options)
                backend = owner.backend()
            elif explicit == "LEGACY":
                if args.resume_from and args.shutter_us is None:
                    from calibration_campaign.storage import read_json
                    prior = read_json(Path(args.resume_from)/"metadata"/"campaign.json", {})
                    settings = replace(settings,exposure_s=prior.get("config",{}).get("exposure_s",settings.exposure_s))
                confirmed = args.confirm_legacy_settings
                if not confirmed and sys.stdin.isatty():
                    confirmed = input(f"MGPDLab Auto, {settings.exposure_us} мкс. Подтвердите профиль вводом YES: ").strip() == "YES"
                if not confirmed:
                    raise ValueError("Подтвердите настройки MGPDLab флагом --confirm-legacy-settings")
                backend = select_backend(explicit,shutter_us=settings.exposure_us,pol=args.legacy_pol,
                                         dl=args.legacy_dl,confirmed=True,stop=stop)
            else:
                # The default offline profiling command remains compatible with v05.
                if args.backend == "SIMULATION" or mode != "profiling":
                    backend = select_backend(explicit,shutter_us=settings.exposure_us,stop=stop)
        if mode == "profiling":
            from calibration_campaign.profiling import profile
            if args.resume_from:
                raise ValueError("Профилирование всегда создает новую серию")
            path = profile(settings,hardware=args.hardware,samples=args.samples,
                           tcp_nodelay=args.tcp_nodelay,analysis_source=args.source,backend=backend)
        else:
            if args.hardware or args.tcp_nodelay:
                raise ValueError("--hardware и --tcp-nodelay действуют только в profiling")
            if args.resume_from and mode == "analysis":
                raise ValueError("Укажите источник для analysis через --source")
            path = RUN[mode](config=settings,backend=backend,source_path=args.source,resume_from=args.resume_from,
                             monitor=launch_monitor if settings.enable_live_gui else None)
        if owner is not None:
            backend.record_result("complete",path)
            owner.close()
            owner = None
    except (KeyboardInterrupt, StopRequested):
        print("Прервано. Для продолжения запустите повторно с той же конфигурацией.",file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Кампания остановлена. {error}",file=sys.stderr)
        return 1
    finally:
        if owner is not None:
            try:
                owner.close()
            except (OSError, RuntimeError, ValueError) as error:
                print(f"Подтверждение состояния DIRECT: {error}",file=sys.stderr)
        signal.signal(signal.SIGINT,previous_signal)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
