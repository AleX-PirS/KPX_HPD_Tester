"""Plan, run, resume, and report a backend comparison."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
from threading import Event

from calibration_campaign.direct_setup import DirectSetup
from calibration_campaign.interfaces import StopRequested
from calibration_campaign.settings import PIXELS, ROOT
from calibration_campaign.storage import digest, fresh_id, read_json, sha256
from mgpd_direct.probes import FEATURES
from .acquire import Study, run_next, run_pilot, stock_profile
from .demo import Synthetic
from .plan import Criteria, PHYSICAL, PROFILES, budget, build, fixture_anchors, preflight
from .report import render


def options(parser, extended=True):
    parser.add_argument("--profile",choices=PROFILES,default="QUICK")
    parser.add_argument("--direct",choices=PHYSICAL[1:],nargs="+",help="Сравниваемые прямые интерфейсы")
    if extended:
        parser.add_argument("--feature",choices=tuple(x for x in FEATURES if x!="25_5"),action="append",default=[])
    parser.add_argument("--pattern",choices=("all","tile_2x2","tile_4x4","tile_8x8"),default="all")
    parser.add_argument("--group",type=int,default=0)


def create_study(path,profile, *, pilot, work, comparison=None, pattern="all", group=0,
                 features=(), accept=False, criteria=None):
    if pilot is None:
        raise ValueError("Сначала выполните штатный пилот LEGACY и выберите pilot.json")
    _,_,prep,common=preflight(pattern=pattern,group=group)
    doc=read_json(Path(pilot))
    if (not doc or doc.get("origin")!="hardware" or doc.get("common_sha256")!=digest(common)
            or sha256(Path(pilot).parent/"raw/campaign.sqlite")!=doc.get("raw_sha256")):
        raise ValueError("Пилот относится к другому физическому профилю или его SQLite изменилась")
    stock=stock_profile(work)
    if stock!=doc["stock"]:
        raise ValueError("Согласованный снимок приема не совпадает с пилотом LEGACY")
    supplied=criteria or Criteria(accepted=accept)
    plan=build(profile,common,doc["anchors"],comparison=comparison,origin="hardware",criteria=supplied,
               options=features,evidence=dict(stock=stock,pilot_sha256=sha256(pilot),pilot=doc))
    return Study.create(path,plan,prep)


def demo_study(path,profile="QUICK", *, comparison=None, full=False, features=()):
    pixels=None if full else tuple((c,r) for c,r in PIXELS if c%3==1 and r%3==1)
    _,_,prep,common=preflight(pixels=pixels)
    plan=build(profile,common,fixture_anchors(),comparison=comparison,origin="synthetic",
               criteria=Criteria(accepted=True),options=features)
    return Study.create(path,plan,prep)


def demo(source, stop=None):
    study=source if isinstance(source,Study) else Study(source)
    while block:=study.next_block():
        # Different seeds represent independent repeated measurements.
        seed=1729+study.plan["blocks"].index(block)
        run_next(study,fixture=Synthetic(seed=seed),stop=stop)
    return render(study)


def linked_control(study, *, direct, target=None):
    from copy import deepcopy
    cfg,limits,prep=study.prepare()
    plan=deepcopy(study.plan)
    target=target or study.path/"controls"/fresh_id()
    if direct not in {b["backend"] for b in plan["blocks"] if "feature" not in b}:
        raise ValueError("Контрольный блок должен повторить исходный интерфейс")
    rounds=[]
    for source in plan["rounds"][:2]:
        signal_rows=[p for p in source if p["test"]=="T01"]
        peak=plan["anchors"]["noise"]["300/16"]
        noise_rows=[p for p in source if p["test"]=="T02" and abs(p["code"]-peak)<=8]
        rounds.append(signal_rows+noise_rows)
    plan.update(rounds=rounds,blocks=[dict(id="A1",backend="LEGACY",round=0),dict(id="B1",backend=direct,round=0),
                                    dict(id="B2",backend=direct,round=1),dict(id="A2",backend="LEGACY",round=1)],
                profile="QUICK",control_parent=study.manifest["plan_sha256"])
    return Study.create(target,plan,prep)


def show(document):
    print(json.dumps(document,ensure_ascii=False,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(description="Сравнительная верификация интерфейсов KPX v06.2")
    sub=parser.add_subparsers(dest="action")
    plan=sub.add_parser("plan",help="Предварительный расчет бюджета")
    options(plan)
    pilot=sub.add_parser("pilot",help="Ограниченный предварительный опыт LEGACY")
    pilot.add_argument("path",type=Path)
    pilot.add_argument("--bench",required=True,type=Path)
    pilot.add_argument("--handoff",required=True)
    pilot.add_argument("--pattern",choices=("all","tile_2x2","tile_4x4","tile_8x8"),default="all")
    pilot.add_argument("--group",type=int,default=0)
    pilot.add_argument("--step",type=int,choices=(8,16),default=16)
    init=sub.add_parser("init",help="Зафиксировать план по проверенному пилоту")
    init.add_argument("path",type=Path)
    init.add_argument("--pilot",required=True,type=Path)
    init.add_argument("--bench",required=True,type=Path)
    init.add_argument("--accept-criteria",action="store_true")
    init.add_argument("--criteria",type=Path,help="Согласованные числовые допуски до начала блоков")
    options(init)
    work=sub.add_parser("next",help="Выполнить очередной блок исследования")
    work.add_argument("path",type=Path)
    work.add_argument("--bench",required=True,type=Path)
    work.add_argument("--handoff",required=True)
    work.add_argument("--direct-setup",type=Path)
    work.add_argument("--expect",choices=PHYSICAL,required=True,help="Интерфейс текущего подтвержденного блока")
    work.add_argument("--monitor",action="store_true")
    for mode in ("status","report"):
        command=sub.add_parser(mode)
        command.add_argument("path",type=Path)
    simul=sub.add_parser("demo",help="Автономная демонстрация")
    simul.add_argument("path",type=Path)
    options(simul)
    ctl=sub.add_parser("control",help="Короткий повторный контроль с отдельным протоколом")
    ctl.add_argument("path",type=Path)
    ctl.add_argument("--direct",choices=PHYSICAL[1:],required=True)
    ctl.add_argument("--target",type=Path)
    args=parser.parse_args(argv)
    if args.action is None:
        from .gui import launch
        return launch([])
    stop=Event()
    previous=signal.signal(signal.SIGINT,lambda *_:stop.set())
    try:
        if args.action=="plan":
            _,_,_,common=preflight(pattern=args.pattern,group=args.group)
            doc=build(args.profile,common,fixture_anchors(),comparison=args.direct,options=args.feature)
            show(budget(doc))
        elif args.action=="pilot":
            print(run_pilot(args.path,work=args.bench,handoff=args.handoff,pattern=args.pattern,group=args.group,
                            step=args.step,stop=stop,progress=lambda i,n,test:print(f"{test} {i}/{n}",flush=True)))
        elif args.action=="init":
            criteria=read_json(args.criteria) if args.criteria else {}
            if "accepted" in criteria:
                del criteria["accepted"]
            study=create_study(args.path,args.profile,pilot=args.pilot,work=args.bench,comparison=args.direct,
                              pattern=args.pattern,group=args.group,features=args.feature,
                              criteria=Criteria(**criteria,accepted=args.accept_criteria))
            show(budget(study.plan))
        elif args.action=="demo":
            study=Study(args.path) if args.path.exists() else demo_study(
                args.path,args.profile,comparison=args.direct,features=args.feature)
            if study.plan["origin"]!="synthetic":
                raise ValueError("Демонстрация требует отдельного синтетического исследования")
            print(demo(study,stop))
        elif args.action=="control":
            print(linked_control(Study(args.path),direct=args.direct,target=args.target).path)
        elif args.action=="status":
            study=Study(args.path)
            show(dict(plan=budget(study.plan),next=study.next_block(),
                      blocks=[study.status(b) for b in study.plan["blocks"]]))
        elif args.action=="report":
            print(render(Study(args.path)))
        else:
            study=Study(args.path)
            pending=study.next_block()
            if pending is None or args.expect!=pending["backend"]:
                raise ValueError(f"Подтвердите источник очередного блока {pending}")
            if args.monitor:
                from run_calibration_campaign import launch_monitor
            else:
                launch_monitor=None
            result=run_next(study,work=args.bench,handoff=args.handoff,stop=stop,monitor=launch_monitor,
                            setup=DirectSetup.load(args.direct_setup) if args.direct_setup else None,
                            progress=lambda i,n,test:print(f"{test} {i}/{n}",flush=True))
            show(result)
            if study.next_block() is None:
                print(render(study))
        return 0
    except StopRequested as error:
        print(str(error))
        return 130
    except (OSError,ValueError,RuntimeError,EOFError) as error:
        print(f"Исследование остановлено. {error}")
        return 1
    finally:
        signal.signal(signal.SIGINT,previous)
