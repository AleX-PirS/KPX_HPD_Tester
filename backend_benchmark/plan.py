"""Freeze physical settings and a common sequence before any comparison block."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256 as sha_hash
import math

import numpy as np

from calibration_campaign.settings import Limits, PIXELS, ROOT, SPECS, Settings, prepare
from calibration_campaign.storage import digest, sha256
from comparator_characterization.injection import build_injection_groups
from mgpd_direct.probes import FEATURES
from . import VERSION


PROFILES = ("QUICK","STANDARD","EXTENDED")
PHYSICAL = ("LEGACY","DIRECT_COMPAT","DIRECT_FAST")
SCHEDULE = {"LEGACY":1.1,"DIRECT_COMPAT":.72,"DIRECT_FAST":.15}
WINDOW = SPECS["CMP_B"]
EXPOSURE_US = 10000
COARSE = tuple(range(1023,-1,-8)) + (0,)
NOMINAL = 300
CASES = ((300,16),(300,0),(300,31),(100,16),(600,16))


@dataclass(frozen=True)
class Criteria:
    center_mv: float = 2.
    width_mv: float = 1.
    transition_mv: float = 2.
    plateau_relative: float = .05
    coverage: float = .8
    map_correlation: float = .65
    legacy_map_correlation: float = .75
    accepted: bool = False

    def __post_init__(self):
        values = (self.center_mv,self.width_mv,self.transition_mv,self.plateau_relative,self.coverage,
                  self.map_correlation,self.legacy_map_correlation)
        if (not all(math.isfinite(x) and x > 0 for x in values) or
                not self.map_correlation<=self.legacy_map_correlation<=1 or self.coverage > 1):
            raise ValueError("Недопустимые критерии оценки")
        if type(self.accepted) is not bool:
            raise ValueError("Требуется явное подтверждение критериев")


def preflight(*, settings=None, pixels=None, pattern="all", group=0):
    base = settings or Settings.from_user()
    cfg = replace(base, exposure_s=.010, nominal_bias_lsb=300, experimental_delta_tiles=False,
                  legacy_protocol=False,resume_v04=False)
    limits = Limits(pixels=PIXELS if pixels is None else tuple(pixels))
    limits.validate()
    prep = prepare(cfg,limits)
    active = tuple(p for p in limits.pixels if p not in prep["masked"])
    groups = build_injection_groups(active,pattern)
    if not groups or not 0 <= group < len(groups):
        raise ValueError("В выбранной группе нет разрешенных пикселей")
    tile = tuple(groups[group].active_pixels)
    amp = cfg.scurve_amplitudes_mv.index(80)
    inputs = {k:sha256(v.source_path) for k,v in {**prep["thresholds"],**prep["references"]}.items()}
    common = dict(
        chip_id="C0FFEE02", sample_label=cfg.chip_id, comparator="CMP_B", window=WINDOW.name,
        counter=WINDOW.inferred_counter_key, nominal_bias=NOMINAL, vb5=limits.vb5, tr=limits.bias_tr,
        gain=limits.gain, num=16, pol=0, dac_code_dl=16, shutter_us=EXPOSURE_US,
        counter_bits=16, ctrl_khz=100, ctrl_high_ns=5000, nominal_pulses=prep["nominal_n"],
        amplitude_mv=80, amplitude_index=amp, pulse=prep["pulses"][amp], pixels=active,
        masked=prep["masked"], pattern=pattern, group=group, injection=tile,
        upper=prep["upper"]["CMP_B"], globals_fixed=WINDOW.fixed_threshold_codes(prep["upper"]["CMP_B"]),
        lut_sha256=inputs, pixel_preset=prep["document"]["pixel_preset"],
        calibrated_axis_sha256=sha_hash(np.asarray(prep["voltage"]["CMP_B"],dtype="<f8").tobytes()).hexdigest(),
    )
    return cfg,limits,prep,common


def codes_near(center, half):
    return tuple(range(max(0,center-half),min(1023,center+half)+1))


def unique(*groups):
    return tuple(dict.fromkeys(x for group in groups for x in group))


def fixture_anchors():
    return dict(noise={f"{bias}/{num}":565+(num-16)//2+(bias-300)//100 for bias,num in CASES},
                zero=750, signal_left=541,signal_right=590,plateau=566, t02_low=400,t02_high=750)


def pilot_grid(common,step=16):
    if step not in (8,16):
        raise ValueError("Шаг пилота должен быть 8 или 16")
    grid=tuple(range(1023,-1,-step))+(0,)
    n = len(common["pixels"])
    rounds = []
    for bias,num in CASES:
        rounds.extend(point("P_NOISE",code,bias=bias,num=num,arm=f"{bias}/{num}") for code in grid)
    rounds.extend(point("P_SIGNAL",g,signal=True,signal_format=True,arm="signal") for g in grid)
    rounds.extend(point("P_SIGNAL",g,signal_format=True,arm="background") for g in grid)
    return make_points(rounds,n)


PILOT_METHOD = "occupancy-paired-v2"


def analyze_pilot(samples, common):
    """Population search only: not a per-pixel threshold or S-curve estimator.

    Invalid/saturated samples must be NaN. Compare paired, unsaturated signal
    and background at the same pixel and GLOBAL. Do not equate pulse count
    with a measured exact amplitude or call a population anchor a fitted plateau.
    """
    required={f"{bias}/{num}" for bias,num in CASES}|{"signal","background"}
    if set(samples)!=required or set(samples["signal"])!=set(samples["background"]):
        raise ValueError("Для пилота нужны все оплаченные точки и парные фоновые измерения")
    n=len(common["pixels"])
    def curve(key):
        ordered=sorted(samples[key].items())
        x=np.asarray([g for g,_ in ordered],dtype=int)
        y=np.asarray([v for _,v in ordered],dtype=float)
        if len(x)<3 or y.shape!=(len(x),n) or np.any((x<0)|(x>1023)):
            raise ValueError(f"Некорректная сетка пилота {key}")
        return x,y
    centers={}; traces={}; low,high=400,750
    for bias,num in CASES:
        key=f"{bias}/{num}"
        codes,matrix=curve(key)
        valid=np.isfinite(matrix)
        coverage=valid.sum(axis=1)
        hits=(valid & (matrix>0)).sum(axis=1)
        eligible=coverage>=math.ceil(.8*n)
        if not eligible.any() or max(hits[eligible])==0:
            raise ValueError(f"В пилоте не получена информативная шумовая область {key}")
        # Prefer observed population support; no zero imputation for bad codes.
        score=np.where(eligible,hits,-1)
        index=int(np.argmax(score))
        if index==0 or index==len(codes)-1:
            raise ValueError(f"Шумовой максимум {key} касается границы шкалы")
        centers[key]=int(codes[index])
        traces[key]=dict(codes=codes.tolist(),active=hits.tolist(),valid=coverage.tolist())
        if key=="300/16":
            positive=np.where(valid,matrix,-1)
            peaks=positive.max(axis=0)
            observed=peaks>0
            profiles=codes[np.argmax(positive[:,observed],axis=0)]
            lo,hi=np.quantile(profiles,[.02,.98])
            low,high=min(400,max(0,int(lo)-24)),max(750,min(1023,int(hi)+24))
            # A broad search is permitted, not silently truncated to 450 codes.
            zeros=np.flatnonzero((coverage==n)&(hits==0))
            if not len(zeros):
                raise ValueError("Нулевая контрольная область не подтверждена без пропусков и насыщения")
            zero=int(codes[zeros[np.argmin(abs(codes[zeros]-750))]])
    active={tuple(p) for p in common["injection"]}
    indices=[i for i,p in enumerate(common["pixels"]) if tuple(p) in active]
    if not indices:
        raise ValueError("Нет пикселей тестовой инжекции")
    codes,s=curve("signal"); _,b=curve("background")
    s,b=s[:,indices],b[:,indices]
    valid=np.isfinite(s)&np.isfinite(b)
    nominal=float(common["nominal_pulses"])
    if not math.isfinite(nominal) or nominal<=0:
        raise ValueError("Неизвестна номинальная экспозиция инжекции")
    # Broad planning criteria, not exact expected pulse count or calibration quality.
    min_delta=max(10.,.1*nominal)
    max_bg=max(2.,.05*nominal)
    max_delta=2.*nominal
    support=valid & (b<=max_bg) & ((s-b)>=min_delta) & ((s-b)<=max_delta)
    counts=support.sum(axis=1)
    eligible=valid.sum(axis=1)>=math.ceil(.8*len(indices))
    score=np.where(eligible,counts,-1)
    peak=int(np.argmax(score))
    if score[peak]<max(1,math.ceil(.02*len(indices))):
        raise ValueError("Пилот не подтвердил парный сигнальный отклик при малом фоне")
    above=eligible & (counts>=max(1,math.ceil(score[peak]*.5)))
    # Noise may divide the envelope into two lobes; retain both outside edges.
    # Never use the noise-contaminated global amplitude maximum as a plateau.
    runs=np.flatnonzero(above)
    lower,upper=int(runs[0]),int(runs[-1])
    if lower==0 or upper==len(codes)-1 or upper==lower or not (eligible[lower-1] and eligible[upper+1]):
        raise ValueError("Не подтверждены обе границы сигнальной области; нужны дополнительные парные точки")
    left_pair=(int(codes[lower-1]),int(codes[lower]))
    right_pair=(int(codes[upper]),int(codes[upper+1]))
    anchors=dict(noise=centers,zero=zero,signal_left=sum(left_pair)//2,signal_right=sum(right_pair)//2,
                 plateau=int(codes[peak]),t02_low=low,t02_high=high)
    diagnostics=dict(method=PILOT_METHOD,noise=traces,signal=dict(codes=codes.tolist(),
        paired_valid=valid.sum(axis=1).tolist(),support=counts.tolist(),minimum_delta=min_delta,
        maximum_background=max_bg,maximum_delta=max_delta,half_support=int(math.ceil(score[peak]*.5)),
        left_bracket=left_pair,right_bracket=right_pair,anchor_is_planning_not_fitted_plateau=True),
        anchors=anchors)
    return anchors,diagnostics


def find_anchors(samples,common):
    return analyze_pilot(samples,common)[0]


def refine_pilot_grid(common,coarse,samples):
    """Deterministic bounded local refinement, never remeasure paid coarse points."""
    anchors,diagnostics=analyze_pilot(samples,common)
    points=[]
    for bias,num in CASES:
        key=f"{bias}/{num}"; center=anchors["noise"][key]
        for g in range(max(0,center-8),min(1023,center+8)+1,4):
            if g not in samples[key]:
                points.append(point("P_NOISE_REFINE",g,bias=bias,num=num,arm=key))
    sig=diagnostics["signal"]
    codes=sorted(set(g for a,b in (sig["left_bracket"],sig["right_bracket"]) for g in range(a,b+1,4)))
    for g in codes:
        if g not in samples["signal"]:
            points.extend((point("P_SIGNAL_REFINE",g,signal=True,signal_format=True,arm="signal"),
                           point("P_SIGNAL_REFINE",g,signal_format=True,arm="background")))
    return [dict(p,id=f"R{i+1:04d}") for i,p in enumerate(points)]


def point(test, code, *, bias=300, num=16, signal=False, signal_format=False, arm="noise", repeat=0):
    return dict(test=test,code=int(code),bias=bias,map=str(num),signal=signal,
                injection=signal_format,arm=arm,repeat=repeat)


def make_points(points,n):
    if n < 1:
        raise ValueError("Измерительный план требует активных пикселей")
    return [dict(p,id=f"P{i+1:04d}") for i,p in enumerate(points)]


def maps(pixels):
    return {
        "0":[0]*len(pixels), "16":[16]*len(pixels), "31":[31]*len(pixels),
        "small":[31 if (c,r) in {(17,3),(19,5),(21,17),(29,26)} else 16 for c,r in pixels],
        "large":[0 if c<24 else 31 for c,_ in pixels],
        "pattern":[31 if (3*c+5*r+c*r)%11<4 else 0 if (c+2*r)%7<2 else 16 for c,r in pixels],
    }


def round_plan(profile, anchors, round_index):
    short = profile=="QUICK"
    center = anchors["noise"]["300/16"]
    extended = 6 if profile=="EXTENDED" else 0
    p = []
    for arm,code,stimulus,count in (
        ("zero_before",anchors["zero"],False,2 if short else 5),
        ("noise",center,False,5 if short else 10+extended),
        ("signal",anchors["plateau"],True,6 if short else 12+extended),
        ("zero_after_signal",anchors["zero"],False,3 if short else 5),
    ):
        p.extend(point("T01",code,signal=stimulus,signal_format=stimulus,arm=arm,repeat=r) for r in range(count))
    start,end=anchors["t02_low"],anchors["t02_high"]
    grid=tuple(range(start,end+1,1 if not short else 4))
    if short:
        grid=unique(grid,codes_near(center,32))
    p.extend(point("T02",g) for g in sorted(grid,reverse=True))
    for num in (0,31):
        g=anchors["noise"][f"300/{num}"]
        grid3=codes_near(g,18 if not short else 7)
        if not short and num == (0 if round_index==0 else 31):
            grid3 = unique(COARSE,grid3)
        p.extend(point("T03",q,num=num,arm=f"NUM{num}") for q in sorted(grid3,reverse=True))
    for bias in (100,300,600):
        g=anchors["noise"][f"{bias}/16"]
        offsets=(-8,-2,0,2,8) if short else (-20,-10,-6,-3,0,3,6,10,20)
        p.extend(point("T04",q,bias=bias) for q in dict.fromkeys(max(0,min(1023,g+off)) for off in offsets))
    left,right=anchors["signal_left"],anchors["signal_right"]
    transitions=unique(codes_near(left,20 if not short else 11),codes_near(right,20 if not short else 11))
    if short:
        middle=tuple(range(max(0,left-24),min(1023,right+24)+1,8))
        signal_codes=unique(middle,transitions,(anchors["plateau"],))
        background=unique((anchors["zero"],anchors["plateau"],left,right),middle[::3],
                          transitions[::2])
    else:
        signal_codes=unique(transitions,(anchors["plateau"],anchors["zero"]))
        background=unique((anchors["zero"],anchors["plateau"]),tuple(range(left-4,right+5,4)))
    p.extend(point("T05",g,signal=True,signal_format=True,arm="signal") for g in
             sorted((g for g in signal_codes if 0<=g<=1023),reverse=True))
    p.extend(point("T05",g,signal_format=True,arm="background") for g in
             sorted((g for g in background if 0<=g<=1023),reverse=True))
    repeated_transitions=unique(codes_near(left,5),codes_near(right,5)) if short else transitions
    p.extend(point("T05",g,signal=True,signal_format=True,arm="signal",repeat=1)
             for g in sorted(unique((anchors["plateau"],),repeated_transitions),reverse=True))
    for r in range(2):
        for name in ("16","small","large","pattern"):
            p.extend(point("T06",g,num=name,arm=f"map_{name}",repeat=r) for g in
                     (max(0,center-3),center,min(1023,center+3))[:2 if short else 3])
    return p


def build(profile, common, anchors, *, comparison=None, origin="synthetic", criteria=Criteria(),
          options=(), evidence=None, reference_only=False):
    if profile not in PROFILES:
        raise ValueError("Неизвестный профиль исследования")
    if reference_only:
        if comparison is not None or options:
            raise ValueError("Эталон LEGACY использует только один интерфейс")
        comparison=()
    elif comparison is None:
        comparison=("DIRECT_COMPAT",) if profile=="QUICK" else PHYSICAL[1:]
    if ((not comparison and not reference_only) or len(set(comparison))!=len(comparison)
            or any(b not in PHYSICAL[1:] for b in comparison)):
        raise ValueError("Выберите допустимые DIRECT интерфейсы")
    if len(set(options))!=len(options) or any(x not in FEATURES or x=="25_5" for x in options) or (
            options and profile!="EXTENDED"):
        raise ValueError("Изолированные ускорения доступны в EXTENDED")
    rounds=[make_points(round_plan(profile,anchors,i),len(common["pixels"])) for i in range(2)]
    blocks=[dict(id="A1",backend="LEGACY",round=0),*[
        dict(id=f"{label}{i+1}",backend=backend,round=i)
        for label,backend in zip("BC",comparison) for i in range(2)]]
    if options:
        repeated=[point("T01",anchors["plateau"],signal=True,signal_format=True,arm="signal",repeat=j)
                  for j in range(12)]
        rounds.append(make_points(repeated,len(common["pixels"])))
        for j,option in enumerate(options):
            blocks.extend([dict(id=f"O{j+1}R",backend="DIRECT_COMPAT",round=2,feature=option,arm="reference"),
                dict(id=f"O{j+1}C",backend="DIRECT_FAST",round=2,feature=option,arm="candidate")])
    blocks.append(dict(id="A2",backend="LEGACY",round=1))
    return dict(version=VERSION,revision="fixed-plan-1",profile=profile,origin=origin,common=common,
                anchors=anchors,criteria=asdict(criteria),maps=maps(common["pixels"]),rounds=rounds,
                blocks=blocks,evidence=evidence,**({"scope":"legacy_reference"} if reference_only else {}))


def budget(plan, rates=None):
    times=dict(SCHEDULE,**(rates or {}))
    if any(not math.isfinite(x) or x<=0 for x in times.values()):
        raise ValueError("Оценка времени на экспозицию должна быть положительной")
    rows=[]
    for block in plan["blocks"]:
        points=plan["rounds"][block["round"]]
        rows.append(dict(id=block["id"],backend=block["backend"],frames=len(points),
                         per_test=dict(Counter(x["test"] for x in points)),seconds=len(points)*times[block["backend"]]))
    return dict(profile=plan["profile"],origin="planning_scenario",blocks=rows,
                seconds=sum(x["seconds"] for x in rows),frames=sum(x["frames"] for x in rows))
