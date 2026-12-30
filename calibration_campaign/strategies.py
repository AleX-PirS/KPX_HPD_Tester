"""Pay-per-query calibration, exact v09 inference and physical ablations."""

from copy import copy
from dataclasses import dataclass, fields, replace
from pathlib import Path
import csv
import time

import numpy as np

from .frozen.core import CAP, DESIGN, DIM, Posterior, distance, empty, incumbent, nn_forecast
from .frozen.heads import Forecast
from .frozen.models import Priors
from .frozen.networks import Network
from .frozen.policy import gaussian_metrics
from .frozen.ranking import MLP, WIDTH, no_context, proposals
from .frozen.weight_model import Validity
from .scans import FEATURES, noise_features
from .settings import BUDGETS, CURRENTS, ROOT, V8_CURRENT_CODES
from .storage import sha256

STAT_MODELS = ("stat_distance", "binary", "full", "full_fixed")
ABLATIONS = ("binary", "basis", "ridge", "median", "diag", "full", "local", "full_fixed")
NEURAL = ("mlp", "physics", "direct", "pair")
FIXED = (16, 24, 8, 0, 31, 20)


@dataclass(frozen=True)
class Source:
    prior: Priors
    validity: Validity
    health: str = "dual"


@dataclass(frozen=True)
class Coordinate:
    origin: float
    sign: float

    def canon(self, raw):
        return self.sign*(raw-self.origin)

    def raw(self, model):
        return self.origin+model/self.sign


def get_source(directory=Path(__file__).with_name("frozen")):
    with np.load(directory/"priors.npz", allow_pickle=False) as p:
        prior = Priors(**dict(p))
    with np.load(directory/"validity.npz", allow_pickle=False) as p:
        validity = Validity(**dict(p))
    return Source(prior, validity)


def check_model_files():
    with (ROOT/"MODEL_MANIFEST.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            path = ROOT/row["file"]
            if path.stat().st_size != int(row["size"]) or sha256(path) != row["sha256"]:
                raise ValueError(f"Изменилась контрольная сумма модели {path.name}")


def score(forecast, state, tolerance):
    best = np.minimum(incumbent(state.y,state.targets)[1], CAP)
    hit, _, gain = gaussian_metrics(forecast.mu,forecast.sd,state.targets,tolerance,
                                    best,forecast.valid_probability)
    return hit+.04*np.minimum(gain,10.)


def physical_fit(s,mode,source):
    y = s.y
    valid = np.isfinite(y)
    z = np.where(valid,y,0.)
    n = np.maximum(1, valid.sum(1))
    if mode == "binary":
        mean = z.sum(1)/n
        cx = (valid*np.arange(32)).sum(1)/n
        d = np.arange(32)-cx[:,None]
        den = (valid*d*d).sum(1)
        slope = np.divide((d*z).sum(1),den,out=np.zeros(len(y)),where=den>0)
        return mean[:,None]+slope[:,None]*d
    if mode == "median":
        fixed = source.prior.coefficient[s.ci,1:] @ DESIGN[:,1:].T
        return np.where(valid,z-fixed,0).sum(1)[:,None]/n[:,None]+fixed
    X = DESIGN*valid[:,:,None]
    if mode == "basis":
        return np.einsum("ni,ci->nc",(np.linalg.pinv(X)@z[:,:,None])[...,0],DESIGN,optimize=True)
    cov = np.einsum("nki,kj->nij",X,DESIGN,optimize=True)+np.diag([.001,.15,.15,.15,.15,.15])
    return np.linalg.solve(cov,(z@DESIGN)[...,None])[...,0]@DESIGN.T


def current_model_context(current):
    """Provenance of interpolation; the physical DAC always uses current itself."""
    if type(current) is not int or current not in V8_CURRENT_CODES:
        raise ValueError("Current code outside the model's training envelope")
    lo = max(c for c in CURRENTS if c <= current)
    hi = min(c for c in CURRENTS if c >= current)
    w = (current-lo)/(hi-lo) if lo!=hi else 0.
    return dict(code=current, policy="trained_anchor" if lo==hi else "interpolated_frozen_anchors",
                lower=lo, upper=hi, upper_weight=w)


def _blend_rows(obj, lo, hi, w):
    """Copy the six-row frozen tables, replacing only the local lookup row."""
    changes={}
    for f in fields(obj):
        a=getattr(obj,f.name)
        if isinstance(a,np.ndarray) and a.ndim and a.shape[0]==len(CURRENTS):
            b=a.copy()
            b[lo]=(1-w)*a[lo]+w*a[hi]
            changes[f.name]=b
    return replace(obj,**changes)


class InterpolatedNetwork:
    """Mix two frozen predictions for identical paid observations.

    Carry the disagreement of the two predicted means into the variance.
    No extra observed samples and no retraining on the investigated chip.
    """
    def __init__(self, net, lo, hi, w):
        self.net,self.lo,self.hi,self.w=net,lo,hi,w

    def predict(self,y,seen,ci,t,tol):
        a=self.net.predict(y,seen,np.full(len(ci),self.lo,int),t,tol)
        b=self.net.predict(y,seen,np.full(len(ci),self.hi,int),t,tol)
        w=self.w
        blend=lambda x,z: (1-w)*x+w*z
        mu=blend(a.mu,b.mu)
        sd=np.sqrt(blend(a.sd**2,b.sd**2)+w*(1-w)*(a.mu-b.mu)**2)
        return Forecast(mu,sd,blend(a.valid_probability,b.valid_probability),
                        blend(a.hit,b.hit) if a.hit is not None and b.hit is not None else None,
                        blend(a.absolute,b.absolute) if a.absolute is not None and b.absolute is not None else None,
                        blend(a.improvement,b.improvement) if a.improvement is not None and b.improvement is not None else None)


class Models:
    def __init__(self):
        check_model_files()
        d = Path(__file__).with_name("frozen")
        self.source = get_source(d)
        self.nets = {(n, "standard"): Network.load(d/f"{n}_standard.npz")
                     for n in ("mlp64_32","physics_res")}
        self.rank = {n: MLP.load(d/f"rank_{n}.npz") for n in ("direct","pair")}
        self.margin = {"direct": .030, "pair": .006}
        self.interpolated_ci = None

    def for_current(self, current):
        context=current_model_context(current)
        lo=CURRENTS.index(context["lower"])
        hi=CURRENTS.index(context["upper"])
        if lo==hi:
            return self,lo,context
        w=context["upper_weight"]
        local=copy(self)
        source=self.source
        prior=_blend_rows(source.prior,lo,hi,w)
        # Moment-match the Gaussian prior mixture, accounting for the difference
        # between the neighboring prior means as well as both covariances.
        for cov,mean in (("covariance","mean"),("bit_cov","coefficient")):
            delta=getattr(source.prior,mean)[hi]-getattr(source.prior,mean)[lo]
            getattr(prior,cov)[lo]+=w*(1-w)*np.outer(delta,delta)
        local.source=Source(prior,_blend_rows(source.validity,lo,hi,w),source.health)
        local.nets={k:InterpolatedNetwork(v,lo,hi,w) for k,v in self.nets.items()}
        local.interpolated_ci=lo+w
        return local,lo,context

    def posterior(self, state, method):
        kind = "direct" if method in ("diag", "full", "full_fixed") else "local_v05"
        p = Posterior(self.source, state.ci, kind)
        if method == "diag":
            diag = np.diagonal(p.cov,axis1=1,axis2=2).copy()
            p.cov.fill(0.)
            j = np.arange(7)
            p.cov[:,j,j] = diag
        return p

    def forecast(self, method, state, posterior, tolerance):
        if method in ("binary","basis","ridge","median"):
            mu = physical_fit(state, method, self.source)
            return Forecast(mu, np.full_like(mu,5.), np.ones_like(mu))
        if method in ("mlp","physics"):
            name = {"mlp":"mlp64_32","physics":"physics_res"}[method]
            return nn_forecast(self.nets[name,"standard"],state,tolerance)
        return posterior.forecast()

    def priority(self, method, state, posterior, tolerance, round_id, prior=None):
        f = prior if prior is not None else posterior.forecast()
        if method == "stat_distance":
            return distance(f, state), "posterior_distance"
        if method == "stat" or (method in NEURAL and round_id > 3):
            return score(f,state,tolerance), "posterior_tolerance_and_gain"
        if method in ABLATIONS:
            h = self.forecast(method,state,posterior,tolerance)
            h.valid_probability = np.ones_like(h.mu)
            return score(h,state,tolerance), "ablation_tolerance_and_gain"
        if method in ("mlp","physics"):
            return score(self.forecast(method,state,posterior,tolerance),state,tolerance), "network_forecast"
        a = np.arange(len(state.ci))
        ref = score(f,state,tolerance)
        neural = nn_forecast(self.nets["mlp64_32","standard"],state,tolerance)
        P = proposals(state,posterior,self,a,neural=neural if tolerance == 2. else None,prior=f)
        if self.interpolated_ci is not None:
            # The ranking model uses the normalized current coordinate as a
            # scalar input (first column after the frozen candidate features).
            P.features[:,:,DIM]=(self.interpolated_ci+1)/len(CURRENTS)
        u = self.rank[method].forward(no_context(P.features))[1] @ WIDTH
        u = u+.25*(.5*(ref+score(neural,state,tolerance)))[a[:,None],P.code]
        j = np.where(P.mask,u,-np.inf).argmax(1)
        use = u[a,j]-u[:,0] > self.margin[method]
        chosen = P.code[a,np.where(use,j,0)]
        result = np.full_like(f.mu, -np.inf)
        result[a,chosen] = u[a,np.where(use,j,0)]
        return result, "rank_margin_and_fallback"


class Query:
    """Expose measurements, without access to any unrequested effective threshold."""
    def __init__(self, scanner, mode, grid_center, namespace, coordinate, *, shared_anchor=None):
        self.scanner, self.mode, self.center = scanner, mode, grid_center
        self.namespace = namespace
        self.coordinate = coordinate
        self.active_codes = np.array(scanner.limits.trims)
        self.all_pixels = scanner.pixels
        self.shared_anchor=shared_anchor

    def __call__(self, round_id, rows, requested, predicted=None):
        if self.shared_anchor is not None and round_id==1 and np.all(requested==16):
            return {k:v[rows] for k,v in self.shared_anchor.items()}
        n = len(rows)
        trim = np.full(len(self.all_pixels), 16)
        trim[rows] = requested
        physical = np.full(n, self.center) if predicted is None else np.where(
            np.isfinite(predicted), predicted, self.center)
        # Bucket neighboring predictions to retain useful fine resolution even
        # where different pixels are assigned different NUM values in one map.
        bins = np.clip(np.rint((physical-self.center)/24.), -4., 4.).astype(int)
        reply = {k: np.full(n, np.nan) for k in FEATURES}
        repeats = (self.scanner.settings.full_repeats if self.scanner.backend.kind == "replay"
                   else self.scanner.settings.fast_repeats)
        for group in np.unique(bins):
            j = np.flatnonzero(bins == group)
            pixels = tuple(self.all_pixels[rows[k]] for k in j)
            name = f"{self.namespace}/r{round_id}/bin{group:+d}"
            center=(physical[j] if self.scanner.settings.noise_policy=="adaptive"
                    and not self.scanner.settings.legacy_protocol else self.center+24*group)
            q = self.scanner.noise(name,self.mode,trim,self.scanner.limits.query_points,repeats,
                                   pixels=pixels,center=center,prior_halfwidth=23.)
            measured=noise_features(q)
            for key in FEATURES:
                reply[key][j]=measured[key]
        return reply


def trajectory(models, method, query, mode, nominal, coordinate, tolerance=2.,
               stop=True, selected_pixels=None):
    """For every budget, emit only the prefix actually purchased."""
    n = len(query.all_pixels)
    models,ci,context = models.for_current(mode[1])
    s = empty(n,np.full(n,ci),np.full(n,coordinate.canon(nominal)))
    p = models.posterior(s, method)
    active = np.ones(n,bool) if selected_pixels is None else np.isin(np.arange(n), selected_pixels)
    candidates = np.isin(np.arange(32),query.active_codes)
    cap = min(max(BUDGETS),len(query.active_codes))
    trace = {k: np.full((n,cap),np.nan) for k in FEATURES}
    paid = np.full((n,cap),-1,dtype=np.int16)
    forecasts, stds, probabilities, betas, covariances, choices, reasons = [], [], [], [], [], [], []
    seconds = 0.
    prior = forecast = None
    for k in range(cap):
        start = time.process_time()
        if stop:
            active &= incumbent(s.y,s.targets)[1] > tolerance
        i = np.flatnonzero(active)
        ablation = method in ABLATIONS
        reason = "initial_16"
        if i.size:
            if k == 0:
                code = np.full(n,16)
            elif ablation and (k < 2 or method == "full_fixed") and FIXED[k] in query.active_codes:
                code = np.full(n,FIXED[k])
                reason = "fixed_ablation_anchor"
            else:
                if prior is None:
                    prior = p.forecast()
                priorities, reason = models.priority(method,s,p,tolerance,k,prior)
                supported = ~s.paid & candidates[None,:]
                priorities = np.where(supported, priorities, -np.inf)
                code = priorities.argmax(1)
                # The full deployed code set always contains v09 proposals.
                # On a reduced emulator grid the structural candidates can be absent.
                no_proposal = np.all(~np.isfinite(priorities),axis=1)
                code[no_proposal] = supported[no_proposal].argmax(1)
            if k and prior is None:
                prior = p.forecast()
            pred = None if k == 0 else coordinate.raw(prior.mu[i,code[i]])
            seconds += time.process_time()-start
            ans = query(k+1,i,code[i],pred)
            start = time.process_time()
            assert not s.paid[i,code[i]].any()
            s.y[i,code[i]] = coordinate.canon(ans["center"])
            s.status[i,code[i]] = ans["status"].astype(np.int8)
            s.paid[i,code[i]] = True
            s.unc[i,code[i]] = ans["uncertainty"]
            p.update(i,code[i],s.y[i,code[i]],s.status[i,code[i]],s.unc[i,code[i]])
            prior = forecast = None
            paid[i,k] = code[i]
            for f, value in ans.items():
                trace[f][i,k] = value
        reason = reason if i.size else "already_stopped"
        if k+1 in BUDGETS:
            if forecast is None:
                forecast = models.forecast(method,s,p,tolerance)
            f = forecast
            forecasts.append(coordinate.raw(f.mu))
            stds.append(f.sd)
            probabilities.append(f.valid_probability)
            betas.append(p.mu[:,:6].copy())
            covariances.append(p.cov[:,:6,:6].copy())
            choices.append(incumbent(s.y,s.targets)[0])
        reasons.append(reason)
        seconds += time.process_time()-start
    choice, distance_to_target = incumbent(s.y,s.targets)
    stop_reason = np.where((choice>=0) & (distance_to_target<=tolerance) & stop,
                           "paid_in_tolerance", "cap_exhausted")
    if selected_pixels is not None:
        stop_reason = np.where(np.isin(np.arange(n),selected_pixels),stop_reason,"not_selected")
    return {"compute_s": seconds, "reason_by_round": reasons, "early_stop": stop,
            "current_model_context": context, "budgets": [b for b in BUDGETS if b <= cap]}, dict(
                paid=paid, forecasts=forecasts, forecast_sd=stds, probability=probabilities,
                beta=betas, covariance=covariances, choices=choices, stop_reason=stop_reason, **trace)


def estimate_coordinate(scanner, mode, nominal, models, name):
    """Infer orientation from paired paid anchors, including interior fallbacks."""
    models,ci,context=models.for_current(mode[1])
    prior = models.source.prior.mean[ci]
    required = min(len(scanner.pixels),max(3,int(np.ceil(.10*len(scanner.pixels)))))
    evidence = []
    reused = {}
    for pair in ((8,24),(12,20),(0,31)):
        if not set(pair) <= set(scanner.limits.trims):
            continue
        for code in pair:
            if code not in reused:
                trim = np.full(len(scanner.pixels),code)
                profile = scanner.noise(f"{name}/orientation/{code}",mode,trim,
                    scanner.limits.query_points,scanner.settings.fast_repeats,
                    center=nominal,prior_halfwidth=63.)
                reused[code] = noise_features(profile)["center"]
        physical = reused[pair[1]]-reused[pair[0]]
        ok = np.isfinite(physical)
        stats = dict(anchors=list(pair),n_pairs=int(ok.sum()))
        evidence.append(stats)
        difference = prior[pair[1]]-prior[pair[0]]
        if ok.sum() < required or not np.isfinite(difference) or abs(difference)<.5:
            continue
        median = float(np.median(physical[ok]))
        sign_agreement = float(np.mean(np.sign(physical[ok]) == np.sign(median)))
        ratio = float(abs(median/difference))
        stats.update(physical_delta_mv=median,cad_delta_mv=float(difference),
                     sign_agreement=sign_agreement,observed_to_cad_scale=ratio)
        if abs(median) < .5 or sign_agreement < .65 or not .2 <= ratio <= 5.:
            continue
        sign = float(np.sign(median*difference))
        return Coordinate(float(nominal),sign),dict(stats, origin_mv=float(nominal),
                                                     status="compatible",sign=sign,evidence=evidence,
                                                     current_model_context=context)
    return None,dict(status="no_reliable_compatible_orientation",origin_mv=float(nominal),
                     evidence=evidence,current_model_context=context)
