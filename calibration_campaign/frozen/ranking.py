"""Inference subset from NN_calibration_study_v09/frozen/src/ranking.py."""

from dataclasses import dataclass
import numpy as np
from .core import CAP, DIM, DESIGN, incumbent, distance, candidate_features, nn_forecast, prediction_scores


K=7


F=DIM+3+8+7


WIDTH=np.array([.50,.25,.25,0.])   # utility weights for the main pointwise/pair comparison


def finite_best(s):
    return np.minimum(incumbent(s.y,s.targets)[1],CAP)


def contextual(s,p,groups):
    """Leave-one-out statistics of only responses acquired before this decision round."""
    n=len(groups); dim=DESIGN.shape[1]
    result=np.zeros((n,8))
    shift=np.zeros((n,32))
    y=s.y
    anchor=y[:,16]
    good=np.isfinite(y)
    ok=np.isfinite(anchor)
    base=p.m0@DESIGN.T
    z=DESIGN-DESIGN[16]
    for g in np.unique(groups):
        j=np.flatnonzero(groups==g)
        if len(j)<2:
            continue
        a=anchor[j]-s.targets[j]
        h=ok[j]
        if h.sum():
            b=a[h]
            med=np.median(b)
            mad=np.median(np.abs(b-med))
            q10,q90=np.quantile(b,[.1,.9])
            # Descriptive group features include the pixel's own anchor. Pooled shape excludes it.
            result[j,:6]=[med/25,b.mean()/25,b.std()/20,mad/15,(q90-q10)/45,1-h.mean()]
        take=good[j]&h[:,None]
        take[:,16]=False
        reg=np.where(take,(y[j]-anchor[j,None])-(base[j]-base[j,16,None]),0.)
        den=take.astype(float) @ np.abs(z)
        rhs=np.clip(reg,-16,16) @ z
        total=(rhs.sum(0)-rhs)
        size=(den.sum(0)-den)
        delta=np.clip(total/(20+size),-3,3)
        shift[j]=delta@z.T
        result[j,6]=np.sqrt(np.mean(shift[j]**2,axis=1))/5
        result[j,7]=(take.sum()-take.sum(1))/max(1,(len(j)-1)*3)
    return result,shift


@dataclass
class Proposal:
    code: np.ndarray
    mask: np.ndarray
    features: np.ndarray
    basic: np.ndarray
    prior: object
    shift: np.ndarray


def proposals(s,p,ctx,groups,*,neural=None,prior=None):
    ns=neural if neural is not None else nn_forecast(ctx.nets["mlp64_32","standard"],s)
    ph=nn_forecast(ctx.nets["physics_res","standard"],s)
    sf=prior if prior is not None else p.forecast()
    stat=distance(sf,s)
    # Explicit argmax tie convention agrees with the local statistical baseline.
    arg=lambda sc: np.argmax(np.where(s.paid,-np.inf,sc),axis=1)
    st=np.argsort(-np.where(s.paid,-np.inf,stat),axis=1,kind="stable")[:,:3]
    _,_,ei=prediction_scores(sf,s)
    a=np.column_stack((st,arg(ns.improvement),arg(ph.improvement),arg(ei),arg(sf.sd*sf.valid_probability)))
    match=a[:,:,None]==a[:,None,:]
    unique=~np.any(match&np.tril(np.ones((K,K),bool),k=-1),axis=2)
    i=np.arange(len(a))[:,None]
    x=candidate_features(s,p,sf,ns)[i,a]
    if np.array_equal(groups, np.arange(len(a))):
        c,z=np.zeros((len(a),8)),np.zeros((len(a),32))
    else:
        c,z=contextual(s,p,groups)
    signed=np.clip(np.nan_to_num(s.y[:,16]-s.targets,nan=0.)/25,-3,3)
    x=np.concatenate((x,np.broadcast_to(np.c_[(s.ci+1)/6,signed,np.isfinite(s.y[:,16])][:,None,:],(*a.shape,3)),
       np.broadcast_to(c[:,None,:],(*a.shape,8)),match),axis=2).astype("float32")
    key=np.c_[signed,np.minimum(finite_best(s),35)/25,np.isfinite(s.y[:,16]),s.paid.sum(1)]
    assert x.shape[-1]==F
    return Proposal(a,unique,x,key,sf,z)


def no_context(x):
    z=x.copy()
    z[:,:,DIM+3:DIM+11]=0.
    return z


class MLP:
    def __init__(self,width,seed):
        self.width=tuple(width)
        rng=np.random.default_rng(seed)
        self.w=[];self.b=[]
        for a,b in zip((F,*width),(*width,4)):
            self.w.append(rng.normal(0,np.sqrt(2/(a+b)),(a,b)).astype(np.float32))
            self.b.append(np.zeros(b,np.float32))
    @property
    def size(self):
        return sum(x.size for x in (*self.w,*self.b))
    def forward(self,x):
        layers=[x]
        for w,b in zip(self.w[:-1],self.b[:-1]):
            layers.append(np.tanh(layers[-1]@w+b))
        return layers,layers[-1]@self.w[-1]+self.b[-1]
    @classmethod
    def load(cls,p):
        with np.load(p) as a:
            n=cls(tuple(a["width"]),0)
            n.w=[a[f"w{i}"] for i in range(len(n.w))]
            n.b=[a[f"b{i}"] for i in range(len(n.b))]
        return n
