"""Inference subset from NN_calibration_study_v09/frozen/src/core.py."""

from dataclasses import dataclass
import numpy as np
from .special import expit, logit
from .models import DESIGN, BITS
from .heads import Forecast
from .query import bayes_update
from .policy import gaussian_metrics


CAP=35.


CODES=np.arange(32)


FEATURES=("tries","accepted","unknown","fault","approx","u_mean","best","t_anchor","mismatch","p_shape",
          "b0","b1","b2","b3","b4","b5","s0","s1","s2","s3","s4","s5",
          "code","bit1","bit2","bit3","bit4","even","stat_mu","stat_sd","stat_p","neural_mu","neural_sd",
          "neural_p","neural_gain","stat_gain","stat_hit","neural_hit")


QUALITY=(2,3,4,5)


DIM=len(FEATURES)


UNITS=np.array([20.,6.,12.,25.,50.,4.])


@dataclass
class State:
    y: np.ndarray
    paid: np.ndarray
    status: np.ndarray
    unc: np.ndarray
    ci: np.ndarray
    targets: np.ndarray


def empty(n,ci,t):
    y=np.full((n,32),np.nan)
    return State(y,np.zeros_like(y,bool),np.zeros_like(y,np.int8),y.copy(),ci,t)


def incumbent(y,t):
    a=np.where(np.isfinite(y),np.abs(y-t[:,None]),np.inf)
    e=a.min(1)
    return np.where(np.isfinite(e),a.argmin(1),-1),e


class Posterior:
    """Track CAD weight uncertainty, optionally with a separate intercept."""
    def __init__(self,source,ci,kind,weighted=False):
        self.ci=ci
        self.m0=source.prior.coefficient[ci].copy()
        self.anchor_mean=source.prior.mean[ci]
        self.c0=source.prior.bit_cov[ci].copy()
        self.noise=source.prior.bit_noise[ci].copy()
        self.v=source.validity
        self.health=source.health
        self.kind=kind
        self.weighted=weighted
        n=len(ci)
        self.origin=np.zeros(n)
        self.anchor=np.full(n,-1)
        self.seen_first=np.zeros(n,bool)
        self.evidence=np.zeros((n,32))
        self.attempts=np.zeros(n)
        self.mu=np.c_[self.m0,np.zeros(n)]
        self.cov=np.zeros((n,7,7))
        self.cov[:,:6,:6]=self.c0
        self.cov[:,6,6]=64 if kind=="conditional" else 0
        self.predicted_error=np.zeros(n)
        self.observed_count=np.zeros(n)
    def vector(self,rows,c):
        phi=DESIGN[c].copy()
        free=(self.kind=="free")
        ref=self.anchor[rows]
        if free:
            phi-=np.where((ref>=0)[:,None],DESIGN[ref.clip(min=0)],0.)
        extra=np.full(len(rows),float(free or self.kind=="conditional"))
        return np.c_[phi,extra]
    def probability(self):
        base=logit(self.v.base[self.ci])
        if self.health=="dual":
            base=base+self.v.strength*self.evidence/(1+self.v.decay*np.maximum(0,self.attempts-1))[:,None]
        else:
            base=base+self.evidence
        return expit(np.clip(base,-7,7))
    def update(self,rows,code,y,status,unc):
        assert len(rows)==len(code)==len(y)
        self.attempts[rows]+=1
        obs=np.isfinite(y)
        if self.health=="dual":
            recognized=obs|(status==7)
            h=rows[recognized]
            self.evidence[h]+=self.v.lr[self.ci[h],obs[recognized].astype(int),code[recognized]]
        else:
            bad=status==7
            h=rows[bad]
            self.evidence[h]+=.75*self.v.failure[self.ci[h],code[bad]]
        noise=self.noise[rows].copy()
        if self.weighted:
            u=np.nan_to_num(unc,nan=1.)
            noise*=np.where(status==2,2.,1.)
            noise+=u**2
        if self.kind=="local_v05":
            first=~self.seen_first[rows]
            acquired=first & obs
            q=rows[acquired]
            # Historical empirical plug-in, with exactly the same coordinate convention as v05.
            self.origin[q]=y[acquired]-self.anchor_mean[q,code[acquired]]
        free=self.kind=="free"
        anchor=obs & (self.anchor[rows]<0)
        if free and anchor.any():
            q=rows[anchor]
            self.anchor[q]=code[anchor]
            self.origin[q]=y[anchor]
            self.cov[q,6,6]=noise[anchor]
        use=obs&(~anchor if free else True)
        j=rows[use]
        phi=self.vector(j,code[use])
        centered=y[use]-self.origin[j]
        pred=np.einsum("ni,ni->n",self.mu[j],phi)
        self.predicted_error[j]+=np.minimum(np.abs(centered-pred),35.)
        self.observed_count[j]+=1
        bayes_update(self.mu,self.cov,j,centered,phi,noise[use])
        self.seen_first[rows]=True
    def forecast(self):
        n=len(self.ci)
        des=np.broadcast_to(DESIGN,(n,32,6)).copy()
        if self.kind=="free":
            des-=np.where((self.anchor>=0)[:,None],DESIGN[self.anchor.clip(min=0)],0.)[:,None,:]
        phi=np.concatenate([des,np.full((n,32,1),float(self.kind in ("free","conditional")))],axis=2)
        pred=np.einsum("nki,ni->nk",phi,self.mu)+self.origin[:,None]
        sd=np.sqrt(np.maximum(np.einsum("nki,nij,nkj->nk",phi,self.cov,phi,optimize=True)+self.noise[:,None],.01))
        return Forecast(pred,sd,self.probability())


def nn_forecast(net,state,tolerance=2.):
    return net.predict(state.y,np.isfinite(state.y),state.ci,state.targets,tolerance)


def prediction_scores(f,state):
    b=np.minimum(incumbent(state.y,state.targets)[1],CAP)
    return gaussian_metrics(f.mu,f.sd,state.targets,2.,b,f.valid_probability)


def candidate_features(state,p,stat,neural,quality=True):
    n=len(state.ci)
    y,t,st=state.y,state.targets,state.status
    good=np.isfinite(y)
    c=np.argmin(np.where(good,np.abs(CODES-16),40),axis=1)
    anchor=np.where(good.any(1),y[np.arange(n),c],t)
    finite=np.isfinite(state.unc)&good
    avg=np.where(finite,state.unc,0.).sum(1)/np.maximum(finite.sum(1),1)
    b=np.minimum(incumbent(y,t)[1],CAP)
    count=np.maximum(state.paid.sum(1),1)
    gs,_,ei=prediction_scores(stat,state)
    gn,_,n_ei=prediction_scores(neural,state)
    u=neural.improvement if neural.improvement is not None else n_ei
    global_=np.c_[count/8,good.sum(1)/8,((st>=3)&(st<=6)).sum(1)/count,(st==7).sum(1)/count,
           (st==2).sum(1)/count,np.minimum(avg,8)/3,b/CAP,np.clip((t-anchor)/20,-3,3),
           p.predicted_error/np.maximum(p.observed_count,1)/12,np.mean(stat.sd,1)/20,
           np.clip(p.mu[:,:6]/UNITS,-4,4),np.minimum(np.sqrt(np.diagonal(p.cov[:,:6,:6],axis1=1,axis2=2))/UNITS,4)]
    if not quality:
        global_[:,QUALITY]=0.
    fixed=np.broadcast_to(np.c_[CODES/31-.5,BITS-.5],(n,32,6))
    dynamic=np.stack((np.clip((stat.mu-t[:,None])/20,-5,5),np.minimum(stat.sd/20,5),stat.valid_probability,
             np.clip((neural.mu-t[:,None])/20,-5,5),np.minimum(neural.sd/20,5),neural.valid_probability,
             u/CAP,ei/CAP,gs,gn),axis=2)
    x=np.concatenate((np.broadcast_to(global_[:,None,:],(n,32,global_.shape[1])),fixed,dynamic),axis=2).astype("float32")
    assert x.shape[-1]==DIM
    return x


def distance(f,state):
    return -np.abs(f.mu-state.targets[:,None])+.23*f.sd/(1+.08*(state.paid.sum(1)[:,None]+1))-35*(1-f.valid_probability)
