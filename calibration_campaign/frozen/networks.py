"""Inference subset from NN_calibration_study_v09/frozen/src/networks.py."""

from dataclasses import dataclass
import numpy as np
from .special import expit, softmax
from .models import DESIGN, BITS, CODES
from .heads import Forecast


ARCH={
    "mlp32":((32,),"flat"),"mlp64":((64,),"flat"),
    "mlp64_32":((64,32),"flat"),"mlp128_64":((128,64),"flat"),
    "set_mean":((48,),"mean"),"set_sum":((48,),"sum"),"set_both":((40,),"both"),
    "physics6":((48,),"coef"),"physics_res":((48,),"res"),
    "candidate":((36,),"candidate"),"attention":((48,),"attention")}


CODEFEAT=np.c_[CODES/31-.5,BITS-.5].astype(np.float32)


D=DESIGN.astype(np.float32)


CAP=35.


UNIT=12.


@dataclass
class Inputs:
    flat: np.ndarray
    token: np.ndarray
    global_: np.ndarray
    mask: np.ndarray
    ref: np.ndarray
    best: np.ndarray


def encode(values,seen,ci,t,tol,scale,space):
    good=seen&np.isfinite(values)
    row=np.arange(len(values))
    ref0=values[row,np.argmin(np.where(good,np.abs(CODES-16),100),axis=1)]
    ref=np.where(good.any(1),ref0,t) if space!="absolute" else np.zeros(len(values))
    best=np.minimum(np.where(good,np.abs(values-t[:,None]),np.inf).min(1),CAP)
    v=np.where(good,(values-ref[:,None])/scale,0)
    # A numerical zero is meaningful only together with the two masks.
    q=np.c_[(ci+1)/6,ref/scale if space=="relative" else np.zeros(len(ci)),
            (t-ref)/scale,np.broadcast_to(tol,len(ci))/5,best/CAP].astype(np.float32)
    flat=np.c_[v,seen,good,q].astype(np.float32)
    token=np.concatenate([np.broadcast_to(CODEFEAT,(len(v),32,6)),v[:,:,None],
                          good[:,:,None],(seen&~good)[:,:,None]],axis=2).astype(np.float32)
    return Inputs(flat,token,q,seen,ref,best)


class Network:
    def __init__(self,arch,space,scale,seed=0):
        self.arch,self.space,self.scale=arch,space,scale
        widths,self.kind=ARCH[arch]
        self.params={}
        rng=np.random.default_rng(seed)
        def layer(name,a,b):
            self.params[name+"W"]=rng.normal(0,np.sqrt(2/(a+b)),(a,b)).astype(np.float32)
            self.params[name+"b"]=np.zeros(b,dtype=np.float32)
        d=101
        if self.kind in ("mean","sum","both","candidate","attention"):
            layer("token",9,24)
            d=24*(2 if self.kind=="both" else 1)+6
        if self.kind=="attention":
            layer("query",6,24)
        for i,k in enumerate(widths):
            layer(f"hidden{i}",d,k)
            d=k
        if self.kind=="candidate":
            layer("decoder",d+6,24)
            layer("out",24,5)
            self.params["outb"][1:3]=[2.4,-2.]
            self.params["outb"][4]=-1.5
        else:
            layer("out",d,160 if self.kind not in ("coef","res") else (134 if self.kind=="coef" else 166))
            b=self.params["outb"]
            skip=32 if self.kind not in ("coef","res") else 6
            b[skip:skip+32]=2.4
            b[skip+32:skip+64]=-2.
            b[skip+96:skip+128]=-1.5
        self.sigma=np.full(6,12.)
        self.temperature=np.ones(2)

    @property
    def size(self):
        return sum(x.size for x in self.params.values())

    def forward(self,x):
        p=self.params
        c={}
        kind=self.kind
        h=x.flat
        if kind in ("mean","sum","both","candidate","attention"):
            n=x.mask.sum(1,keepdims=True)
            glob=np.c_[x.global_,n/16].astype(np.float32)
            mask=x.mask[:,:,None]
            there=np.tanh(x.token@p["tokenW"]+p["tokenb"])
            s=(there*mask).sum(1)
            div=np.maximum(1,n).astype(np.float32)
            c.update(there=there,s=s,div=div,glob=glob)
            if kind=="attention":
                q=glob@p["queryW"]+p["queryb"]
                key=np.einsum("nd,ntd->nt",q,there)/np.sqrt(24.)
                w=softmax(np.where(x.mask,key,-1e8),axis=1).astype(np.float32)
                w=w*x.mask
                h=np.c_[np.einsum("nt,ntd->nd",w,there),glob]
                c.update(w=w,q=q)
            elif kind=="both":
                h=np.c_[s/div,s/4.,glob]
            else:
                h=np.c_[s/4. if kind=="sum" else s/div,glob]
        for k in range(len(ARCH[self.arch][0])):
            name=f"hidden{k}"
            new=np.tanh(h@p[name+"W"]+p[name+"b"])
            c[name]=(h,new)
            h=new
        c["h"]=h
        if kind=="candidate":
            width=h.shape[1]
            dec=np.tanh((h@p["decoderW"][:width])[:,None,:]+
                        (CODEFEAT@p["decoderW"][width:]+p["decoderb"])[None,:,:])
            c["dec"]=dec
            out=(dec@p["outW"]+p["outb"]).transpose(0,2,1)
        else:
            raw=h@p["outW"]+p["outb"]
            if kind in ("coef","res"):
                v=raw[:,:6]@D.T
                if kind=="res":
                    res=raw[:,134:]
                    c["res"]=res
                    v=v+.35*res
                out=np.concatenate([v[:,None,:],raw[:,6:134].reshape(-1,4,32)],axis=1)
            else:
                out=raw.reshape(-1,5,32)
        return out,c


    def predict(self,y,seen,ci,t,tol):
        x=encode(y,seen,ci,t,tol,self.scale,self.space)
        z,_=self.forward(x)
        pv=expit(z[:,1]/self.temperature[0])
        ph=pv*expit(z[:,2]/self.temperature[1])
        return Forecast(z[:,0]*self.scale+x.ref[:,None],np.broadcast_to(self.sigma[ci,None],y.shape),pv,
             ph,UNIT*np.logaddexp(0,z[:,3]),pv*expit(z[:,4])*x.best[:,None])


    @classmethod
    def load(cls,path):
        with np.load(path) as a:
            n=cls(str(a["arch"]),str(a["space"]),float(a["scale"]))
            n.params={k:a[k] for k in n.params}
            n.sigma=a["sigma"]
            n.temperature=a["temperature"]
            return n
