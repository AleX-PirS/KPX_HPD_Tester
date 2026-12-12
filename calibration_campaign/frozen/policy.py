"""Inference subset from NN_calibration_study_v09/frozen/src/policy.py."""

import numpy as np
from .special import ndtr


def normal_density(z):
    return np.exp(-.5*z*z)/np.sqrt(2*np.pi)


def gaussian_metrics(mu,sd,target,tol,best,p):
    d=np.asarray(mu)-target[:,None]
    s=np.maximum(sd,.3)
    t=np.broadcast_to(tol,len(d))[:,None]
    near=p*(ndtr((t-d)/s)-ndtr((-t-d)/s))
    u=np.clip(d/s,-45.,45.)
    absmean=2*s*normal_density(u)+d*(2*ndtr(u)-1)
    w=best[:,None]
    a,b,c=(-w-d)/s,-d/s,(w-d)/s
    left=(w+d)*(ndtr(b)-ndtr(a))+s*(normal_density(a)-normal_density(b))
    right=(w-d)*(ndtr(c)-ndtr(b))+s*(normal_density(c)-normal_density(b))
    return np.clip(near,0,p),absmean,p*np.clip(left+right,0,w)
