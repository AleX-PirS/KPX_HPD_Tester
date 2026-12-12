"""Inference subset from NN_calibration_study_v09/frozen/src/query.py."""

import numpy as np


def bayes_update(mu,cov,idx,response,design,noise):
    if not len(idx):
        return
    d=design
    u=np.einsum("nij,nj->ni",cov[idx],d)
    den=noise+np.einsum("ni,ni->n",u,d)
    delta=response-np.einsum("ni,ni->n",mu[idx],d)
    mu[idx]+=u*(delta/den)[:,None]
    cov[idx]-=u[:,:,None]*u[:,None,:]/den[:,None,None]
