"""Inference subset from NN_calibration_study_v09/frozen/src/models.py."""

from dataclasses import dataclass
import numpy as np


CODES = np.arange(32)


BITS = np.c_[(CODES[:, None] >> np.arange(1, 5)) & 1, (CODES % 2 == 0)]


DESIGN = np.c_[np.ones(32), BITS.astype(float)-0.5]


@dataclass
class Priors:
    mean: np.ndarray
    covariance: np.ndarray
    coefficient: np.ndarray
    bit_cov: np.ndarray
    bit_noise: np.ndarray
    probability: np.ndarray
    failure_odds: np.ndarray
