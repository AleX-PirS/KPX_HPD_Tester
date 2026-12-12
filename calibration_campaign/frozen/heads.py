"""Inference subset from NN_calibration_study_v09/frozen/src/heads.py."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Forecast:
    mu: np.ndarray
    sd: np.ndarray
    valid_probability: np.ndarray
    hit: np.ndarray = None
    absolute: np.ndarray = None
    improvement: np.ndarray = None
