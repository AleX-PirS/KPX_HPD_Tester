"""Inference subset from NN_calibration_study_v09/frozen/src/weight_model.py."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Validity:
    base: np.ndarray
    lr: np.ndarray
    failure: np.ndarray
    strength: float=.75
    decay: float=.12
