"""Dataset constants for Quidel LFA strip images."""

import numpy as np

# Dilution index -> concentration in ng/mL
CONCENTRATION_MAP = {
    0: 0.0,          # negative control
    1: 10.0,
    2: 5.0,
    3: 2.5,
    4: 1.25,
    5: 0.625,
    6: 0.3125,
    7: 0.156,
    8: 0.078,
    9: 0.0195,
    10: 0.009765625,
}

CLASS_NAMES = [
    'negative', '10.00 ng/mL', '5.00 ng/mL', '2.50 ng/mL',
    '1.25 ng/mL', '0.625 ng/mL', '0.3125 ng/mL', '0.1563 ng/mL',
    '0.0781 ng/mL', '0.0391 ng/mL', '0.0195 ng/mL', '0.009765625 ng/mL',
    'invalid',
]

NUM_DILUTION_CLASSES = 12
NUM_ALL_CLASSES = 13

# Access Bio dataset uses only the first 6 dilution levels
CONCENTRATION_MAP_6CLASS = {k: v for k, v in CONCENTRATION_MAP.items() if k <= 5}
NUM_DILUTION_CLASSES_6 = 6

def dilution_to_log2(dilution_idx):
    """Convert dilution index to log2(concentration + epsilon)."""
    conc = CONCENTRATION_MAP.get(dilution_idx, 0.0)
    return np.log2(conc + 0.001)
