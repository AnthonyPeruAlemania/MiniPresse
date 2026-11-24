"""Beeinhaltet Funktionen für Datenvorverarbeitung"""

import numpy as np


def transform_position_signal(position: np.ndarray) -> np.ndarray:
    """Tranformiert Weg(Hin+Rückhub) in kontinuierlichen Wert"""
    pos_abs = np.cumsum(np.abs(np.diff(position, prepend=position[0])))
    # pos_rel = pos_abs / pos_abs.max()
    return pos_abs
