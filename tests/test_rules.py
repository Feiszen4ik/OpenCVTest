"""Проверка правил на искусственных руках (ладонь к камере, пальцы вверх)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rules import classify  # noqa: E402

BASES = {1: -0.30, 2: -0.10, 3: 0.10, 4: 0.28}  # x основания каждого пальца


def make_hand(fingers, thumb="side", spread=0.06):
    """fingers: 4 значения 'S' (прямой), 'F' (в кулак), 'C' (полусогнут)."""
    p = np.zeros((21, 3), dtype=np.float32)
    p[0] = [0, 0, 0]
    for k, state in enumerate(fingers, start=1):
        mcp_i = 1 + 4 * k
        x = BASES[k]
        if state == "S" and fingers[:2] == "SS" and k in (1, 2):
            x += (-spread if k == 1 else spread)
        mcp = np.array([BASES[k], -1.0, 0])
        if state == "S":
            pts = [mcp, mcp + [x - BASES[k], -0.45, 0], mcp + [(x - BASES[k]) * 1.6, -0.75, 0],
                   mcp + [(x - BASES[k]) * 2.2, -1.0, 0]]
        elif state == "F":
            pts = [mcp, mcp + [0, -0.40, 0], mcp + [0, -0.30, -0.30], mcp + [0, 0.05, -0.30]]
        else:  # curved
            pts = [mcp, mcp + [0, -0.40, 0], mcp + [0.08, -0.62, -0.20], mcp + [0.18, -0.72, -0.40]]
        for j, q in enumerate(pts):
            p[mcp_i + j] = q
    if thumb == "out":      # отведён в сторону (L, Y)
        th = [[-0.35, -0.25, 0], [-0.65, -0.40, 0], [-0.90, -0.50, 0], [-1.15, -0.60, 0]]
    elif thumb == "side":   # прижат сбоку к кулаку (A)
        th = [[-0.30, -0.30, 0], [-0.45, -0.60, 0], [-0.45, -0.95, -0.05], [-0.42, -1.25, -0.05]]
    elif thumb == "tip_index":   # касается кончика указательного (O, F)
        tip = p[8].copy()
        th = [[-0.30, -0.30, 0], [-0.40, -0.60, -0.1], tip + [-0.15, 0.10, 0], tip + [-0.05, 0.03, 0]]
    else:                   # 'mid' - касается среднего пальца (D)
        tip = p[10].copy()
        th = [[-0.30, -0.30, 0], [-0.30, -0.60, -0.2], tip + [-0.15, 0.10, -0.2], tip + [-0.02, 0.02, -0.2]]
    for j, q in enumerate(th):
        p[1 + j] = q
    # переводим в координаты кадра (0..1)
    p[:, :2] = p[:, :2] * 0.2 + [0.5, 0.8]
    p[:, 2] *= 0.2
    return p


@pytest.mark.parametrize("fingers,thumb,expected,spread", [
    ("SSSS", "side", "B", 0.0),
    ("SSSF", "side", "W", 0.06),
    ("SSFF", "side", "V", 0.15),
    ("SSFF", "side", "U", 0.0),
    ("SFFF", "out", "L", 0.0),
    ("SFFF", "mid", "D", 0.0),
    ("FFFS", "side", "I", 0.0),
    ("FFFS", "out", "Y", 0.0),
    ("FFFF", "side", "A", 0.0),
    ("CCCC", "tip_index", "O", 0.0),
    ("CCCC", "out", "C", 0.0),
])
def test_letters(fingers, thumb, expected, spread):
    assert classify(make_hand(fingers, thumb, spread)) == expected
