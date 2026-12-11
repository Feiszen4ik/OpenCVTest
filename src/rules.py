"""
Распознавание букв без обучения, по положению пальцев.

Работает для букв, которые легко отличить по форме руки:
A B C D F I L O U V W Y
Остальные буквы требуют обученной модели (collect_data.py + train_model.py).
"""

import numpy as np

RULE_LETTERS = "ABCDFILOUVWY"

# (основание, средний сустав, кончик) для указательного, среднего, безымянного, мизинца
FINGERS = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]


def _angle(a, b, c):
    """Угол сгиба в суставе b (0 - палец прямой, 180 - сложен пополам)."""
    v1, v2 = b - a, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def finger_states(pts):
    """Для каждого из 4 пальцев: 'straight', 'curved' или 'folded'."""
    states = []
    for mcp, pip, tip in FINGERS:
        bend = _angle(pts[mcp], pts[pip], pts[tip])
        # кончик ближе к запястью, чем средний сустав - значит палец загнут в кулак
        tucked = np.linalg.norm(pts[tip] - pts[0]) < np.linalg.norm(pts[pip] - pts[0])
        if bend < 35 and not tucked:
            states.append("straight")
        elif bend > 90 or tucked:
            states.append("folded")
        else:
            states.append("curved")
    return states


def classify(points, aspect=1.0):
    """
    points: 21x3 из MediaPipe (x, y в долях кадра).
    aspect: ширина/высота кадра, чтобы x и y были в одном масштабе.
    Возвращает букву или None.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(21, 3).copy()
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect
    palm = np.linalg.norm(pts[9] - pts[0]) + 1e-9   # запястье -> основание среднего пальца

    def d(i, j):
        return np.linalg.norm(pts[i] - pts[j]) / palm

    s = finger_states(pts)
    idx, mid, ring, pinky = s
    thumb_out = d(4, 5) > 0.75 and d(4, 9) > 0.9   # большой палец отведён в сторону

    straight = [x == "straight" for x in s]
    folded = [x == "folded" for x in s]

    if all(straight):
        return "B" if not thumb_out else None
    if straight[:3] == [True, True, True] and folded[3]:
        return "W"
    if straight[0] and straight[1] and folded[2] and folded[3]:
        return "V" if d(8, 12) > 0.35 else "U"
    if straight[0] and folded[1] and folded[2] and folded[3]:
        if thumb_out:
            return "L"
        if d(4, 12) < 0.45 or d(4, 10) < 0.45:
            return "D"
        return None
    if straight[3] and folded[0] and folded[1] and folded[2]:
        return "Y" if thumb_out else "I"
    if straight[1] and straight[2] and straight[3] and not straight[0] and d(4, 8) < 0.35:
        return "F"
    if all(folded):
        # A: большой палец прижат сбоку к кулаку и смотрит вверх
        # (если он лежит поперёк пальцев, ближе к среднему - это уже S или E)
        return "A" if d(4, 6) < 0.6 and d(4, 6) < d(4, 10) else None
    if not any(straight) and sum(x == "curved" for x in s) >= 3:
        return "O" if d(4, 8) < 0.35 else "C"
    return None
