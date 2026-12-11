"""Тесты без камеры: признаки и обучение на искусственных данных.

    python -m pytest tests -q
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hand_tracker import landmarks_to_features  # noqa: E402
from train_model import train  # noqa: E402


def random_hand(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.3, 0.7, size=(21, 3)).astype(np.float32)


def test_feature_size():
    assert landmarks_to_features(random_hand(0)).shape == (63,)


def test_position_and_size_do_not_matter():
    hand = random_hand(1)
    moved = hand.copy()
    moved[:, :2] = moved[:, :2] * 0.5 + 0.2   # меньше и в другом месте кадра
    moved[:, 2] *= 0.5
    assert np.allclose(landmarks_to_features(hand), landmarks_to_features(moved), atol=1e-5)


def test_left_hand_is_mirrored():
    hand = random_hand(2)
    mirrored = hand.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    assert np.allclose(
        landmarks_to_features(hand, "Right"),
        landmarks_to_features(mirrored, "Left"),
        atol=1e-5,
    )


def test_training_on_fake_data(tmp_path):
    data = tmp_path / "landmarks.csv"
    rng = np.random.default_rng(42)
    with open(data, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + [f"{a}{i}" for i in range(21) for a in "xyz"])
        for k, letter in enumerate("ABCDE"):
            base = random_hand(100 + k)
            for _ in range(60):
                noisy = base + rng.normal(0, 0.01, base.shape)
                w.writerow([letter] + list(landmarks_to_features(noisy)))
    acc = train(str(data), str(tmp_path / "model.joblib"))
    assert acc > 0.9
