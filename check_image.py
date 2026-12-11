"""
Проверка на фото (текшерүү): находит руку, рисует точки и букву,
результат сохраняет в screenshots/check_<имя>.png

    python check_image.py photo.jpg
"""

import os
import sys

import cv2
import joblib

from src.hand_tracker import HandTracker, draw_hand, hand_bbox, landmarks_to_features
from src import rules

MODEL_FILE = os.path.join("models", "asl_model.joblib")


def main():
    if len(sys.argv) < 2:
        print("Использование: python check_image.py <путь_к_фото>")
        return
    path = sys.argv[1]
    frame = cv2.imread(path)
    if frame is None:
        print("Не удалось открыть", path)
        return

    model = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
    tracker = HandTracker(video_mode=False, num_hands=4)
    hands = tracker.process(frame)
    print("Найдено рук:", len(hands))

    for hand in hands:
        draw_hand(frame, hand["points"])
        x1, y1, x2, y2 = hand_bbox(frame, hand["points"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        if model is not None:
            feats = landmarks_to_features(hand["points"], hand["handedness"])
            proba = model.predict_proba([feats])[0]
            letter = model.classes_[proba.argmax()]
            label = f"{letter} {proba.max():.0%}"
            print(" ", label)
        else:
            h, w = frame.shape[:2]
            label = rules.classify(hand["points"], aspect=w / h) or "?"
            print(" ", label)
        cv2.putText(frame, label, (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    os.makedirs("screenshots", exist_ok=True)
    out = os.path.join("screenshots", "check_" + os.path.splitext(os.path.basename(path))[0] + ".png")
    cv2.imwrite(out, frame)
    print("Сохранено:", out)
    tracker.close()


if __name__ == "__main__":
    main()
