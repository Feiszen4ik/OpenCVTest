"""
Распознавание жестового алфавита с веб-камеры.

Управление:
    S         - сохранить скриншот в папку screenshots/
    ПРОБЕЛ    - поставить пробел
    BACKSPACE - стереть последнюю букву
    C         - очистить текст
    Q / ESC   - выход
"""

import argparse
import os
import time
from collections import deque

import cv2
import joblib
import numpy as np

from src.hand_tracker import HandTracker, draw_hand, hand_bbox, landmarks_to_features
from src import rules

MODEL_FILE = os.path.join("models", "asl_model.joblib")


def save_screenshot(frame):
    os.makedirs("screenshots", exist_ok=True)
    name = time.strftime("screenshot_%Y%m%d_%H%M%S.png")
    path = os.path.join("screenshots", name)
    cv2.imwrite(path, frame)
    print("Скриншот:", path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.6, help="минимальная уверенность")
    parser.add_argument("--hold", type=int, default=15, help="сколько кадров держать жест, чтобы буква добавилась")
    parser.add_argument("--rules", action="store_true", help="режим без обучения, по положению пальцев")
    args = parser.parse_args()

    model = None
    if not args.rules and os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
        print("Режим: обученная модель")
    else:
        print("Режим: правила без обучения. Буквы:", " ".join(rules.RULE_LETTERS))

    cap = cv2.VideoCapture(args.camera)
    tracker = HandTracker(video_mode=True)
    history = deque(maxlen=args.hold)
    text, last_added = "", None
    flash_until = 0
    prev_t = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Камера не отдаёт кадры")
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)

        letter, conf = None, 0.0
        if hands:
            hand = hands[0]
            draw_hand(frame, hand["points"])
            if model is not None:
                feats = landmarks_to_features(hand["points"], hand["handedness"])
                proba = model.predict_proba([feats])[0]
                best = int(np.argmax(proba))
                letter, conf = model.classes_[best], float(proba[best])
            else:
                fh, fw = frame.shape[:2]
                letter = rules.classify(hand["points"], aspect=fw / fh)
                conf = 1.0 if letter else 0.0

            x1, y1, x2, y2 = hand_bbox(frame, hand["points"])
            color = (0, 200, 0) if conf >= args.threshold else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = (f"{letter} {conf:.0%}" if model is not None else letter) if letter else "?"
            cv2.putText(frame, label, (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

        # Буква добавляется, если жест держат стабильно N кадров подряд
        history.append(letter if conf >= args.threshold else None)
        if len(history) == history.maxlen and len(set(history)) == 1 and history[0]:
            if history[0] != last_added:
                text += history[0]
                last_added = history[0]
        if not hands:
            last_added = None  # убрал руку - можно повторить ту же букву

        # Панель с текстом и FPS
        now = time.time()
        fps = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, "Text: " + text[-30:], (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        mode = "MODEL" if model is not None else "RULES: " + rules.RULE_LETTERS
        cv2.putText(frame, mode, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS {fps:.0f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(frame, "S-screenshot  C-clear  Q-quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("s"), ord("S")):
            save_screenshot(frame)
            flash_until = now + 0.8
        elif key == ord(" "):
            text += " "
        elif key == 8:  # Backspace
            text = text[:-1]
        elif key in (ord("c"), ord("C")):
            text = ""
        elif key in (ord("q"), ord("Q"), 27):
            break

        if now < flash_until:
            cv2.putText(frame, "Saved!", (w // 2 - 70, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        cv2.imshow("Sign Language Alphabet", frame)

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
