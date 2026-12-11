"""
Запись своих жестов с веб-камеры.

Пример:
    python collect_data.py                 # все буквы A-Z
    python collect_data.py --letters ABC   # только A, B, C
    python collect_data.py --samples 200

Управление:
    ПРОБЕЛ - начать запись текущей буквы
    N      - пропустить букву
    Q      - выйти
"""

import argparse
import csv
import os
import string

import cv2

from src.hand_tracker import HandTracker, draw_hand, landmarks_to_features

DATA_FILE = os.path.join("data", "landmarks.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--letters", default=string.ascii_uppercase)
    parser.add_argument("--samples", type=int, default=150, help="примеров на букву")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    new_file = not os.path.exists(DATA_FILE)
    f = open(DATA_FILE, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["label"] + [f"{a}{i}" for i in range(21) for a in "xyz"])

    cap = cv2.VideoCapture(args.camera)
    print("Кликни по окну с камерой, иначе клавиши уйдут в терминал.")
    print("Покажи букву, нажми ПРОБЕЛ и держи жест. N - пропустить, Q - выход.")
    tracker = HandTracker(video_mode=True)

    for letter in args.letters.upper():
        recording, count = False, 0
        while count < args.samples:
            ok, frame = cap.read()
            if not ok:
                print("Камера не отдаёт кадры")
                return
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)

            if hands:
                draw_hand(frame, hands[0]["points"])
                if recording:
                    feats = landmarks_to_features(hands[0]["points"], hands[0]["handedness"])
                    writer.writerow([letter] + [f"{v:.5f}" for v in feats])
                    count += 1

            status = f"REC {count}/{args.samples}" if recording else "SPACE - start, N - skip"
            cv2.putText(frame, f"Letter: {letter}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, status, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if recording else (255, 255, 255), 2)
            if hands:
                cv2.putText(frame, "Hand: OK", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Hand: NOT FOUND", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Collect data", frame)

            key = cv2.waitKey(1)
            if key == -1:
                continue
            # учитываем и английскую, и русскую раскладку
            if key == 32:
                recording = True
                print(f"{letter}: запись пошла")
            elif key in (ord("n"), ord("N"), ord("т"), ord("Т")):
                break
            elif key in (ord("q"), ord("Q"), ord("й"), ord("Й"), 27):
                f.close()
                cap.release()
                cv2.destroyAllWindows()
                return
        print(f"{letter}: записано {count}")
        if count == 0:
            print("  (буква пропущена: пробел не нажимали или рука не была видна)")

    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Данные сохранены в", DATA_FILE)


if __name__ == "__main__":
    main()
