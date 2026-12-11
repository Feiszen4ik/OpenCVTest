"""Обёртка над MediaPipe Hand Landmarker + перевод точек руки в признаки."""

import os
import urllib.request

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "hand_landmarker.task")

# Пары точек, которые соединяем линиями при рисовании руки
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # большой палец
    (0, 5), (5, 6), (6, 7), (7, 8),          # указательный
    (5, 9), (9, 10), (10, 11), (11, 12),     # средний
    (9, 13), (13, 14), (14, 15), (15, 16),   # безымянный
    (13, 17), (17, 18), (18, 19), (19, 20),  # мизинец
    (0, 17),
]


def ensure_model(path=MODEL_PATH):
    """Скачивает модель руки при первом запуске (~8 МБ)."""
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Скачиваю модель MediaPipe hand_landmarker.task ...")
    tmp = path + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(
            "Не получилось скачать модель. Скачай вручную по ссылке\n"
            f"{MODEL_URL}\nи положи файл в {path}"
        ) from e
    print("Готово:", path)
    return path


def landmarks_to_features(points, handedness="Right"):
    """
    points: массив 21x3 (x, y, z) из MediaPipe.
    Возвращает вектор из 63 чисел, который не зависит от того,
    где рука в кадре, какого она размера и левая она или правая.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(21, 3).copy()
    pts -= pts[0]                      # запястье в начало координат
    if handedness == "Left":
        pts[:, 0] *= -1                # левую руку отражаем в правую
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts /= scale
    return pts.flatten()


class HandTracker:
    def __init__(self, video_mode=True, num_hands=1):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.video_mode = video_mode
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._ts = 0

    def process(self, frame_bgr):
        """Возвращает список рук: [{'points': 21x3, 'handedness': 'Left'/'Right'}]."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.video_mode:
            self._ts += 33  # время кадра в мс должно только расти
            result = self.landmarker.detect_for_video(image, self._ts)
        else:
            result = self.landmarker.detect(image)

        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            side = "Right"
            if result.handedness and result.handedness[i]:
                side = result.handedness[i][0].category_name
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            hands.append({"points": pts, "handedness": side})
        return hands

    def close(self):
        self.landmarker.close()


def draw_hand(frame, points, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    xy = [(int(x * w), int(y * h)) for x, y, _ in points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)
    for p in xy:
        cv2.circle(frame, p, 4, color, -1)
    return frame


def hand_bbox(frame, points, pad=20):
    h, w = frame.shape[:2]
    xs, ys = points[:, 0] * w, points[:, 1] * h
    x1, y1 = max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0)
    x2, y2 = min(int(xs.max()) + pad, w - 1), min(int(ys.max()) + pad, h - 1)
    return x1, y1, x2, y2
