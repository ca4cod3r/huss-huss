"""Общие части: камера, поиск рук, признаки движения, звук."""
import ctypes
from itertools import permutations
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SOUND_FILE = ROOT / "huss.mp3"
MODEL_FILE = ROOT / "models" / "wave_model.joblib"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"

LABELS = {"wave": 1, "other": 0}   # имя папки в data/ -> класс
WINDOW = 1.5                       # модель смотрит на последние 1.5 секунды
STEPS = 30                         # к скольким точкам во времени приводим окно


# ---------- камера ----------

def open_camera(index=None):
    """Открывает камеру. Без index берёт первую, которая даёт не чёрную картинку."""
    for i in ([index] if index is not None else range(5)):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = False, None
            for _ in range(20):            # первые кадры у камер часто тёмные
                ok, frame = cap.read()
            if ok and (index is not None or frame.mean() > 10):
                print(f"Камера {i}: {frame.shape[1]}x{frame.shape[0]}")
                return cap
        cap.release()
    raise SystemExit("Не нашёл рабочую камеру. Закройте программы, которые её занимают, "
                     "или укажите номер: --camera 0, --camera 1 ...")


# ---------- поиск рук (готовая нейросеть MediaPipe) ----------

class HandTracker:
    def __init__(self, num_hands=1):
        v = mp.tasks.vision
        self.net = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=HAND_MODEL.read_bytes()),
            running_mode=v.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.4))
        self.last_ms = -1

    def __call__(self, frame, t):
        """Возвращает список рук. Рука - 21 точка (x, y) в долях высоты кадра."""
        self.last_ms = max(self.last_ms + 1, int(t * 1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.net.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.last_ms)
        aspect = frame.shape[1] / frame.shape[0]
        hands = []
        for landmarks in res.hand_landmarks:
            hand = np.array([(p.x * aspect, p.y) for p in landmarks], np.float32)
            # иногда сеть находит одну и ту же руку дважды
            if all(np.linalg.norm(hand - h, axis=1).mean() > 0.35 * hand_size(h) for h in hands):
                hands.append(hand)
        return hands


def hand_size(hand):
    """Расстояние от запястья до основания среднего пальца."""
    return float(np.linalg.norm(hand[9] - hand[0])) + 1e-6


class HandSlots:
    """Следит, какая рука где: сеть отдаёт руки в случайном порядке, а нам нужна
    отдельная непрерывная история для каждой."""

    MAX_JUMP = 0.6      # дальше этого (в долях высоты кадра) рука за кадр не прыгнет
    FORGET = 0.5        # через столько секунд без руки её место свободно

    def __init__(self, n=2):
        self.pos, self.seen = [None] * n, [-1e9] * n

    def __call__(self, hands, t):
        """Возвращает для каждого места пару (рука или None, новая ли это рука)."""
        centers = [h.mean(axis=0) for h in hands]

        def cost(i, slot):
            if t - self.seen[slot] > self.FORGET:
                return self.MAX_JUMP
            return min(self.MAX_JUMP, float(np.linalg.norm(centers[i] - self.pos[slot])))

        n = len(self.pos)
        best = min(permutations(range(n), len(hands)),
                   key=lambda slots: sum(cost(i, s) for i, s in enumerate(slots)))
        out = [(None, False)] * n
        for i, slot in enumerate(best):
            out[slot] = (hands[i], cost(i, slot) >= self.MAX_JUMP)
        for i, slot in enumerate(best):
            self.pos[slot], self.seen[slot] = centers[i], t
        return out


# ---------- признаки: из движения руки делаем 18 чисел ----------

SIGNALS = ["ладонь X", "ладонь Y", "наклон X", "наклон Y"]
FEATURES = [f"{s}: {m}" for s in SIGNALS for m in ("размах", "путь", "развороты", "сдвиг")] \
    + ["пальцы раскрыты", "пальцы вверх"]


class Turns:
    """Ловит моменты, когда движение сменило направление. Дрожь меньше threshold не считает."""

    def __init__(self):
        self.direction, self.extreme = 0, None

    def step(self, x, threshold):
        if self.extreme is None:
            self.extreme = x
        elif self.direction == 0:
            if abs(x - self.extreme) > threshold:
                self.direction, self.extreme = np.sign(x - self.extreme), x
        elif (x - self.extreme) * self.direction > 0:
            self.extreme = x
        elif abs(x - self.extreme) > threshold:
            self.direction, self.extreme = -self.direction, x
            return True
        return False


def count_turns(signal, threshold=0.15):
    turns = Turns()
    return sum(turns.step(x, threshold) for x in signal)


def features(times, points, end):
    """Признаки для окна [end - WINDOW, end]. None, если руку видно слишком мало.

    times: (T,), points: (T, 21, 2); кадры без руки заполнены NaN.
    """
    inside = (times > end - WINDOW) & (times <= end)
    seen = inside & ~np.isnan(points[:, 0, 0])
    if seen.sum() < 8 or seen.sum() < 0.5 * inside.sum():
        return None
    t, p = times[seen], points[seen]
    if t[-1] - t[0] < 0.6 * WINDOW:
        return None

    # делим на размер кисти, чтобы расстояние до камеры не влияло
    size = np.median(np.linalg.norm(p[:, 9] - p[:, 0], axis=1)) + 1e-6
    palm = p[:, [0, 5, 9, 13, 17]].mean(axis=1) / size
    lean = (p[:, [8, 12, 16, 20]].mean(axis=1) - p[:, 0]) / size

    # одинаковое число точек при любом FPS
    grid = np.linspace(t[0], t[-1], STEPS)
    out = []
    for raw in (palm[:, 0], palm[:, 1], lean[:, 0], lean[:, 1]):
        s = np.interp(grid, t, raw)
        out += [np.ptp(s), np.abs(np.diff(s)).sum(), count_turns(s), abs(s[-1] - s[0])]
    out += [np.linalg.norm(lean, axis=1).mean(), -lean[:, 1].mean()]
    return np.array(out, np.float32)


# ---------- звук (встроенный проигрыватель Windows) ----------

class Sound:
    """Играет mp3 без остановки видео. Несколько копий, чтобы звуки двух рук накладывались."""

    def __init__(self, path, copies=4):
        self.copies, self.next = copies, 0
        if not path.exists():
            raise SystemExit(f"Нет файла {path.name}. Положите его рядом с live.py")
        for i in range(copies):
            self._send(f'open "{path}" type mpegvideo alias snd{i}')

    def _send(self, command):
        error = ctypes.windll.winmm.mciSendStringW(command, None, 0, None)
        if error:
            text = ctypes.create_unicode_buffer(256)
            ctypes.windll.winmm.mciGetErrorStringW(error, text, 256)
            raise SystemExit(f"Звук не работает: {text.value}")

    def play(self):
        self._send(f"play snd{self.next} from 0")
        self.next = (self.next + 1) % self.copies


# ---------- рисование ----------

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]
_fonts = {}


def draw_hand(frame, points):
    if points is None:
        return
    px = (points * frame.shape[0]).astype(int)
    for a, b in BONES:
        cv2.line(frame, px[a].tolist(), px[b].tolist(), (0, 200, 120), 2)
    for p in px:
        cv2.circle(frame, p.tolist(), 4, (255, 255, 255), -1)


def draw_texts(frame, texts):
    """texts: список (строка, (x, y), размер, цвет RGB). PIL нужен ради кириллицы."""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for text, xy, size, color in texts:
        if size not in _fonts:
            _fonts[size] = ImageFont.truetype("arial.ttf", size)
        d.text(xy, text, font=_fonts[size], fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def window_closed(name):
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
