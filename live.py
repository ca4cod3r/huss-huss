"""Шаг 3. Живая проверка: две руки сразу, звук huss.mp3 на каждый взмах. Esc - выход."""
import argparse
import time
from collections import deque

import cv2
import joblib
import numpy as np

from common import (MODEL_FILE, SOUND_FILE, WINDOW, HandSlots, HandTracker, Sound, Turns, draw_hand,
                    draw_texts, features, hand_size, open_camera, window_closed)

TITLE = "live"
NO_HAND = np.full((21, 2), np.nan, np.float32)


class WaveDetector:
    """Следит за одной рукой. Модель решает, машет ли рука, а каждый взмах в одну
    сторону считаем по смене направления движения."""

    SWING = 0.4      # насколько (в размерах кисти) рука должна пойти назад, чтобы засчитать взмах
    MIN_GAP = 0.15   # не чаще одного взмаха за столько секунд

    def __init__(self, model, on=0.7, off=0.4, confirm=3):
        self.model, self.on, self.off, self.confirm = model, on, off, confirm
        self.count = 0
        self.reset()

    def reset(self):
        """Забыть историю: в кадре другая рука."""
        self.buffer, self.sizes, self.turns = deque(), deque(maxlen=30), Turns()
        self.streak, self.waving, self.prob, self.last_swing = 0, False, 0.0, -1e9

    def update(self, t, hand):
        """Возвращает True в момент каждого взмаха."""
        self.buffer.append((t, NO_HAND if hand is None else hand))
        while self.buffer[0][0] <= t - WINDOW:
            self.buffer.popleft()
        turned = False
        if hand is not None:
            self.sizes.append(hand_size(hand))
            turned = self.turns.step(hand[[8, 12, 16, 20], 0].mean(),
                                     self.SWING * float(np.median(self.sizes)))

        x = features(np.array([b[0] for b in self.buffer]), np.array([b[1] for b in self.buffer]), t)
        self.prob = 0.0 if x is None else float(self.model.predict_proba(x[None])[0, 1])
        self.streak = self.streak + 1 if self.prob >= self.on else 0
        started = False
        if self.waving:
            self.waving = self.prob >= self.off
        elif self.streak >= self.confirm:
            self.waving = started = True

        if self.waving and (turned or started) and t - self.last_swing >= self.MIN_GAP:
            self.last_swing = t
            self.count += 1
            return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int)
    ap.add_argument("--threshold", type=float, default=0.7, help="выше = меньше ложных срабатываний")
    args = ap.parse_args()
    if not MODEL_FILE.exists():
        raise SystemExit("Модель ещё не обучена. Сначала python collect.py, потом python train.py")
    model, sound = joblib.load(MODEL_FILE), Sound(SOUND_FILE)
    detectors = [WaveDetector(model, on=args.threshold, off=args.threshold * 0.6) for _ in range(2)]
    cap, track, slots = open_camera(args.camera), HandTracker(num_hands=2), HandSlots(2)
    start = time.perf_counter()
    cv2.namedWindow(TITLE)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Камера перестала отдавать кадры.")
            break
        now = time.perf_counter() - start
        frame = cv2.flip(frame, 1)
        h = frame.shape[0]
        texts = []
        for detector, (hand, is_new) in zip(detectors, slots(track(frame, now), now)):
            if is_new:
                detector.reset()
            if detector.update(now, hand):
                sound.play()
            if hand is None:
                continue
            draw_hand(frame, hand)
            x, y = int(hand[:, 0].min() * h), int(hand[:, 1].max() * h)
            y = min(y + 6, h - 50)
            if now - detector.last_swing < 0.25:
                texts.append(("ХАС!", (x, y), 44, (90, 255, 90)))
            else:
                texts.append((f"{detector.prob:.0%}", (x, y), 22, (255, 255, 255)))
        texts.append((f"взмахов: {sum(d.count for d in detectors)}", (12, 8), 28, (255, 255, 255)))
        cv2.imshow(TITLE, draw_texts(frame, texts))
        if cv2.waitKey(1) & 0xFF == 27 or window_closed(TITLE):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
