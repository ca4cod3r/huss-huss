"""Шаг 1. Запись примеров с камеры.

1 - записать взмах, 2 - записать НЕ взмах, 0 - удалить последнюю запись, Esc - выход.
"""
import argparse
import time
from datetime import datetime

import cv2
import numpy as np

from common import (DATA, LABELS, WINDOW, HandTracker, draw_hand, draw_texts, features,
                    open_camera, window_closed)

COUNTDOWN, RECORD = 1.0, 3.0
TITLE = "collect"
HINTS = {
    "wave": ["машите не спеша", "машите быстро", "машите левой рукой", "машите подальше от камеры",
             "машите только кистью", "машите всей рукой"],
    "other": ["держите ладонь неподвижно", "ведите руку в одну сторону", "двигайте рукой вверх-вниз",
              "сжимайте и разжимайте кулак", "показывайте пальцем", "поправьте волосы или очки",
              "крутите кистью", "жестикулируйте, как в разговоре"],
}
NAMES = {"wave": "ВЗМАХ", "other": "НЕ взмах"}


def save_clip(label, times, points):
    """Сохраняет запись. Возвращает путь или None, если руку было плохо видно."""
    times = np.array(times)
    points = np.array(points, np.float32)
    if len(times) == 0 or features(times, points, times[0] + WINDOW) is None \
            or features(times, points, times[-1]) is None:
        return None
    folder = DATA / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}.npz"
    np.savez_compressed(path, times=times - times[0], points=points)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int)
    cap, track = open_camera(ap.parse_args().camera), HandTracker()
    counts = {k: len(list((DATA / k).glob("*.npz"))) for k in LABELS}
    label, pressed, saved, message = None, 0.0, [], "Нажмите 1 или 2"
    times, points = [], []
    start = time.perf_counter()
    cv2.namedWindow(TITLE)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Камера перестала отдавать кадры.")
            break
        now = time.perf_counter() - start
        frame = cv2.flip(frame, 1)
        hand = next(iter(track(frame, now)), None)     # учимся на одной руке за раз
        draw_hand(frame, hand)
        h = frame.shape[0]
        texts = [(f"взмахов: {counts['wave']}   не взмахов: {counts['other']}", (12, 8), 24, (255, 255, 255)),
                 ("1 взмах   2 не взмах   0 удалить последнюю   Esc выход", (12, h - 34), 20, (200, 200, 200))]

        if label is None:
            texts.append((message, (12, 42), 24, (255, 220, 80)))
        else:
            hint = HINTS[label][counts[label] % len(HINTS[label])]
            texts.append((f"{NAMES[label]}: {hint}", (12, 42), 24, (255, 220, 80)))
            passed = now - pressed
            if passed < COUNTDOWN:
                texts.append(("приготовьтесь...", (12, 76), 28, (255, 255, 255)))
            elif passed < COUNTDOWN + RECORD:
                times.append(now)
                points.append(hand if hand is not None else np.full((21, 2), np.nan))
                texts.append((f"ЗАПИСЬ {COUNTDOWN + RECORD - passed:.1f}", (12, 76), 28, (255, 80, 80)))
            else:
                path = save_clip(label, times, points)
                if path:
                    saved.append((label, path))
                    counts[label] += 1
                    message = "Сохранено. Дальше: 1 или 2"
                else:
                    message = "Не сохранил: руку было плохо видно"
                label = None

        cv2.imshow(TITLE, draw_texts(frame, texts))
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or window_closed(TITLE):
            break
        if label is None and key in (ord("1"), ord("2")):
            label, pressed = ("wave" if key == ord("1") else "other"), now
            times, points = [], []
        elif label is None and key == ord("0") and saved:
            old, path = saved.pop()
            path.unlink(missing_ok=True)
            counts[old] -= 1
            message = f"Удалил последнюю запись ({NAMES[old]})"

    cap.release()
    cv2.destroyAllWindows()
    print(f"Всего записей: взмахов {counts['wave']}, не взмахов {counts['other']}")


if __name__ == "__main__":
    main()
