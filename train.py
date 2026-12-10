"""Шаг 2. Обучение на ваших записях.

python train.py                  сравнить три модели и сохранить лучшую
python train.py --model forest   обучить выбранную: logreg, forest или mlp
"""
import argparse

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, FEATURES, LABELS, MODEL_FILE, WINDOW, features

MIN_CLIPS = 5
STRIDE = 0.25     # из одной записи берём несколько окон со сдвигом 0.25 с

# Здесь можно экспериментировать: меняйте числа и смотрите, как меняется точность.
MODELS = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced")),
    "forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                     class_weight="balanced", random_state=0),
    "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.01,
                                                         max_iter=2000, random_state=0)),
}


def load():
    X, y, clips = [], [], []
    for label, cls in LABELS.items():
        files = sorted((DATA / label).glob("*.npz"))
        if len(files) < MIN_CLIPS:
            raise SystemExit(f"В data/{label} записей: {len(files)}, нужно хотя бы {MIN_CLIPS}. "
                             "Запустите python collect.py")
        for f in files:
            with np.load(f) as d:
                times, points = d["times"], d["points"]
            for end in np.arange(WINDOW, times[-1] + 1e-6, STRIDE):
                x = features(times, points, end)
                if x is not None:
                    X.append(x)
                    y.append(cls)
                    clips.append(f"{label}/{f.name}")
    return np.array(X), np.array(y), np.array(clips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS)
    chosen = ap.parse_args().model
    X, y, clips = load()
    print(f"Записей: {len(set(clips))}, окон: {len(y)} (взмах {y.sum()}, не взмах {(y == 0).sum()})\n")

    # Окна одной записи почти одинаковые. Поэтому запись целиком попадает либо в обучение,
    # либо в проверку, иначе точность получится завышенной.
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    print("Точность на записях, которых модель не видела:")
    results = {}
    for name in ([chosen] if chosen else MODELS):
        pred = cross_val_predict(MODELS[name], X, y, groups=clips, cv=folds)
        results[name] = (balanced_accuracy_score(y, pred), pred)
        print(f"  {name:7} {results[name][0]:.1%}")
    best = max(results, key=lambda n: results[n][0])
    pred = results[best][1]

    (tn, fp), (fn, tp) = confusion_matrix(y, pred, labels=[0, 1])
    print(f"\nМодель {best}, ошибки по окнам:")
    print(f"  взмахи:    узнала {tp}, пропустила {fn}")
    print(f"  не взмахи: узнала {tn}, приняла за взмах {fp}")
    bad = sorted({c for c, ok in zip(clips, pred == y) if not ok})
    if bad:
        print("  записи с ошибками: " + ", ".join(bad[:8]) + (" ..." if len(bad) > 8 else ""))

    diff = (X[y == 1].mean(0) - X[y == 0].mean(0)) / (X.std(0) + 1e-6)
    print("\nЧем взмахи сильнее всего отличаются (среднее: взмах / не взмах):")
    for i in np.argsort(-np.abs(diff))[:5]:
        print(f"  {FEATURES[i]:22} {X[y == 1, i].mean():.2f} / {X[y == 0, i].mean():.2f}")

    model = MODELS[best].fit(X, y)      # итоговая модель учится на всех записях
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"\nСохранил {MODEL_FILE.relative_to(MODEL_FILE.parent.parent)}. Дальше: python live.py")


if __name__ == "__main__":
    main()
