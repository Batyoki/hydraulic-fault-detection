"""Classify the condition of 4 hydraulic components from 17 multi-rate sensors.

Two validation schemes are reported for every component:
  * shuffled stratified 5-fold (the number most papers quote), and
  * blocked 5-fold, where folds are contiguous runs of cycles, so neighbouring,
    near-identical cycles never sit on both sides of a split, and
  * segment-grouped 5-fold: the rig was operated in long stretches with a fixed
    cooler + accumulator setting; whole stretches are held out together.
    This is the scheme used for the ablation and the confusion matrices.
Plus a sensor-group ablation: how well does each sensor family alone do?

    python src/train.py
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from features import GROUPS, ROOT, TARGETS, build_features, sensor_of

OUT = ROOT / "results"
SEED = 0


def models():
    return {
        "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "xgboost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.5, n_jobs=-1, random_state=SEED),
    }


def cv_predict(model, X, y, splits):
    pred = np.empty_like(y)
    for tr, va in splits:
        pred[va] = clone(model).fit(X[tr], y[tr]).predict(X[va])
    return pred


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("building features ...")
    Xdf, prof = build_features()
    X = Xdf.to_numpy()
    n = len(X)
    print(f"{n} cycles x {X.shape[1]} features from {len(set(map(sensor_of, Xdf.columns)))} sensors")

    blocks = np.arange(n) * 5 // n  # 5 contiguous blocks of cycles
    slow = prof[["cooler", "accumulator"]].astype(str).agg("|".join, axis=1)
    segments = (slow != slow.shift()).cumsum().to_numpy()  # runs of constant slow settings
    print(f"{segments.max()} experiment segments (runs of constant cooler + accumulator setting)")
    report = {"n_cycles": n, "n_features": X.shape[1], "components": {}}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    for ax, (comp, labels) in zip(axes, TARGETS.items()):
        le = LabelEncoder().fit(prof[comp])
        y = le.transform(prof[comp])
        strat = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
        blocked = list(GroupKFold(5).split(X, y, blocks))
        seg = list(GroupKFold(5).split(X, y, segments))
        res = {"classes": {str(c): labels[c] for c in le.classes_},
               "class_counts": {str(k): int(v) for k, v in prof[comp].value_counts().sort_index().items()}}
        best_pred, best_f1 = None, -1
        for name, m in models().items():
            p_s = cv_predict(m, X, y, strat)
            p_b = cv_predict(m, X, y, blocked)
            p_g = cv_predict(m, X, y, seg)
            f_s, f_b, f_g = (f1_score(y, q, average="macro") for q in (p_s, p_b, p_g))
            res[name] = {"stratified_macro_f1": round(f_s, 4), "blocked_macro_f1": round(f_b, 4),
                         "segment_macro_f1": round(f_g, 4)}
            print(f"{comp:12s} {name:14s} stratified F1 {f_s:.4f}   blocked F1 {f_b:.4f}   segment F1 {f_g:.4f}")
            if f_g > best_f1:
                best_f1, best_pred, best_name = f_g, p_g, name

        # sensor-group ablation with random forest, segment-grouped CV
        abl = {}
        for g, sens in GROUPS.items():
            cols = [i for i, c in enumerate(Xdf.columns) if sensor_of(c) in sens]
            p = cv_predict(models()["random_forest"], X[:, cols], y, seg)
            abl[g] = round(f1_score(y, p, average="macro"), 4)
        res["sensor_group_ablation_segment_f1_rf"] = abl
        print(f"{'':12s} ablation (RF, segment CV): {abl}")

        # top features from a forest fit on everything
        rf = clone(models()["random_forest"]).fit(X, y)
        imp = pd.Series(rf.feature_importances_, index=Xdf.columns).sort_values(ascending=False)
        res["top_features"] = imp.head(8).round(4).to_dict()
        joblib.dump({"model": rf, "label_encoder": le, "columns": list(Xdf.columns)},
                    OUT / f"model_{comp}.joblib")

        cm = confusion_matrix(y, best_pred)
        ConfusionMatrixDisplay(cm, display_labels=[f"{c}" for c in le.classes_]).plot(ax=ax, colorbar=False)
        ax.set_title(f"{comp} — {best_name}, segment-grouped CV\nmacro-F1 {best_f1:.3f}", fontsize=10)
        report["components"][comp] = res

    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices_segment_cv.png", dpi=110)
    plt.close(fig)

    # ablation heatmap
    comps = list(TARGETS)
    A = pd.DataFrame({c: report["components"][c]["sensor_group_ablation_segment_f1_rf"] for c in comps})
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(A.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(comps)), comps)
    ax.set_yticks(range(len(A)), A.index)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A.iat[i, j]:.2f}", ha="center", va="center",
                    color="white" if A.iat[i, j] < 0.6 else "black", fontsize=9)
    ax.set_title("Macro-F1 using one sensor family only (RF, segment-grouped CV)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / "sensor_group_ablation.png", dpi=110)
    plt.close(fig)

    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))

    L = ["# Results", "", f"{n} cycles, {X.shape[1]} features per cycle.", "",
         "Macro-F1 under three validation schemes (5 folds each):", "",
         "| Component | Classes | Model | Shuffled stratified | Segment-grouped | Contiguous blocks |",
         "|---|---|---|---|---|---|"]
    for c in comps:
        r = report["components"][c]
        for mname in ("random_forest", "xgboost"):
            q = r[mname]
            L.append(f"| {c} | {len(r['classes'])} | {mname} | {q['stratified_macro_f1']:.3f} | "
                     f"{q['segment_macro_f1']:.3f} | {q['blocked_macro_f1']:.3f} |")
    L += ["", f"{int(segments.max())} experiment segments (runs of constant cooler + accumulator setting).", "",
          "## Sensor-family ablation (RF, segment-grouped macro-F1)", "",
          "| Sensor family | " + " | ".join(comps) + " |", "|---|" + "---|" * len(comps)]
    for g in A.index:
        L.append(f"| {g} | " + " | ".join(f"{A.at[g, c]:.2f}" for c in comps) + " |")
    L += ["", "## Most important features (RF, all data)", ""]
    for c in comps:
        L.append(f"- **{c}**: " + ", ".join(list(report["components"][c]["top_features"])[:5]))
    (OUT / "metrics.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
