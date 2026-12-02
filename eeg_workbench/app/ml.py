"""Epoch extraction, classifier comparison, and classifier-driven workload timelines."""
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import features, service

CLASSIFIERS = {
    "lda": ("Linear Discriminant Analysis",
            lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
    "logreg": ("Logistic Regression",
               lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    "svm": ("Support Vector Machine (RBF)",
            lambda: make_pipeline(StandardScaler(), SVC(random_state=0))),
    "rf": ("Random Forest",
           lambda: RandomForestClassifier(n_estimators=200, random_state=0)),
    "knn": ("k-Nearest Neighbors (k=5)",
            lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
}


def positive_probability(model, X, positive_label) -> np.ndarray:
    """P(positive_label) per row. SVM has no native probabilities, so its decision function is
    passed through a sigmoid/softmax: ordering is meaningful, the exact values are uncalibrated."""
    col = list(model.classes_).index(positive_label)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, col]
    d = model.decision_function(X)
    if d.ndim == 1:                                  # binary: d > 0 means classes_[1]
        p1 = 1 / (1 + np.exp(-d))
        return p1 if col == 1 else 1 - p1
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True))[:, col]


def _channel_maps(sessions):
    maps = []
    for s in sessions:
        m = {}
        for i, n in enumerate(s["channel_names"]):
            m.setdefault(features.norm_name(n), i)
        maps.append(m)
    common = [n for n in maps[0] if all(n in m for m in maps)]
    if not common:
        raise service.Invalid("the selected sessions share no channel names")
    return maps, common


def build_dataset(conn, session_ids, epoch_s=2.0, labels=None, feature_set="log_power") -> dict:
    """One row per non-overlapping epoch_s window inside each labelled event."""
    if feature_set not in features.FEATURE_SETS:
        raise service.Invalid(f"unknown feature set '{feature_set}'")
    sessions = [service.get_session(conn, sid) for sid in session_ids]
    maps, common = _channel_maps(sessions)
    X, y, groups, owner = [], [], [], []
    for sess, m in zip(sessions, maps):
        sr = sess["sample_rate"]
        L = int(epoch_s * sr)
        if L < 8:
            raise service.Invalid("epoch too short for this sample rate")
        arr = service.read_array(conn, sess["id"])[:, [m[n] for n in common]]
        wins, labs, grps = [], [], []
        for e in service.list_events(conn, sess["id"]):
            if labels and e["label"] not in labels:
                continue
            span = e["duration_samples"] or L
            for k in range(span // L):
                s0 = e["sample_index"] + k * L
                if s0 + L > arr.shape[0]:
                    break
                wins.append(arr[s0:s0 + L].T)
                labs.append(e["label"])
                grps.append(f"{sess['id']}:{e['id']}")
        if not wins:
            continue
        fm = features.feature_matrix(features.band_powers(np.stack(wins), sr), feature_set)
        ok = np.isfinite(fm).all(axis=1)
        X.append(fm[ok])
        y += [l for l, o in zip(labs, ok) if o]
        groups += [g for g, o in zip(grps, ok) if o]
        owner += [sess["id"]] * int(ok.sum())
    if not X:
        raise service.Invalid("no labelled epochs found: check that the sessions have events "
                              "(and that the chosen labels exist)")
    y = np.array(y)
    classes, counts = np.unique(y, return_counts=True)
    return {"X": np.concatenate(X), "y": y, "groups": np.array(groups), "owner": np.array(owner),
            "channels": common, "classes": [str(c) for c in classes],
            "class_counts": {str(c): int(n) for c, n in zip(classes, counts)}}


def _splitter(ds, cv_mode, folds):
    if len(ds["classes"]) < 2:
        raise service.Invalid("need at least two classes (event labels) to classify")
    if cv_mode == "sessions":
        if len(set(ds["owner"])) < 2:
            raise service.Invalid("leave-one-session-out needs at least two sessions")
        return LeaveOneGroupOut(), ds["owner"]
    per_class = min(len(set(ds["groups"][ds["y"] == c])) for c in ds["classes"])
    k = min(folds, per_class)
    if k < 2:
        raise service.Invalid("each class needs at least 2 separate events for cross-validation")
    return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0), ds["groups"]


def compare(conn, session_ids, classifiers, epoch_s=2.0, labels=None,
            feature_set="log_power", cv_mode="events", folds=5) -> dict:
    ds = build_dataset(conn, session_ids, epoch_s, labels, feature_set)
    splitter, split_groups = _splitter(ds, cv_mode, folds)
    X, y, classes = ds["X"], ds["y"], ds["classes"]
    folds_list = list(splitter.split(X, y, split_groups))
    chance = max(ds["class_counts"].values()) / len(y)

    results = []
    for key in classifiers:
        if key not in CLASSIFIERS:
            raise service.Invalid(f"unknown classifier '{key}'")
        name, make = CLASSIFIERS[key]
        preds = np.full(len(y), "", dtype=object)
        fold_acc, fit_s = [], 0.0
        try:
            for tr, te in folds_list:
                model = make()
                t0 = time.perf_counter()
                model.fit(X[tr], y[tr])
                fit_s += time.perf_counter() - t0
                preds[te] = model.predict(X[te])
                fold_acc.append(accuracy_score(y[te], preds[te]))
        except Exception as e:   # e.g. a fold whose training split has one class
            results.append({"key": key, "name": name, "error": str(e)})
            continue
        results.append({
            "key": key, "name": name,
            "accuracy": float(accuracy_score(y, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
            "f1_macro": float(f1_score(y, preds, average="macro")),
            "fold_std": float(np.std(fold_acc)), "folds": len(fold_acc),
            "fit_seconds": round(fit_s, 3),
            "confusion": confusion_matrix(y, preds, labels=classes).tolist(),
        })
    return {"classes": classes, "class_counts": ds["class_counts"], "n_epochs": int(len(y)),
            "n_features": int(X.shape[1]), "chance_level": float(chance), "cv_mode": cv_mode,
            "feature_set": feature_set, "epoch_s": epoch_s, "channels": ds["channels"],
            "results": results}


def timeline(conn, train_session_ids, target_id, classifier, positive_label,
             epoch_s=2.0, step_s=1.0, labels=None, feature_set="log_power") -> dict:
    """Train on labelled sessions, then score every window of the target session."""
    if classifier not in CLASSIFIERS:
        raise service.Invalid(f"unknown classifier '{classifier}'")
    ds = build_dataset(conn, train_session_ids, epoch_s, labels, feature_set)
    if positive_label not in ds["classes"]:
        raise service.Invalid(f"'{positive_label}' is not one of the trained classes {ds['classes']}")
    if len(ds["classes"]) < 2:
        raise service.Invalid("need at least two classes to train")
    model = CLASSIFIERS[classifier][1]()
    model.fit(ds["X"], ds["y"])

    sess = service.get_session(conn, target_id)
    idx = {}
    for i, n in enumerate(sess["channel_names"]):
        idx.setdefault(features.norm_name(n), i)
    missing = [c for c in ds["channels"] if c not in idx]
    if missing:
        raise service.Invalid(f"target session lacks channels used in training: {missing[:5]}")
    sr = sess["sample_rate"]
    arr = service.read_array(conn, target_id)[:, [idx[c] for c in ds["channels"]]]
    win, step = int(epoch_s * sr), max(1, int(max(step_s, sess["duration_s"] / 3000) * sr))
    starts, probs = [], []
    for sel, w in features.iter_window_batches(arr, win, step):
        fm = features.feature_matrix(features.band_powers(w, sr), feature_set)
        ok = np.isfinite(fm).all(axis=1)
        p = np.full(len(sel), np.nan)
        if ok.any():
            p[ok] = positive_probability(model, fm[ok], positive_label)
        starts.append(sel)
        probs.append(p)
    if not starts:
        raise service.Invalid("target session is shorter than one epoch")
    starts, probs = np.concatenate(starts), np.concatenate(probs)
    t = (starts + win / 2) / sr

    labs = np.full(len(t), "", dtype=object)
    for e in service.list_events(conn, target_id):
        if e["duration_samples"] > 0:
            lo, hi = e["sample_index"] / sr, (e["sample_index"] + e["duration_samples"]) / sr
            labs[(t >= lo) & (t < hi)] = e["label"]
    by_label = {l: {"windows": int(((labs == l) & np.isfinite(probs)).sum()),
                    "mean_score": float(100 * np.nanmean(probs[labs == l]))}
                for l in sorted(set(labs) - {""}) if np.isfinite(probs[labs == l]).any()}
    fin = np.isfinite(probs)
    return {
        "session_id": target_id, "classifier": classifier, "positive_label": positive_label,
        "classes": ds["classes"], "epoch_s": epoch_s, "feature_set": feature_set,
        "in_training": target_id in set(train_session_ids),
        "points": [{"t": round(float(t[i]), 2),
                    "score": None if not fin[i] else round(float(100 * probs[i]), 2),
                    "label": labs[i] or None} for i in range(len(t))],
        "summary": {"mean_score": float(100 * probs[fin].mean()) if fin.any() else None,
                    "high_load_fraction": float((probs[fin] > 0.7).mean()) if fin.any() else None},
        "by_label": by_label,
    }
