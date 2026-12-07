"""Score every saved classifier on the rows it was trained on (the fit split), from the stored embeddings.

Nothing is embedded or retrained: the fit split is rebuilt from the dataset exactly as the training run built it,
and each run's models/*.joblib score its embeddings/*_prompt.npy rows. Besides the 0.5-threshold metrics, each row
has the TPR and FPR on those rows at the run's low-FPR cutoffs (results/operating_points.csv, which the run set on
its calibration rows). Writes runs/analysis/train_results.csv.
A run is skipped when the dataset on disk is not the one it was trained on (its test rows or labels differ).
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(ROOT_DIR))
from pipeline_paths import DATA_DIR, DATASETS, MODES, RUNS_DIR  # noqa: E402
import train_evaluate_visualize as tev  # noqa: E402  (the training run's split and metric code)

OUT_FILE = RUNS_DIR / "analysis" / "train_results.csv"
EMBEDDINGS = ("openai", "qwen3", "minilm")
CLASSIFIERS = ("LogisticRegression", "SVM", "XGBoost", "LightGBM", "RandomForest")
METRICS = ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC")


def check_run(run: Path, y: np.ndarray, test_idx: np.ndarray, fit_idx: np.ndarray) -> str | None:
    """Why this run's fit split cannot be rebuilt from the dataset on disk, or None if it can."""
    pred = run / "results" / "predictions.npz"
    if not pred.is_file():
        return "no results/predictions.npz (not trained yet)"
    with np.load(pred) as z:
        stored_idx, stored_y = z["test_idx"].astype(np.int64), z["y_true"].astype(int)
    if not np.array_equal(np.sort(stored_idx), np.sort(test_idx)):
        return "its test rows differ from the split rebuilt from this dataset (different dataset build)"
    if not np.array_equal(y[stored_idx], stored_y):
        return "its test labels differ from this dataset's labels (different dataset build)"
    try:
        n_train = json.loads((run / "results" / "run_meta.json").read_text(encoding="utf-8"))["n_train"]
    except (OSError, ValueError, KeyError):
        n_train = None
    if n_train is not None and n_train != len(fit_idx):
        return f"the run trained on {n_train:,} rows but the rebuilt fit split has {len(fit_idx):,}"
    return None


def saved_cutoffs(run: Path) -> dict:
    """(EMB, Classifier) -> {target FPR: threshold}, the cutoffs the run set on its calibration rows."""
    try:
        ops = pd.read_csv(run / "results" / "operating_points.csv")
    except (OSError, ValueError, pd.errors.ParserError):
        return {}
    out = {}
    for r in ops.to_dict("records"):
        out[(str(r["Embeddings"]).upper(), r["Classifier"])] = {
            t: r.get(f"Threshold@{t * 100:g}%FPR") for t in tev.TARGET_FPRS}
    return out


def at_cutoffs(prob: np.ndarray, y: np.ndarray, cutoffs: dict) -> dict:
    """TPR and FPR on these rows at each saved cutoff (score >= cutoff flags, as in the training run)."""
    prob = np.asarray(prob, np.float64)   # float64, as the run compared them: XGBoost returns float32
    out = {}
    for target, t in cutoffs.items():
        name = f"{target * 100:g}%FPR"
        if t is None or pd.isna(t):
            continue
        out[f"Threshold@{name}"] = float(t)
        out[f"TPR@{name}"] = float((prob[y == 1] >= t).mean())
        out[f"FPR@{name}"] = float((prob[y == 0] >= t).mean())
    return out


def score_run(pipe: str, mode: str, run: Path, y: np.ndarray, fit_idx: np.ndarray) -> list[dict]:
    rows = []
    y_fit = y[fit_idx]
    cutoffs = saved_cutoffs(run)
    for emb in EMBEDDINGS:
        ef = run / "embeddings" / f"{emb}_prompt.npy"
        models = [(c, run / "models" / f"{emb}_{c}.joblib") for c in CLASSIFIERS]
        models = [(c, p) for c, p in models if p.is_file()]
        if not ef.is_file() or not models:
            continue
        X = np.load(ef, mmap_mode="r")
        if X.shape[0] != len(y):
            print(f"  {mode} · {emb}: {ef.name} has {X.shape[0]:,} rows, the dataset {len(y):,}; skipped")
            continue
        X_fit = np.asarray(X[fit_idx])
        for clf, path in models:
            prob = joblib.load(path).predict_proba(X_fit)[:, 1]
            m = tev.quality_metrics(y_fit, prob)
            rows.append({"Pipeline": pipe, "Mode": mode, "Embeddings": emb.upper(), "Classifier": clf,
                         "Train-Rows": len(fit_idx), "Train-Malicious": int(y_fit.sum()),
                         **{k: float(m[k]) for k in METRICS},
                         **at_cutoffs(prob, y_fit, cutoffs.get((emb.upper(), clf), {}))})
            print(f"  {mode} · {emb} · {clf}: accuracy {m['Accuracy']:.4f}, ROC-AUC {m['ROC-AUC']:.4f}")
        del X, X_fit
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pipelines", default="all", help=f"Comma-separated subset of {', '.join(DATASETS)}, or all.")
    args = ap.parse_args()
    pipes = list(DATASETS) if args.pipelines == "all" else [p.strip() for p in args.pipelines.split(",") if p.strip()]
    if unknown := [p for p in pipes if p not in DATASETS]:
        ap.error(f"unknown pipeline(s): {', '.join(unknown)}")

    rows, done, skipped = [], set(), []
    for pipe in pipes:
        data = DATA_DIR / DATASETS[pipe]
        print(f"\n=== {pipe} ===")
        if not data.is_file():
            skipped.append(f"{pipe}: dataset {data} not found")
            print(f"  skipped: {skipped[-1]}")
            continue
        df = pd.read_json(data, lines=True)
        y = df["label"].to_numpy().astype(int)
        # the same two splits train_evaluate_visualize.py makes: train/test, then fit/calibration inside train
        train_idx, test_idx = tev.split_by_doc(df, np.arange(len(y)), tev.TEST_SIZE, tev.SEED)
        fit_idx, _ = tev.split_rows(df, train_idx, tev.CAL_SIZE, tev.SEED)
        for mode in MODES:
            run = RUNS_DIR / pipe / mode
            if why := check_run(run, y, test_idx, fit_idx):
                skipped.append(f"{pipe}/{mode}: {why}")
                print(f"  {mode}: skipped, {why}")
                continue
            got = score_run(pipe, mode, run, y, fit_idx)
            if got:
                rows += got
                done.add((pipe, mode))

    if not rows:
        print("\nNothing was scored.")
        for s in skipped:
            print(f"  - {s}")
        return 1

    # keep earlier rows for runs not scored this time (e.g. another machine scored them)
    table = pd.DataFrame(rows)
    if OUT_FILE.is_file():
        try:
            old = pd.read_csv(OUT_FILE)
            keep = ~old.set_index(["Pipeline", "Mode"]).index.isin(list(done))
            table = pd.concat([old[keep], table], ignore_index=True)
        except (OSError, ValueError, KeyError, pd.errors.ParserError):
            pass
    order = {p: i for i, p in enumerate(DATASETS)}
    table = table.sort_values(["Pipeline", "Mode", "Embeddings", "Classifier"],
                              key=lambda c: c.map(order) if c.name == "Pipeline" else c).reset_index(drop=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_FILE, index=False)
    print(f"\n{len(rows)} classifiers scored on their training rows -> {OUT_FILE} ({len(table)} rows in total)")
    if skipped:
        print("Skipped:")
        for s in skipped:
            print(f"  - {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
