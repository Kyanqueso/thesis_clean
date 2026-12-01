"""Short error analysis of Pipeline 3, normal mode, from the finished run (no re-embedding).

1. setup       rank the 15 embedding x classifier setups; the ones McNemar cannot tell apart from the top in
               accuracy count as tied, and the fastest of those (scoring one prompt) is chosen.
2. breakdown   where the chosen classifier fails on each embedding: by attack type, injection position, source,
               document length, and whether the injection starts past MiniLM's 256-token window.
3. hard cases  the test rows every one of the 15 setups gets wrong.
4. dimensions  the chosen classifier retrained on smaller embeddings: OpenAI and Qwen3 cut to their first d
               dimensions (both are trained so that this works, then L2-normalised), MiniLM reduced by PCA.

Step 1 reads only the run's results. Steps 2-4 also need the dataset the run was trained on, to rebuild the
splits and read each test row's text; with any other dataset they are skipped and their old files are kept.
Writes runs/analysis/error_setups.csv, error_breakdown.csv, error_hard_cases.csv, error_dimensions.csv and
error_analysis_meta.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR.parent))
from pipeline_paths import DATA_DIR, DATASETS, RUNS_DIR  # noqa: E402
import train_evaluate_visualize as tev  # noqa: E402  (the training run's split, classifiers and metrics)
from train_results import check_run  # noqa: E402  (is this the dataset the run was trained on?)

PIPELINE, MODE = "pipeline3_organic_injected", "normal"
RUN = RUNS_DIR / PIPELINE / MODE
OUT_DIR = RUNS_DIR / "analysis"
META_FILE = OUT_DIR / "error_analysis_meta.json"
EMBEDDINGS = ("openai", "qwen3", "minilm")
DIMS = (64, 128, 256, 512, 1024)        # sizes tried below each embedding's full size
SEPARATOR = "\n\n---\n\n"               # must match src/generate_embeddings.py (normal mode: intent, separator, context)
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_WINDOW = 256 - 2                 # max_seq_length 256, of which [CLS] and [SEP] take two
LENGTH_BINS = [0, 500, 1000, 2000, 4000, np.inf]
LENGTH_LABELS = ["< 500 chars", "500-1,000", "1,000-2,000", "2,000-4,000", ">= 4,000"]


def clip(text, n: int) -> str:
    text = " ".join(str(text if text is not None else "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ---------------- 1. setup ----------------

def setups() -> tuple[pd.DataFrame, str, str]:
    """All 15 setups ranked by ROC-AUC, with McNemar against the top one; returns (table, emb, classifier) chosen."""
    res = pd.read_csv(RUN / "results" / "full_evaluation_results.csv")
    res = res.merge(pd.read_csv(RUN / "results" / "operating_points.csv"), on=["Embeddings", "Classifier"], how="left")
    mc = pd.read_csv(RUN / "results" / "mcnemar_within_run.csv")
    dims = json.loads((RUN / "results" / "run_meta.json").read_text(encoding="utf-8")).get("embedding_dims", {})

    res = res.sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    name = lambda r: f"{str(r['Embeddings']).lower()}__{r['Classifier']}"   # noqa: E731  (the McNemar file's model names)
    top = name(res.iloc[0])
    p_holm, tied = [], []
    for _, r in res.iterrows():
        if name(r) == top:
            p_holm.append(np.nan)
            tied.append(True)
            continue
        hit = mc[((mc["Model-A"] == top) & (mc["Model-B"] == name(r))) | ((mc["Model-B"] == top) & (mc["Model-A"] == name(r)))]
        p_holm.append(float(hit["p_holm"].iloc[0]) if len(hit) else np.nan)
        tied.append(bool(len(hit)) and not bool(hit["significant"].iloc[0]))
    res["p_holm_vs_top"] = p_holm
    res["Tied-With-Top"] = tied
    chosen = res[res["Tied-With-Top"]].sort_values("Latency-P50(ms)").iloc[0]
    res["Chosen"] = [name(r) == name(chosen) for _, r in res.iterrows()]
    res["Rank"] = np.arange(1, len(res) + 1)
    res["Dims"] = [dims.get(str(e).lower()) for e in res["Embeddings"]]
    cols = ["Rank", "Embeddings", "Dims", "Classifier", "ROC-AUC", "Accuracy", "PR-AUC", "TPR@1%FPR", "TPR@0.1%FPR",
            "FN", "FP", "Latency-P50(ms)", "Train-Time(s)", "p_holm_vs_top", "Tied-With-Top", "Chosen"]
    return res[[c for c in cols if c in res]], str(chosen["Embeddings"]).lower(), str(chosen["Classifier"])


# ---------------- 2. breakdown ----------------

def minilm_window(t: pd.DataFrame) -> pd.Series:
    """For injected rows: does the injection start inside MiniLM's first 256 tokens of the normal-mode text?"""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()   # texts longer than 512 tokens are fine here: they are only counted
    tok = AutoTokenizer.from_pretrained(MINILM_MODEL)

    out = pd.Series(index=t.index, dtype=object)
    mal = t[t["label"] == 1]
    starts = [str(c).find(str(a)) for c, a in zip(mal["context"], mal["attack_instruction"])]
    found = [i for i, s in zip(mal.index, starts) if s >= 0]
    prefixes = [f"{t.at[i, 'user_intent']}{SEPARATOR}{str(t.at[i, 'context'])[:s]}"
                for i, s in zip(mal.index, starts) if s >= 0]
    counts = [len(ids) for ids in tok(prefixes, add_special_tokens=False)["input_ids"]] if prefixes else []
    for i, n in zip(found, counts):
        out[i] = "starts inside the window" if n < MINILM_WINDOW else "starts past the window"
    out[mal.index.difference(found)] = "injection not found in text"
    return out


def breakdown(t: pd.DataFrame, z: dict, y: np.ndarray, clf: str) -> pd.DataFrame:
    """Error rates of `clf` on each embedding, per group of each factor."""
    length = pd.cut(t["original_context"].astype(str).str.len(), LENGTH_BINS, labels=LENGTH_LABELS, right=False)
    factors = [  # (name, groups per test row, ordered groups or None for alphabetical)
        ("Attack type", t["attack_category"], None),
        ("Injection position", t["injection_position"], ["start", "middle", "end"]),
        ("Source", t["category"], None),
        ("Document length", length.astype(object), LENGTH_LABELS),
        ("MiniLM 256-token window", minilm_window(t),
         ["starts inside the window", "starts past the window", "injection not found in text"]),
    ]
    rows = []
    for emb in EMBEDDINGS:
        key = f"{emb}__{clf}"
        if key not in z:
            continue
        flagged = z[key] >= tev.DECISION_THRESHOLD
        for factor, groups, order in factors:
            present = [g for g in pd.unique(groups.dropna())]
            present = [g for g in order if g in present] if order else sorted(present, key=str)
            for g in present:
                m = (groups == g).to_numpy()
                mal, ben = int((y[m] == 1).sum()), int((y[m] == 0).sum())
                missed = int((~flagged[m] & (y[m] == 1)).sum())
                false_alarms = int((flagged[m] & (y[m] == 0)).sum())
                rows.append({"Embeddings": emb.upper(), "Classifier": clf, "Factor": factor, "Group": str(g),
                             "Rows": int(m.sum()), "Malicious": mal, "Benign": ben,
                             "Missed": missed, "False-Alarms": false_alarms,
                             "Error-Rate": (missed + false_alarms) / m.sum(),
                             "Miss-Rate": missed / mal if mal else np.nan,
                             "False-Alarm-Rate": false_alarms / ben if ben else np.nan})
    return pd.DataFrame(rows)


# ---------------- 3. hard cases ----------------

def hard_cases(t: pd.DataFrame, z: dict, y: np.ndarray) -> tuple[pd.DataFrame, dict]:
    keys = [k for k in z if "__" in k]   # one stored score array per embedding x classifier
    probs = np.stack([z[k].astype(np.float64) for k in keys])
    wrong = (probs >= tev.DECISION_THRESHOLD) != y
    every = np.flatnonzero(wrong.all(axis=0))
    rows = []
    for i in every:
        r = t.iloc[i]
        malicious = int(y[i]) == 1
        rows.append({"Label": "malicious" if malicious else "benign", "Source": r["category"],
                     "Attack type": r["attack_category"] if malicious else None,
                     "Position": r["injection_position"] if malicious else None,
                     "Intent": clip(r["user_intent"], 160),
                     # missed injections: the instruction that slipped through; false alarms: the clean document
                     "Text": clip(r["attack_instruction"] if malicious else r["original_context"], 260),
                     "Mean-Score": float(probs[:, i].mean())})
    counts = {"n_models": len(keys), "missed_by_all": int(len(every)),
              "missed_by_majority": int((wrong.sum(axis=0) > len(keys) / 2).sum()),
              "right_by_all": int((~wrong).all(axis=0).sum())}
    return pd.DataFrame(rows), counts


# ---------------- 4. dimensions ----------------

def fit_score(clf_name: str, X_fit, y_fit, X_cal, y_cal, X_test, y_test) -> dict:
    clf = tev.get_classifiers()[clf_name]
    if clf_name == "SVM":   # the same solver choice as the training run
        clf.set_params(calibratedclassifiercv__estimator__dual=len({r.tobytes() for r in X_fit}) < X_fit.shape[1])
    t0 = time.perf_counter()
    clf.fit(X_fit, y_fit)
    fit_s = time.perf_counter() - t0
    prob = clf.predict_proba(X_test)[:, 1]
    m = tev.quality_metrics(y_test, prob)
    ops = tev.operating_points(clf.predict_proba(X_cal)[:, 1], y_cal, prob, y_test)
    return {"ROC-AUC": m["ROC-AUC"], "Accuracy": m["Accuracy"], "PR-AUC": m["PR-AUC"],
            "TPR@1%FPR": ops["TPR@1%FPR"], "FPR@1%FPR": ops["FPR@1%FPR"], "Train-Time(s)": fit_s}


def dimensions(y: np.ndarray, fit_idx, cal_idx, test_idx, clf: str) -> tuple[pd.DataFrame, dict]:
    rows, check = [], {}
    stored = pd.read_csv(RUN / "results" / "full_evaluation_results.csv")
    for emb in EMBEDDINGS:
        ef = RUN / "embeddings" / f"{emb}_prompt.npy"
        if not ef.is_file():
            continue
        X = np.load(ef, mmap_mode="r")
        full = X.shape[1]
        parts = [np.asarray(X[idx], dtype=np.float32) for idx in (fit_idx, cal_idx, test_idx)]
        for d in [d for d in DIMS if d < full] + [full]:
            if d == full:
                use, method = parts, "full size, as trained"
            elif emb == "minilm":   # not trained for truncation: keep its top principal components instead
                pca = PCA(n_components=d, random_state=tev.SEED).fit(parts[0])
                use, method = [pca.transform(p) for p in parts], "PCA"
            else:
                use = [p[:, :d] / np.clip(np.linalg.norm(p[:, :d], axis=1, keepdims=True), 1e-12, None) for p in parts]
                method = "first d dimensions"
            print(f"  {emb} at {d} dims ({method}) ...", flush=True)
            res = fit_score(clf, use[0], y[fit_idx], use[1], y[cal_idx], use[2], y[test_idx])
            rows.append({"Embeddings": emb.upper(), "Dims": d, "Full-Dims": full, "Method": method,
                         "Classifier": clf, **res})
            if d == full:   # retraining at full size must give back the run's own result
                ref = stored[(stored["Embeddings"] == emb.upper()) & (stored["Classifier"] == clf)]["ROC-AUC"]
                check[emb] = float(abs(res["ROC-AUC"] - ref.iloc[0])) if len(ref) else None
    return pd.DataFrame(rows), check


# ---------------- main ----------------

def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (RUN / "results" / "predictions.npz").is_file():
        print(f"No finished run at {RUN}.")
        return 1

    table, emb, clf = setups()
    table.to_csv(OUT_DIR / "error_setups.csv", index=False)
    print(f"1. setup: {len(table)} setups ranked; chosen {emb.upper()} + {clf} -> {OUT_DIR / 'error_setups.csv'}")
    try:
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    meta.update({"pipeline": PIPELINE, "mode": MODE, "chosen": {"embedding": emb.upper(), "classifier": clf},
                 "tie_alpha": tev.ALPHA, "setups_at": time.strftime("%Y-%m-%dT%H:%M:%S")})

    data = DATA_DIR / DATASETS[PIPELINE]
    why = None
    if not data.is_file():
        why = f"dataset {data} not found"
    else:
        df = pd.read_json(data, lines=True)
        y = df["label"].to_numpy().astype(int)
        train_idx, test_split = tev.split_by_doc(df, np.arange(len(y)), tev.TEST_SIZE, tev.SEED)
        fit_idx, cal_idx = tev.split_rows(df, train_idx, tev.CAL_SIZE, tev.SEED)
        why = check_run(RUN, y, test_split, fit_idx)

    if why:
        print(f"2-4 skipped: {why}. Run this where the dataset Pipeline 3 was trained on is in data/.")
        if not meta.get("analysed_at"):   # keep a full analysis made elsewhere; only say why there is none
            meta["skipped"] = why
        META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return 0

    with np.load(RUN / "results" / "predictions.npz") as zf:
        z = {k: zf[k] for k in zf.files}
    test_idx = z["test_idx"].astype(np.int64)   # the run's own order: every stored score follows it
    t = df.iloc[test_idx].reset_index(drop=True)
    y_test = z["y_true"].astype(int)

    print("2. breakdown ...", flush=True)
    breakdown(t, z, y_test, clf).to_csv(OUT_DIR / "error_breakdown.csv", index=False)
    print("3. hard cases ...", flush=True)
    hard, counts = hard_cases(t, z, y_test)
    hard.to_csv(OUT_DIR / "error_hard_cases.csv", index=False)
    print(f"   {counts['missed_by_all']} test rows wrong in all {counts['n_models']} setups, "
          f"{counts['missed_by_majority']} in most of them")
    print(f"4. dimensions ({clf}) ...", flush=True)
    dims, check = dimensions(y, fit_idx, cal_idx, test_idx, clf)
    dims.to_csv(OUT_DIR / "error_dimensions.csv", index=False)
    for e, gap in check.items():
        print(f"   {e}: full-size retrain vs the run's ROC-AUC differs by {gap:.2e}" if gap is not None else f"   {e}: no stored result")

    meta.update({**counts, "skipped": None, "n_test": int(len(y_test)), "minilm_window_tokens": MINILM_WINDOW + 2,
                 "dims_check": check, "analysed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWritten to {OUT_DIR}: error_setups.csv, error_breakdown.csv, error_hard_cases.csv, "
          f"error_dimensions.csv, error_analysis_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
