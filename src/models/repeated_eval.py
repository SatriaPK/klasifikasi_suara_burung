"""Evaluasi berulang (repeated hold-out) dengan protokol gabungan dua jurnal rujukan.

- Xie dkk. (2019): data dibagi 85% / 15% (uji), diulang 5 kali, hasil dirata-rata; balanced accuracy dan
  metrik weighted; class-based late fusion.
- Suwita dkk. (2026): accuracy, precision, recall, F1, confusion matrix, ROC-AUC.

Perbedaan yang disengaja: split dikelompokkan per rekaman (group) agar segmen/augmentasi dari rekaman yang
sama tidak muncul di train dan test sekaligus, dan tuning hyperparameter memakai CV 5-fold hanya di bagian 85%.

Fitur diekstrak sekali untuk semua rekaman (stage `extract`); augmentasi dibuat untuk semua segmen, tetapi
salinan augmentasi hanya dipakai bila rekaman induknya berada di bagian train pada pengulangan tersebut.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from ..utils.config import apply_overrides, path_from
from ..utils.logging import get_logger
from .cv import run_cv
from .dataset import Dataset, load_dataset
from .factory import build_model
from .fusion import class_based_late_fusion
from .metrics import aggregate_by_recording, compute_metrics

log = get_logger("repeated_eval")

REPORT_METRICS = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                  "weighted_precision", "weighted_recall", "weighted_f1", "roc_auc_macro", "roc_auc_micro", "log_loss"]


def _grid(spec: dict | None) -> list[dict]:
    """{'model.knn.k': [3, 5], 'model.knn.metric': ['euclidean']} -> daftar kombinasi override."""
    if not spec:
        return [{}]
    keys = list(spec)
    vals = [v if isinstance(v, list) else [v] for v in spec.values()]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def make_split(ds: Dataset, test_size: float, n_folds: int, seed: int,
               group_table: pd.DataFrame | None = None) -> tuple[Dataset, list[str]]:
    """Split train/test di level group (stratified per spesies) + fold CV di dalam train.

    `group_table` (kolom group, species) = SEMUA rekaman dari split.csv/manifest, sehingga skenario dengan
    preprocessing berbeda (A vs B) mendapat rekaman uji yang identik untuk seed yang sama, walaupun ada
    rekaman yang tidak menghasilkan sampel di salah satu skenario. Mengembalikan juga daftar group uji.
    """
    df = ds.df
    orig = ~ds.is_aug
    if group_table is None:
        group_table = df.loc[orig, ["group", "species"]]
    g_species = group_table.astype(str).groupby("group")["species"].agg(lambda s: s.value_counts().index[0]).sort_index()
    groups = g_species.index.to_numpy()
    tr_g, te_g = train_test_split(groups, test_size=test_size, stratify=g_species.to_numpy(), random_state=seed)
    te_set = set(te_g)
    grp = df["group"].astype(str).to_numpy()
    is_test = np.isin(grp, list(te_set))
    subset = np.where(is_test, "test", "train")

    fold = np.full(len(df), -1, dtype=np.int64)
    tr_rows = np.where(orig & ~is_test)[0]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    g2f = {}
    for f, (_, vi) in enumerate(sgkf.split(tr_rows, ds.y[tr_rows], grp[tr_rows])):
        for g in np.unique(grp[tr_rows[vi]]):
            g2f[g] = f
    tr_all = ~is_test
    fold[tr_all] = [g2f[g] for g in grp[tr_all]]

    overlap = set(grp[subset == "train"]) & set(grp[subset == "test"])
    if overlap:
        raise RuntimeError(f"Kebocoran group antara train dan test: {sorted(overlap)[:5]}")
    return dataclasses.replace(ds, subset=subset, fold=fold), sorted(te_set)


def _tune_and_fit(cfg: dict, ds: Dataset, name: str, grid: list[dict], metric: str, level: str):
    best = None
    for ov in grid:
        c = apply_overrides(cfg, ov)
        c["model"]["mode"] = name
        t0 = time.time()
        res = run_cv(c, ds, metric, level, verbose=False)
        log.info("    %-8s %s -> CV %s=%.4f ± %.4f (%.0f s)", name, ov or "{default}", metric, res["mean"], res["std"],
                 time.time() - t0)
        if best is None or res["mean"] > best[1]["mean"]:
            best = (ov, res, c)
    ov, res, c = best
    t0 = time.time()
    model = build_model(c, ds.n_classes, final_n_estimators=res["n_estimators_final"] if name == "xgboost" else None)
    model.fit(ds.X[ds.train_mask], ds.y[ds.train_mask], folds=ds.fold[ds.train_mask])
    info = {"params": ov, "cv_mean": res["mean"], "cv_std": res["std"], "n_estimators_final": res["n_estimators_final"],
            "fit_seconds": round(time.time() - t0, 1)}
    return model, info


def _plot_cm(cm: np.ndarray, labels: list[str], title: str, path) -> None:
    n = len(labels)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * n + 3), max(5.0, 0.6 * n + 3)))
    im = ax.imshow(norm * 100, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(title, fontsize=10)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04, label="% per kelas sebenarnya")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_roc(y: np.ndarray, P: np.ndarray, labels: list[str], title: str, path) -> None:
    C = len(labels)
    Y = np.eye(C)[y]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    fpr, tpr, _ = roc_curve(Y.ravel(), P.ravel())
    from sklearn.metrics import auc
    ax.plot(fpr, tpr, ":", color="black", lw=2, label=f"micro-average (AUC={auc(fpr, tpr):.3f})")
    cmap = plt.get_cmap("tab10")
    for k in range(C):
        if Y[:, k].sum() == 0:
            continue
        f, t, _ = roc_curve(Y[:, k], P[:, k])
        ax.plot(f, t, lw=1, color=cmap(k % 10), label=f"{labels[k]} (AUC={auc(f, t):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run(cfg: dict, force: bool = False) -> None:
    from ..utils.device import setup_device
    setup_device(cfg)

    rcfg = cfg["repeated_eval"]
    n_reps, test_size = int(rcfg.get("n_repeats", 5)), float(rcfg.get("test_size", 0.15))
    n_folds, base_seed = int(rcfg.get("n_folds", 5)), int(cfg["seed"])
    metric, level = rcfg.get("tune_metric", "macro_f1"), rcfg.get("tune_level", "segment")
    agg = cfg.get("evaluation", {}).get("recording_aggregation", "mean_proba")
    members = list(rcfg.get("models", ["knn", "xgboost", "svm"]))
    grids = rcfg.get("grids", {})

    out = path_from(cfg, "experiments_dir") / rcfg.get("name", "repeated_eval")
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(cfg)
    split_csv = path_from(cfg, "split")
    group_table = pd.read_csv(split_csv)[["group", "species"]] if split_csv.exists() else None
    log.info("Repeated eval: %d pengulangan | uji %.0f%% | %d fold CV | %d kelas | %d baris (%d augmentasi) | %d fitur",
             n_reps, test_size * 100, n_folds, ds.n_classes, len(ds.y), int(ds.is_aug.sum()), ds.X.shape[1])

    rows, preds = [], []
    for r in range(n_reps):
        rep_file = out / f"rep{r}.json"
        pred_file = out / f"rep{r}_pred.parquet"
        if rep_file.exists() and pred_file.exists() and not force:
            log.info("Pengulangan %d sudah ada -> dimuat (pakai --force untuk mengulang)", r)
            rows += json.loads(rep_file.read_text(encoding="utf-8"))["rows"]
            preds.append(pd.read_parquet(pred_file))
            continue
        seed = base_seed + r
        t_rep = time.time()
        dsr, test_groups = make_split(ds, test_size, n_folds, seed, group_table)
        te = dsr.test_mask
        no_sample = sorted(set(test_groups) - set(dsr.df.loc[te, "group"].astype(str)))
        if no_sample:
            log.warning("  %d rekaman uji tidak menghasilkan sampel setelah preprocessing (tidak ikut dievaluasi): %s",
                        len(no_sample), ", ".join(no_sample))
        log.info("== Pengulangan %d (seed %d): train %d rekaman (%d baris) | test %d rekaman", r, seed,
                 len(np.unique(dsr.rec[dsr.train_mask])), int(dsr.train_mask.sum()), len(np.unique(dsr.rec[te])))

        probas, infos = {}, {}
        for name in members:
            model, info = _tune_and_fit(cfg, dsr, name, _grid(grids.get(name)), metric, level)
            probas[name] = model.predict_proba(dsr.X[te])
            infos[name] = info
            log.info("  %s terpilih: %s (CV %.4f)", name, info["params"] or "{default}", info["cv_mean"])
        probas["fusion"] = class_based_late_fusion([probas[n] for n in members],
                                                   float(cfg["model"].get("fusion", {}).get("tie_eps", 1e-3)))

        y_s, rec = dsr.y[te], dsr.rec[te]
        rep_rows, rep_pred = [], []
        for name, P in probas.items():
            for lvl in ("segment", "recording"):
                if lvl == "segment":
                    yy, PP, ids = y_s, P, rec
                else:
                    ids, yy, PP = aggregate_by_recording(P, rec, y_s, agg)
                m = compute_metrics(yy, PP)
                rep_rows.append({"rep": r, "seed": seed, "model": name, "level": lvl, **m})
                if lvl == "recording":
                    d = pd.DataFrame(PP, columns=[f"p_{c}" for c in ds.classes])
                    d.insert(0, "y_true", yy); d.insert(0, "recording_id", ids)
                    d.insert(0, "model", name); d.insert(0, "rep", r)
                    rep_pred.append(d)
            mrec = rep_rows[-1]
            log.info("  [%s] rekaman: acc=%.4f bal_acc=%.4f macroF1=%.4f AUC=%.4f", name, mrec["accuracy"],
                     mrec["balanced_accuracy"], mrec["macro_f1"], mrec.get("roc_auc_macro", float("nan")))
        rp = pd.concat(rep_pred, ignore_index=True)
        rp.to_parquet(pred_file, index=False)
        rep_file.write_text(json.dumps({"rows": rep_rows, "models": infos, "test_groups": test_groups,
                                        "test_groups_without_samples": no_sample,
                                        "seconds": round(time.time() - t_rep, 1)}, indent=2, default=str),
                            encoding="utf-8")
        rows += rep_rows
        preds.append(rp)

    res = pd.DataFrame(rows)
    res.to_csv(out / "all_reps.csv", index=False)
    order = members + ["fusion"]
    cols = [c for c in REPORT_METRICS if c in res.columns]
    summ = res.groupby(["level", "model"])[cols].agg(["mean", "std"])
    summ.to_csv(out / "summary.csv")

    lines = [f"# Ringkasan repeated hold-out ({n_reps}x, uji {test_size:.0%}, dikelompokkan per rekaman)\n",
             f"Config: `{cfg['_config_path']}`\n"]
    show = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_macro"]
    for lvl in ("recording", "segment"):
        lines.append(f"\n## Level {lvl} (mean ± std)\n")
        lines.append("| Model | " + " | ".join(show) + " |")
        lines.append("|---|" + "---|" * len(show))
        for mname in order:
            if (lvl, mname) not in summ.index:
                continue
            s = summ.loc[(lvl, mname)]
            lines.append(f"| {mname} | " + " | ".join(
                f"{s[(c, 'mean')]:.4f} ± {s[(c, 'std')]:.4f}" if (c, "mean") in s.index else "-" for c in show) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n%s", "\n".join(lines))

    # confusion matrix & ROC gabungan semua pengulangan (level rekaman), plus laporan per kelas
    allp = pd.concat(preds, ignore_index=True)
    pcols = [f"p_{c}" for c in ds.classes]
    per_class = []
    for mname in order:
        d = allp[allp.model == mname]
        if d.empty:
            continue
        y, P = d["y_true"].to_numpy(), d[pcols].to_numpy()
        cm = confusion_matrix(y, P.argmax(axis=1), labels=range(ds.n_classes))
        pd.DataFrame(cm, index=ds.classes, columns=ds.classes).to_csv(out / f"confusion_recording_{mname}.csv")
        _plot_cm(cm, ds.classes, f"Confusion matrix {mname} (rekaman, gabungan {n_reps} pengulangan)",
                 out / f"confusion_recording_{mname}.png")
        _plot_roc(y, P, ds.classes, f"ROC one-vs-rest {mname} (rekaman, gabungan {n_reps} pengulangan)",
                  out / f"roc_recording_{mname}.png")
        for r, dr in d.groupby("rep"):
            rep = classification_report(dr["y_true"], dr[pcols].to_numpy().argmax(axis=1), labels=range(ds.n_classes),
                                        target_names=ds.classes, output_dict=True, zero_division=0)
            for c in ds.classes:
                per_class.append({"model": mname, "rep": r, "species": c, **{k: rep[c][k] for k in ("precision", "recall", "f1-score")}})
    pc = pd.DataFrame(per_class).groupby(["model", "species"])[["precision", "recall", "f1-score"]].agg(["mean", "std"])
    pc.to_csv(out / "per_class_recording.csv")
    log.info("Hasil tersimpan di %s", out)
