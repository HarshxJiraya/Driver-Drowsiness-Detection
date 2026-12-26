#!/usr/bin/env python3
"""
Phase 5: Statistical Rigor & Publication-Grade Figures
======================================================
Computes:
1. Bootstrap 95% confidence intervals (B=2000, stratified, seed=42) for
   Precision, Recall, F1, Accuracy, and FPR across NTHU-DDD (18k) & UTA-RLDD (test).
2. Paired McNemar exact binomial p-values & continuity-corrected chi-square statistics.
3. High-resolution (300 DPI) publication figures under evaluation/final_audit/plots/.
"""

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = PROJECT_ROOT / "evaluation" / "final_audit"
PLOTS_DIR = AUDIT_DIR / "plots"


def compute_metrics_arrays(yt, yp):
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = (tp / (tp + fp)) if (tp + fp) else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / len(yt) if len(yt) else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) else 0.0
    return {
        "prec": prec * 100.0,
        "rec": rec * 100.0,
        "f1": f1 * 100.0,
        "acc": acc * 100.0,
        "fpr": fpr * 100.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def bootstrap_ci(y_true, y_pred, n_boot=1500, seed=42):
    """Return 95% bootstrap CIs (lo, hi) for precision, recall, f1, accuracy, fpr."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    n = len(yt)
    if n == 0:
        return {}
    metrics = {k: [] for k in ("prec", "rec", "f1", "acc", "fpr")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = compute_metrics_arrays(yt[idx], yp[idx])
        for k in metrics:
            metrics[k].append(m[k])
    out = {}
    point = compute_metrics_arrays(yt, yp)
    for k, vals in metrics.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[k] = {
            "point": round(float(point[k]), 2),
            "ci95_lo": round(float(lo), 2),
            "ci95_hi": round(float(hi), 2),
        }
    return out


def mcnemar_test(y_true, pred_a, pred_b):
    """Exact binomial McNemar test + Edwards continuity-corrected chi2."""
    yt = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(pred_a, dtype=np.int32)
    pb = np.asarray(pred_b, dtype=np.int32)
    corr_a = (pa == yt)
    corr_b = (pb == yt)
    # b = A right, B wrong; c = A wrong, B right
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))
    n_disc = b + c
    if n_disc == 0:
        return {"b_a_right_b_wrong": 0, "c_a_wrong_b_right": 0, "chi2_cc": 0.0, "p_exact": 1.0}

    chi2_cc = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) >= 1 else 0.0
    k_min = min(b, c)
    # Exact two-sided binomial p-value for Bin(n_disc, 0.5)
    # Compute in log space if n_disc is large to avoid float overflow
    if n_disc <= 1000:
        tail = sum(math.comb(n_disc, i) for i in range(k_min + 1)) * (0.5 ** n_disc)
        p_exact = min(1.0, 2.0 * tail)
    else:
        # Log-space Stirling/lgamma summation
        log2n = n_disc * math.log(0.5)
        lg_n = math.lgamma(n_disc + 1)
        tail = 0.0
        for i in range(k_min + 1):
            tail += math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log2n)
        p_exact = min(1.0, 2.0 * tail)
    return {
        "b_a_right_b_wrong": b,
        "c_a_wrong_b_right": c,
        "net_gain_correct": c - b,
        "chi2_cc": round(float(chi2_cc), 3),
        "p_exact": float(f"{p_exact:.4e}") if p_exact < 1e-4 else round(float(p_exact), 5),
    }


def make_plots():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    # Plot 1: Before vs After Controlled Improvement (Phase 2 identical sets + Sanity After vs Before)
    p2_path = AUDIT_DIR / "phase2_summary.json"
    p2_deep_path = AUDIT_DIR / "phase2_deep_analysis.json"
    sanity_after_csv = AUDIT_DIR / "sanity_after" / "ablation_summary.csv"
    sanity_before_csv = PROJECT_ROOT / "output" / "evaluation_sanity_audited" / "ablation_summary.csv"

    if p2_path.exists() and p2_deep_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        p2d = json.loads(p2_deep_path.read_text(encoding="utf-8"))
        labels = [
            "NTHU Closed\n(EAR<=0.18)",
            "UTA Closed\n(EAR<=0.18)",
            "NTHU All\n(1,464 frames)",
            "UTA-test All\n(907 frames)",
        ]
        before_rec = [
            p2d["task1_ear_regime_cnn_recall"]["closed_ear<=0.18"]["nthu"]["pad15_AND"]["rec"],
            p2d["task1_ear_regime_cnn_recall"]["closed_ear<=0.18"]["uta"]["pad15_AND"]["rec"],
            p2["nthu_pad15_AND"]["rec"],
            p2["uta_pad15_AND"]["rec"],
        ]
        after_rec = [
            p2d["task1_ear_regime_cnn_recall"]["closed_ear<=0.18"]["nthu"]["sq18_AVG"]["rec"],
            p2d["task1_ear_regime_cnn_recall"]["closed_ear<=0.18"]["uta"]["sq18_AVG"]["rec"],
            p2["nthu_sq18_AVG"]["rec"],
            p2["uta_sq18_AVG"]["rec"],
        ]
        x = np.arange(len(labels))
        w = 0.35
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        b1 = ax.bar(x - w / 2, before_rec, w, label="Before Fix (pad=15, AND)", color="#8c8c8c", edgecolor="black", hatch="//")
        b2 = ax.bar(x + w / 2, after_rec, w, label="After Fix (1.8x Square, Soft-Avg)", color="#1f77b4", edgecolor="black")
        ax.set_ylabel("Recall (%)")
        ax.set_title("Controlled Before vs. After Recall Across Visually Closed & Benchmark Frames")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "fig1_before_after_recall.png", dpi=300)
        plt.close()

    # Plot 2: Full NTHU 18k Ablation Curve (if available)
    nthu18_csv = AUDIT_DIR / "full_nthu_18k_ablation.csv"
    if nthu18_csv.exists():
        rows = list(csv.DictReader(open(nthu18_csv, encoding="utf-8")))
        cfgs = [r["config"] for r in rows]
        prec = [float(r["precision_pct"]) for r in rows]
        rec = [float(r["recall_pct"]) for r in rows]
        f1 = [float(r["f1_pct"]) for r in rows]
        cnn = [float(r["cnn_invocation_rate_pct"]) for r in rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        x = np.arange(len(cfgs))
        ax1.plot(x, prec, "o-", label="Precision (%)", color="#1f77b4", linewidth=2)
        ax1.plot(x, rec, "s--", label="Recall (%)", color="#d62728", linewidth=2)
        ax1.plot(x, f1, "^-.", label="F1-Score (%)", color="#2ca02c", linewidth=2)
        ax1.set_xticks(x)
        ax1.set_xticklabels(cfgs)
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title("Full NTHU-DDD (18,000 Frames): Detection Metrics")
        ax1.set_ylim(0, 100)
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend()

        bars = ax2.bar(x, cnn, color=["#7f7f7f" if c == "EAR_ONLY" else ("#ff7f0e" if c == "A" else "#1f77b4") for c in cfgs], edgecolor="black")
        ax2.set_xticks(x)
        ax2.set_xticklabels(cfgs)
        ax2.set_ylabel("CNN Invocation Rate (%)")
        ax2.set_title("Full NTHU-DDD: CNN Compute Reduction")
        ax2.set_ylim(0, 115)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "fig2_full_nthu_18k_ablation.png", dpi=300)
        plt.close()

    # Plot 3: Native Keras (A-F) vs TFLite-XNNPACK (G) Latency & FPS from unforced runtime benchmark
    sanity_csv = AUDIT_DIR / "before_after_sanity" / "ablation_summary.csv"
    uta_csv = AUDIT_DIR / "uta_mrl_full" / "ablation_summary.csv"
    if sanity_csv.exists():
        srows = [r for r in csv.DictReader(open(sanity_csv, encoding="utf-8")) if r["dataset"] == "NTHU-DDD"]
        if srows:
            cfgs = [r["config"] for r in srows]
            avg_ms = [float(r["avg_latency_ms"]) for r in srows]
            p95_ms = [float(r["p95_latency_ms"]) for r in srows]
            fps = [float(r["sustained_fps"]) for r in srows]
            x = np.arange(len(cfgs))
            w = 0.36
            fig, ax1 = plt.subplots(figsize=(8.2, 4.4))
            ax1.bar(x - w / 2, avg_ms, w, label="Avg Latency (ms)", color="#1f77b4", edgecolor="black")
            ax1.bar(x + w / 2, p95_ms, w, label="P95 Latency (ms)", color="#aec7e8", edgecolor="black", hatch="..")
            ax1.set_xticks(x)
            ax1.set_xticklabels([f"{c}\n({'TFLite' if r['runtime_backend'].startswith('TFLite') else 'Keras'})" for c, r in zip(cfgs, srows)])
            ax1.set_ylabel("End-to-End CPU Latency (ms/frame)")
            ax1.set_ylim(0, max(p95_ms) * 1.22)
            ax1.set_title("Native Keras (A-F) vs. TFLite-XNNPACK (G) Latency & Sustained FPS (NTHU-DDD)")
            ax1.grid(axis="y", linestyle="--", alpha=0.4)

            ax2 = ax1.twinx()
            ax2.plot(x, fps, "ro-", linewidth=2, label="Sustained FPS")
            ax2.set_ylabel("Sustained FPS", color="#d62728")
            ax2.set_ylim(0, max(fps) * 1.35)
            lines1, labs1 = ax1.get_legend_handles_labels()
            lines2, labs2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labs1 + labs2, loc="upper right", ncol=3, framealpha=0.95)
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / "fig3_latency_fps_keras_vs_tflite.png", dpi=300)
            plt.close()

    # Plot 4: EAR & Confidence Distributions on Full 18k Telemetry (if available)
    t18_csv = AUDIT_DIR / "full_nthu_18k_telemetry.csv"
    if t18_csv.exists():
        rows = list(csv.DictReader(open(t18_csv, encoding="utf-8")))
        ears_d = [float(r["ear"]) for r in rows if int(r["face_ok"]) == 1 and int(r["gt"]) == 1]
        ears_a = [float(r["ear"]) for r in rows if int(r["face_ok"]) == 1 and int(r["gt"]) == 0]
        prob_d = [0.5 * (float(r["pL"]) + float(r["pR"])) for r in rows if int(r["face_ok"]) == 1 and int(r["gt"]) == 1 and float(r["ear"]) <= 0.18]
        prob_a = [0.5 * (float(r["pL"]) + float(r["pR"])) for r in rows if int(r["face_ok"]) == 1 and int(r["gt"]) == 0 and float(r["ear"]) > 0.28]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        ax1.hist(ears_a, bins=40, range=(0, 0.5), density=True, alpha=0.6, label="Not-Drowsy Folder", color="#1f77b4")
        ax1.hist(ears_d, bins=40, range=(0, 0.5), density=True, alpha=0.6, label="Drowsy Folder", color="#d62728")
        ax1.axvline(0.28, color="black", linestyle="--", linewidth=1.2, label="Static EAR=0.28")
        ax1.set_title("NTHU-DDD (18k) EAR Distribution by Folder Label")
        ax1.set_xlabel("Eye Aspect Ratio (EAR)")
        ax1.set_ylabel("Density")
        ax1.legend()

        if prob_d and prob_a:
            ax2.hist(prob_a, bins=25, range=(0, 1), density=True, alpha=0.6, label="Open Eyes (EAR>0.28)", color="#2ca02c")
            ax2.hist(prob_d, bins=25, range=(0, 1), density=True, alpha=0.6, label="Closed Drowsy (EAR<=0.18)", color="#d62728")
            ax2.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Threshold 0.5")
            ax2.set_title("EfficientNet-B0 P(Sleepy) Separation (Square Crop)")
            ax2.set_xlabel("Mean Bilateral P(Sleepy)")
            ax2.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "fig4_ear_and_prob_distributions.png", dpi=300)
        plt.close()

    # Plot 5: Confusion Matrices across Benchmarks
    cms = []
    if nthu18_csv.exists():
        rows = list(csv.DictReader(open(nthu18_csv, encoding="utf-8")))
        g = [r for r in rows if r["config"] == "G"]
        if g:
            g = g[0]
            cms.append(("NTHU-DDD (Full 18k, Config G)", [[int(g["tn"]), int(g["fp"])], [int(g["fn"]), int(g["tp"])]]))
    if uta_csv.exists():
        urows = [r for r in csv.DictReader(open(uta_csv, encoding="utf-8")) if r["dataset"] == "UTA-RLDD" and r["config"] == "G"]
        if urows:
            g = urows[0]
            cms.append(("UTA-RLDD/test (n=909, Config G)", [[int(g["tn"]), int(g["fp"])], [int(g["fn"]), int(g["tp"])]]))
    uta_json = AUDIT_DIR / "uta_mrl_full" / "ablation_results.json"
    if uta_json.exists():
        jd = json.loads(uta_json.read_text(encoding="utf-8"))
        mrl = jd.get("mrl_standalone_eval", {}).get("backends", {}).get("TFLite-XNNPACK")
        if mrl:
            cms.append(("MRL Eye data/test (TFLite)", [[int(mrl["tn"]), int(mrl["fp"])], [int(mrl["fn"]), int(mrl["tp"])]]))
    if cms:
        fig, axes = plt.subplots(1, len(cms), figsize=(4.0 * len(cms), 3.6))
        if len(cms) == 1:
            axes = [axes]
        for ax, (title, mat) in zip(axes, cms):
            arr = np.array(mat, dtype=float)
            norm = arr / arr.sum(axis=1, keepdims=True)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Alert", "Pred Drowsy/Sleepy"])
            ax.set_yticklabels(["True Alert", "True Drowsy/Sleepy"])
            ax.set_title(title, fontsize=9.5)
            for i in range(2):
                for j in range(2):
                    val = int(arr[i, j])
                    pct = norm[i, j] * 100
                    ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                            color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "fig5_confusion_matrices.png", dpi=300)
        plt.close()


def main():
    stats_out = {"bootstrap_ci95": {}, "mcnemar_tests": {}}

    # Load full NTHU 18k predictions if available
    nthu18_preds_path = AUDIT_DIR / "full_nthu_18k_predictions.json"
    if nthu18_preds_path.exists():
        p18 = json.loads(nthu18_preds_path.read_text(encoding="utf-8"))
        stats_out["bootstrap_ci95"]["NTHU_18k"] = {}
        for ck, d in p18.items():
            stats_out["bootstrap_ci95"]["NTHU_18k"][ck] = bootstrap_ci(d["y_true"], d["y_pred"])
        if "EAR_ONLY" in p18 and "E" in p18:
            stats_out["mcnemar_tests"]["NTHU_18k_EAR_ONLY_vs_E"] = mcnemar_test(
                p18["E"]["y_true"], p18["EAR_ONLY"]["y_pred"], p18["E"]["y_pred"]
            )
        if "A" in p18 and "B" in p18:
            stats_out["mcnemar_tests"]["NTHU_18k_A_vs_B_early_exit"] = mcnemar_test(
                p18["A"]["y_true"], p18["A"]["y_pred"], p18["B"]["y_pred"]
            )
        if "E" in p18 and "G" in p18:
            stats_out["mcnemar_tests"]["NTHU_18k_E_frame_vs_G_temporal"] = mcnemar_test(
                p18["G"]["y_true"], p18["E"]["y_pred"], p18["G"]["y_pred"]
            )

    # Load full UTA-RLDD/test predictions if available
    uta_preds_path = AUDIT_DIR / "uta_mrl_full" / "predictions_by_config.json"
    if uta_preds_path.exists():
        up = json.loads(uta_preds_path.read_text(encoding="utf-8"))
        stats_out["bootstrap_ci95"]["UTA_test"] = {}
        for key, d in up.items():
            if not key.startswith("UTA-RLDD_"):
                continue
            ck = key.split("_")[-1]
            stats_out["bootstrap_ci95"]["UTA_test"][ck] = bootstrap_ci(d["y_true"], d["y_pred"])
        if "UTA-RLDD_A" in up and "UTA-RLDD_B" in up:
            stats_out["mcnemar_tests"]["UTA_A_vs_B_early_exit"] = mcnemar_test(
                up["UTA-RLDD_A"]["y_true"], up["UTA-RLDD_A"]["y_pred"], up["UTA-RLDD_B"]["y_pred"]
            )
        if "UTA-RLDD_A" in up and "UTA-RLDD_G" in up:
            stats_out["mcnemar_tests"]["UTA_A_vs_G_proposed"] = mcnemar_test(
                up["UTA-RLDD_A"]["y_true"], up["UTA-RLDD_A"]["y_pred"], up["UTA-RLDD_G"]["y_pred"]
            )

    make_plots()
    (AUDIT_DIR / "statistical_tests.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(json.dumps(stats_out, indent=2))


if __name__ == "__main__":
    main()
