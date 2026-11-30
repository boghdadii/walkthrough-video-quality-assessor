import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score
from pathlib import Path


def block_bootstrap_ci(df: pd.DataFrame, metric_fn, block_size: int = 10, n_boot: int = 1000, seed: int = 42):
    """Compute 95% CI via block bootstrap (resampling contiguous blocks within each video)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for _, grp in df.groupby("video_name"):
        for start in range(0, len(grp), block_size):
            blocks.append(grp.iloc[start : start + block_size])

    n_blocks = len(blocks)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        sample = pd.concat([blocks[i] for i in idx], ignore_index=True)
        val = metric_fn(sample)
        if not np.isnan(val):
            stats.append(val)

    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_and_plot(input_csv: str, output_dir: str = "outputs"):
    df = pd.read_csv(input_csv)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    eval_df = df[df["frame_idx"] > 0].copy().reset_index(drop=True)
    eval_df["tracking_collapsed"] = (eval_df["inlier_count"] < 50).astype(int)
    eval_df["pred_fuzzy"] = (eval_df["capture_risk"] >= 66).astype(int)
    eval_df["pred_blur"] = (eval_df["sharpness"] < 25).astype(int)

    # Leave-One-Video-Out Logistic Regression baseline
    features = ["sharpness", "exposure_error", "motion_mag", "ambiguity_ratio"]
    X = eval_df[features].values
    y_true = eval_df["tracking_collapsed"].values
    videos = eval_df["video_name"].unique()
    pred_logreg = np.zeros_like(y_true)

    if len(videos) >= 2:
        for val_vid in videos:
            train_m = eval_df["video_name"] != val_vid
            val_m = eval_df["video_name"] == val_vid
            clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
            clf.fit(X[train_m], y_true[train_m])
            pred_logreg[val_m] = clf.predict(X[val_m])
        cv_label = "Logistic Regression (LOVO-CV)"
    else:
        split = len(eval_df) // 2
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        clf.fit(X[:split], y_true[:split])
        pred_logreg[split:] = clf.predict(X[split:])
        cv_label = "Logistic Regression (50/50 Split)"

    eval_df["pred_logreg"] = pred_logreg

    # 1. Spearman rho with 95% Block Bootstrap CI (2-second blocks = 10 frames)
    rho_all, _ = spearmanr(eval_df["capture_risk"], eval_df["inlier_count"])
    rho_lo, rho_hi = block_bootstrap_ci(
        eval_df, lambda d: spearmanr(d["capture_risk"], d["inlier_count"])[0]
    )
    print("=== Spearman Rank Correlation (Block Bootstrap 95% CI, 2s blocks) ===")
    print(f"Overall ({len(eval_df)} frames, {len(videos)} videos): rho = {rho_all:.3f} [95% CI: {rho_lo:.3f}, {rho_hi:.3f}]")
    for vname, grp in eval_df.groupby("video_name"):
        rho_v, _ = spearmanr(grp["capture_risk"], grp["inlier_count"])
        print(f"  - {vname} ({len(grp)} frames): rho = {rho_v:.3f}")

    # 2. Baseline Comparison with Block Bootstrap 95% CI on F1
    print("\n=== Tracking-Collapse Detection (inlier_count < 50) ===")
    rows = []
    for name, col in [
        ("Plain Blur Threshold (sharpness < 25)", "pred_blur"),
        ("Mamdani Fuzzy Engine (RED >= 66, zero-shot)", "pred_fuzzy"),
        (cv_label, "pred_logreg"),
    ]:
        p = precision_score(eval_df["tracking_collapsed"], eval_df[col], zero_division=0)
        r = recall_score(eval_df["tracking_collapsed"], eval_df[col], zero_division=0)
        f1 = f1_score(eval_df["tracking_collapsed"], eval_df[col], zero_division=0)
        f1_lo, f1_hi = block_bootstrap_ci(
            eval_df, lambda d, c=col: f1_score(d["tracking_collapsed"], d[c], zero_division=0)
        )
        rows.append({
            "Model": name,
            "Precision": round(p, 3),
            "Recall": round(r, 3),
            "F1": round(f1, 3),
            "F1 95% CI": f"[{f1_lo:.3f}, {f1_hi:.3f}]",
        })

    print(pd.DataFrame(rows).to_string(index=False))

    # 3. Plot 1: Timeline for first video
    first_vid = videos[0]
    v_df = eval_df[eval_df["video_name"] == first_vid]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.axhspan(0, 35, color="#2ecc71", alpha=0.15, label="GREEN (Good)")
    ax1.axhspan(35, 65, color="#f39c12", alpha=0.15, label="AMBER (Review)")
    ax1.axhspan(65, 100, color="#e74c3c", alpha=0.15, label="RED (Recapture)")
    ax1.plot(v_df["time_sec"], v_df["capture_risk"], color="#2c3e50", linewidth=1.8)
    ax1.set_ylabel("Fuzzy Capture Risk (0-100)")
    ax1.set_ylim(0, 100)
    ax1.set_title(f"Walkthrough Capture-Quality Timeline — {first_vid}")
    ax1.legend(loc="upper right", ncol=3, fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.plot(v_df["time_sec"], v_df["inlier_count"], color="#2980b9", linewidth=1.6)
    ax2.fill_between(v_df["time_sec"], v_df["inlier_count"], color="#2980b9", alpha=0.15)
    ax2.axhline(50, color="#e74c3c", linestyle="--", linewidth=1.0, label="Collapse Threshold (50)")
    ax2.set_xlabel("Video Time (seconds)")
    ax2.set_ylabel("ORB RANSAC Inliers")
    ax2.set_title(f"Downstream Tracking Proxy (rho = {rho_all:.3f}, 95% CI [{rho_lo:.3f}, {rho_hi:.3f}])")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out / "risk_timeline.png", dpi=150)
    plt.close()

    # 4. Plot 2: Multi-video Validation Scatter + Boxplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = eval_df["status"].map({
        "GREEN (Good)": "#2ecc71",
        "AMBER (Review)": "#f39c12",
        "RED (Recapture)": "#e74c3c",
    })
    ax1.scatter(eval_df["capture_risk"], eval_df["inlier_count"], c=colors, alpha=0.55, edgecolors="k", linewidths=0.25)
    ax1.axhline(50, color="#e74c3c", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Fuzzy Capture Risk Score")
    ax1.set_ylabel("Surviving ORB Inliers")
    ax1.set_title(f"Risk vs. Tracking Survival (rho = {rho_all:.3f})")
    ax1.grid(alpha=0.3)

    order = ["GREEN (Good)", "AMBER (Review)", "RED (Recapture)"]
    data_groups = [eval_df[eval_df["status"] == s]["inlier_count"].values for s in order]
    bp = ax2.boxplot(data_groups, tick_labels=["GREEN", "AMBER", "RED"], patch_artist=True)
    for patch, c in zip(bp["boxes"], ["#2ecc71", "#f39c12", "#e74c3c"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax2.set_ylabel("Surviving ORB Inliers")
    ax2.set_title(f"Tracking Survival by Risk Band ({len(videos)} Videos)")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out / "validation_plot.png", dpi=150)
    plt.close()
    print(f"\nSaved plots -> {out / 'risk_timeline.png'} and {out / 'validation_plot.png'}")


if __name__ == "__main__":
    evaluate_and_plot("outputs/frame_risks.csv", "outputs")