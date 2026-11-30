import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path


def evaluate_and_plot(input_csv: str, output_dir: str = "outputs"):
    df = pd.read_csv(input_csv)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Drop frame 0 (no previous frame for optical flow / ORB matching)
    eval_df = df.iloc[1:].copy()

    # 1. Spearman rank correlation: higher fuzzy risk should mean FEWER ORB inliers (negative rho)
    rho_inliers, p_inliers = spearmanr(eval_df["capture_risk"], eval_df["inlier_count"])
    rho_ratio, p_ratio = spearmanr(eval_df["capture_risk"], eval_df["inlier_ratio"])

    print("=== Quantitative Validation (Fuzzy Risk vs. Downstream Tracking) ===")
    print(f"Spearman rho (Risk vs. ORB Inlier Count): {rho_inliers:.3f} (p = {p_inliers:.2e})")
    print(f"Spearman rho (Risk vs. Inlier Ratio):     {rho_ratio:.3f} (p = {p_ratio:.2e})\n")

    print("=== Mean ORB Inliers by Fuzzy Status ===")
    summary = eval_df.groupby("status")[["capture_risk", "inlier_count", "inlier_ratio"]].agg(["count", "mean"]).round(2)
    print(summary)

    # 2. Plot 1: Green / Amber / Red Confidence Timeline (BT Project 2 & 3 visual)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.axhspan(0, 35, color="#2ecc71", alpha=0.15, label="GREEN (Good)")
    ax1.axhspan(35, 65, color="#f39c12", alpha=0.15, label="AMBER (Review)")
    ax1.axhspan(65, 100, color="#e74c3c", alpha=0.15, label="RED (Recapture)")
    ax1.plot(eval_df["time_sec"], eval_df["capture_risk"], color="#2c3e50", linewidth=1.8)
    ax1.set_ylabel("Fuzzy Capture Risk (0-100)")
    ax1.set_ylim(0, 100)
    ax1.set_title("Walkthrough Capture-Quality Timeline (Green / Amber / Red Zones)")
    ax1.legend(loc="upper right", ncol=3, fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.plot(eval_df["time_sec"], eval_df["inlier_count"], color="#2980b9", linewidth=1.6)
    ax2.fill_between(eval_df["time_sec"], eval_df["inlier_count"], color="#2980b9", alpha=0.15)
    ax2.set_xlabel("Video Time (seconds)")
    ax2.set_ylabel("ORB RANSAC Inliers")
    ax2.set_title(f"Downstream Visual Tracking Proxy (Spearman rho = {rho_inliers:.3f}, p = {p_inliers:.1e})")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out / "risk_timeline.png", dpi=150)
    plt.close()

    # 3. Plot 2: Validation Scatter + Boxplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    colors = eval_df["status"].map({
        "GREEN (Good)": "#2ecc71",
        "AMBER (Review)": "#f39c12",
        "RED (Recapture)": "#e74c3c",
    })
    ax1.scatter(eval_df["capture_risk"], eval_df["inlier_count"], c=colors, alpha=0.65, edgecolors="k", linewidths=0.3)
    ax1.set_xlabel("Fuzzy Capture Risk Score")
    ax1.set_ylabel("Surviving ORB Inliers")
    ax1.set_title(f"Risk vs. Tracking Survival (rho = {rho_inliers:.3f})")
    ax1.grid(alpha=0.3)

    order = ["GREEN (Good)", "AMBER (Review)", "RED (Recapture)"]
    data_groups = [eval_df[eval_df["status"] == s]["inlier_count"].values for s in order]
    bp = ax2.boxplot(data_groups, tick_labels=["GREEN", "AMBER", "RED"], patch_artist=True)
    for patch, c in zip(bp["boxes"], ["#2ecc71", "#f39c12", "#e74c3c"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax2.set_ylabel("Surviving ORB Inliers")
    ax2.set_title("Tracking Survival by Fuzzy Risk Band")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out / "validation_plot.png", dpi=150)
    plt.close()

    print(f"\nSaved plots -> {out / 'risk_timeline.png'} and {out / 'validation_plot.png'}")


if __name__ == "__main__":
    evaluate_and_plot("outputs/frame_risks.csv", "outputs")