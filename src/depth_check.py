import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from transformers import pipeline
from pathlib import Path


def run_depth_comparison(video_path: str, risks_csv: str, output_img: str = "outputs/depth_comparison.png"):
    df = pd.read_csv(risks_csv)

    # Pick the cleanest GREEN frame and the worst RED frame (skipping frame 0)
    valid = df.iloc[1:]
    best_green = valid[valid["status"].str.startswith("GREEN")].sort_values("capture_risk").iloc[0]
    worst_red = valid[valid["status"].str.startswith("RED")].sort_values("capture_risk", ascending=False).iloc[0]

    # Load frames from video
    cap = cv2.VideoCapture(video_path)
    frames = {}
    for label, row in [("GREEN", best_green), ("RED", worst_red)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Could not read frame {row['frame_idx']}")
        frames[label] = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), row)
    cap.release()

    # Run Depth Anything V2 (Small — fast on CPU, ~98MB download)
    print("Loading Depth Anything V2...")
    depth_pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, label in enumerate(["GREEN", "RED"]):
        rgb, row = frames[label]
        depth_map = np.array(depth_pipe(Image.fromarray(rgb))["depth"])

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(
            f"{label} Frame (t={row['time_sec']}s | Risk={row['capture_risk']} | Inliers={int(row['inlier_count'])})",
            fontsize=10,
            fontweight="bold",
            color="#27ae60" if label == "GREEN" else "#c0392b",
        )
        axes[i, 0].axis("off")

        axes[i, 1].imshow(depth_map, cmap="inferno")
        axes[i, 1].set_title(f"Monocular Depth Map (Depth Anything V2) — {label}", fontsize=10)
        axes[i, 1].axis("off")

    plt.tight_layout()
    Path(output_img).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_img, dpi=150)
    plt.close()
    print(f"Saved depth comparison -> {output_img}")


if __name__ == "__main__":
    run_depth_comparison("data/walkthrough.mp4", "outputs/frame_risks.csv")