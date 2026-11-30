import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def estimate_vo_trajectory(video_path: str, risks_csv: str, output_img: str = "outputs/vo_trajectory_2d.png"):
    df = pd.read_csv(risks_csv)
    vname = Path(video_path).name
    v_df = df[df["video_name"] == vname].reset_index(drop=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    orb = cv2.ORB_create(nfeatures=800)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    R_total = np.eye(3)
    t_total = np.zeros((3, 1))
    positions = []

    prev_kp, prev_des = None, None
    K = None

    for _, row in v_df.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        scale = 640.0 / w
        resized = cv2.resize(frame, (640, int(h * scale)))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        if K is None:
            rh, rw = gray.shape
            focal = 0.8 * rw
            K = np.array([
                [focal, 0.0, rw / 2.0],
                [0.0, focal, rh / 2.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)

        kp, des = orb.detectAndCompute(gray, None)

        if prev_des is not None and des is not None and len(prev_des) >= 8 and len(des) >= 8:
            raw = bf.knnMatch(prev_des, des, k=2)
            good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]

            if len(good) >= 15:
                pts1 = np.float64([prev_kp[m.queryIdx].pt for m in good])
                pts2 = np.float64([kp[m.trainIdx].pt for m in good])

                # Skip near-stationary frames where epipolar geometry is degenerate
                if np.mean(np.linalg.norm(pts2 - pts1, axis=1)) > 1.0:
                    try:
                        E, mask = cv2.findEssentialMat(
                            pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0
                        )
                        if E is not None and E.shape == (3, 3):
                            inliers, R, t, _ = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
                            if inliers >= 12:
                                t_total = t_total + R_total @ t
                                R_total = R @ R_total
                    except cv2.error:
                        pass

        positions.append({
            "x": float(t_total[0, 0]),
            "z": float(t_total[2, 0]),
            "status": row["status"],
        })
        prev_kp, prev_des = kp, des

    cap.release()
    pos_df = pd.DataFrame(positions)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(pos_df["x"], pos_df["z"], color="#7f8c8d", linewidth=1.2, alpha=0.6, zorder=1)

    color_map = {
        "GREEN (Good)": "#2ecc71",
        "AMBER (Review)": "#f39c12",
        "RED (Recapture)": "#e74c3c",
    }
    for status, c in color_map.items():
        sub = pos_df[pos_df["status"] == status]
        ax.scatter(sub["x"], sub["z"], c=c, label=status, s=28, edgecolors="k", linewidths=0.25, zorder=2)

    ax.scatter(pos_df["x"].iloc[0], pos_df["z"].iloc[0], c="blue", marker="^", s=100, label="Start", zorder=3)
    ax.set_xlabel("Relative X (up-to-scale)")
    ax.set_ylabel("Relative Z (up-to-scale)")
    ax.set_title(f"Monocular 3D-to-2D Visual Odometry Path (Essential Matrix) — {vname}")
    ax.legend(loc="best", fontsize=9)
    ax.axis("equal")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    Path(output_img).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_img, dpi=150)
    plt.close()
    print(f"Saved 3D-to-2D VO trajectory -> {output_img}")


if __name__ == "__main__":
    estimate_vo_trajectory("data/walkthrough.mp4", "outputs/frame_risks.csv")