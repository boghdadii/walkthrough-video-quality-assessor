import cv2
import pandas as pd
import numpy as np
from pathlib import Path


STATUS_COLORS = {
    "GREEN (Good)": (46, 204, 113),     # BGR: Green
    "AMBER (Review)": (18, 156, 243),   # BGR: Amber
    "RED (Recapture)": (60, 76, 231),   # BGR: Red
}


def render_annotated_video(video_path: str, risks_csv: str, output_video: str):
    df = pd.read_csv(risks_csv)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize output to 960px width for crisp HUD + fast rendering
    out_w = 960
    out_h = int(orig_h * (out_w / orig_w))

    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps, (out_w, out_h))

    sampled_indices = df["frame_idx"].values
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (out_w, out_h))

        # Match current frame to the latest sampled assessment
        pos = int(np.searchsorted(sampled_indices, frame_idx, side="right")) - 1
        pos = max(0, min(pos, len(df) - 1))
        row = df.iloc[pos]

        status = row["status"]
        risk = row["capture_risk"]
        color = STATUS_COLORS.get(status, (200, 200, 200))

        # Semi-transparent top HUD bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (out_w, 110), (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

        # Status badge & Risk score
        cv2.rectangle(frame, (15, 15), (265, 55), color, -1)
        cv2.putText(frame, status, (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Risk: {risk:.1f}/100", (285, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        # Live risk progress bar
        bar_x, bar_y, bar_w, bar_h = 475, 24, 220, 20
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        fill_w = int(bar_w * (min(risk, 100) / 100.0))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

        # Live metrics line
        metrics_txt = (
            f"Sharpness: {row['sharpness']:.1f}  |  "
            f"Motion: {row['motion_mag']:.1f}px  |  "
            f"Exp Err: {row['exposure_error']:.2f}  |  "
            f"ORB Inliers: {int(row['inlier_count'])}"
        )
        cv2.putText(frame, metrics_txt, (15, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        # Plain-English explanation / action
        expl = str(row["explanation"])
        if len(expl) > 95:
            expl = expl[:92] + "..."
        cv2.putText(frame, expl, (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Rendered annotated walkthrough -> {output_video}")


if __name__ == "__main__":
    render_annotated_video(
        "data/walkthrough.mp4",
        "outputs/frame_risks.csv",
        "outputs/annotated_walkthrough.mp4",
    )