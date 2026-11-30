import cv2
import numpy as np
import pandas as pd
from pathlib import Path


def extract_single_video(video_path: Path, target_fps: int = 5) -> list[dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(orig_fps / target_fps)))

    orb = cv2.ORB_create(nfeatures=500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    records = []
    prev_gray = None
    prev_kp, prev_des = None, None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        h, w = frame.shape[:2]
        scale = 640.0 / w
        resized = cv2.resize(frame, (640, int(h * scale)))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray))
        clipped_ratio = float(np.mean((gray < 15) | (gray > 240)))
        exposure_error = abs(mean_brightness - 127.5) / 127.5 + clipped_ratio

        kp, des = orb.detectAndCompute(gray, None)
        motion_mag = 0.0
        good_matches = 0
        ambiguity_ratio = 0.0
        inlier_count = 0
        inlier_ratio = 0.0

        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            motion_mag = float(np.mean(mag))

            if prev_des is not None and des is not None and len(prev_des) >= 4 and len(des) >= 4:
                raw_matches = bf.knnMatch(prev_des, des, k=2)
                valid_pairs = [pair for pair in raw_matches if len(pair) == 2]
                good = [m for m, n in valid_pairs if m.distance < 0.75 * n.distance]
                good_matches = len(good)

                # Repetitiveness / match ambiguity proxy (higher = more ambiguous/repetitive features)
                if len(valid_pairs) > 0:
                    ambiguity_ratio = 1.0 - (good_matches / len(valid_pairs))
                else:
                    ambiguity_ratio = 1.0

                if good_matches >= 8:
                    src_pts = np.float32([prev_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    if mask is not None:
                        inlier_count = int(mask.sum())
                        inlier_ratio = inlier_count / good_matches
            else:
                ambiguity_ratio = 1.0

        records.append({
            "video_name": video_path.name,
            "frame_idx": frame_idx,
            "time_sec": round(frame_idx / orig_fps, 2),
            "sharpness": round(sharpness, 2),
            "mean_brightness": round(mean_brightness, 2),
            "clipped_ratio": round(clipped_ratio, 4),
            "exposure_error": round(exposure_error, 4),
            "motion_mag": round(motion_mag, 3),
            "ambiguity_ratio": round(ambiguity_ratio, 4),
            "good_matches": good_matches,
            "inlier_count": inlier_count,
            "inlier_ratio": round(inlier_ratio, 4),
        })

        prev_gray = gray
        prev_kp, prev_des = kp, des
        frame_idx += 1

    cap.release()
    return records


def extract_all_videos(data_dir: str = "data", output_csv: str = "outputs/frame_metrics.csv", target_fps: int = 5) -> pd.DataFrame:
    video_files = sorted(
        list(Path(data_dir).glob("*.mp4")) + list(Path(data_dir).glob("*.mov"))
    )
    if not video_files:
        raise FileNotFoundError(f"No .mp4 or .mov files found in {data_dir}/")

    all_records = []
    for vf in video_files:
        print(f"Processing {vf.name}...")
        all_records.extend(extract_single_video(vf, target_fps=target_fps))

    df = pd.DataFrame(all_records)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"\nProcessed {len(df)} total frames across {len(video_files)} video(s) -> {output_csv}")
    print(df.groupby("video_name")[["sharpness", "motion_mag", "ambiguity_ratio", "inlier_count"]].mean().round(2))
    return df


if __name__ == "__main__":
    extract_all_videos("data", "outputs/frame_metrics.csv", target_fps=5)