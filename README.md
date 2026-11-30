# WalkthroughQA: Explainable Capture-Quality Assessor for Building Surveys

An interpretable computer vision and fuzzy logic pipeline that assesses walkthrough video quality in real time, predicts downstream visual localisation failure, and outputs plain-English recapture warnings before leaving the site.

> **Scope Note:** This project uses handheld and stock indoor walkthrough videos (3 videos, 827 evaluated frames) as an accessible proxy for 360° building survey pipelines, validating capture-risk predictions against frame-to-frame ORB feature tracking survival, monocular depth recovery, and 3D-to-2D visual odometry.

## System Architecture
1. **Per-Frame Quality, Repetitiveness & Tracking Extraction (`src/metrics.py`):** Samples video at 5 FPS and computes sharpness (Laplacian variance), exposure error (mean brightness deviation + clipped pixel ratio), motion speed (Farneback dense optical flow), scene repetitiveness/match ambiguity (Lowe's ratio-test failure rate), and a downstream localisation proxy (ORB + RANSAC homography inliers).
2. **Mamdani Fuzzy Inference Engine (`src/fuzzy_engine.py`):** Maps continuous quality indicators into an inherently interpretable capture-risk score (`0–100`) categorized into **GREEN (Good)**, **AMBER (Review)**, and **RED (Recapture)**, paired with actionable field warnings.
3. **Statistical Validation & Baselines (`src/evaluate.py`):** Evaluates tracking-collapse detection (`inlier_count < 50`) using **2-second block bootstrap 95% confidence intervals** (accounting for temporal autocorrelation) against a plain blur threshold and a Leave-One-Video-Out Logistic Regression baseline.
4. **3D Geometry & Depth Impact (`src/geometry_3d.py`, `src/depth_check.py`):** Estimates an up-to-scale 3D-to-2D monocular Visual Odometry path via the Essential Matrix (`cv2.findEssentialMat` + `cv2.recoverPose`) colored by fuzzy confidence, and illustrates downstream 3D structural degradation using **Depth Anything V2**.

## Key Results (3 Videos, 827 Frames)
* **Overall Spearman Rank Correlation (Fuzzy Risk vs. ORB Inliers):** $\rho = -0.842$ (**95% Block Bootstrap CI:** $[-0.905, -0.748]$)
  * `walkthrough.mp4` (363 frames): $\rho = -0.893$
  * `walkthrough_2_corridor.mp4` (324 frames): $\rho = -0.352$
  * `walkthrough_3_office.mp4` (140 frames): $\rho = -0.336$

### Tracking-Collapse Detection (`inlier_count < 50`)
| Model | Precision | Recall | F1 | F1 95% Block Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| Plain Blur Threshold (`sharpness < 25`) | 0.945 | 0.911 | 0.928 | `[0.868, 0.971]` |
| **Mamdani Fuzzy Engine (RED $\ge$ 66, zero-shot)** | 0.670 | **0.974** | 0.794 | `[0.668, 0.885]` |
| Logistic Regression (Leave-One-Video-Out CV) | 0.923 | 0.758 | 0.832 | `[0.745, 0.897]` |

*In a field survey QA setting, missing a collapsed segment requires a costly repeat site visit; the zero-shot Mamdani fuzzy system achieves the highest recall (**97.4%**) while remaining 100% rule-interpretable without requiring labeled training data.*

### Capture-Quality Timeline & Tracking Validation
![Risk Timeline](outputs/risk_timeline.png)
![Validation Plot](outputs/validation_plot.png)

### 3D-to-2D Visual Odometry Path (Essential Matrix)
![VO Trajectory](outputs/vo_trajectory_2d.png)

### Downstream 3D Depth Illustration (Depth Anything V2)
Comparing monocular depth estimation on a GREEN frame vs. a RED-flagged motion-blur frame illustrates how poor capture quality degrades 3D structural recovery alongside feature tracking:
![Depth Comparison](outputs/depth_comparison.png)

## Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/metrics.py
python src/fuzzy_engine.py
python src/evaluate.py
python src/geometry_3d.py
python src/depth_check.py