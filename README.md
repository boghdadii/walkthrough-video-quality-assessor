# WalkthroughQA: Explainable Capture-Quality Assessor for Building Surveys

An interpretable computer vision and fuzzy logic pipeline that assesses walkthrough video quality in real time, predicts downstream visual localisation and 3D depth-estimation failure, and outputs plain-English recapture warnings before leaving the site.

> **Scope Note:** This project uses a handheld phone walkthrough as an accessible proxy for 360° building survey pipelines, validating capture-risk predictions against frame-to-frame ORB feature tracking survival and monocular depth recovery.

## System Architecture
1. **Per-Frame Quality & Tracking Extraction (`src/metrics.py`):** Samples video at 5 FPS and computes sharpness (Laplacian variance), exposure error (mean brightness deviation + clipped pixel ratio), motion speed (Farneback dense optical flow), and a downstream localisation proxy (ORB + RANSAC homography inliers).
2. **Mamdani Fuzzy Inference Engine (`src/fuzzy_engine.py`):** Maps continuous quality metrics into an inherently interpretable capture-risk score (`0–100`) categorized into **GREEN (Good)**, **AMBER (Review)**, and **RED (Recapture)**, paired with actionable plain-English warnings.
3. **Quantitative Validation & Visualization (`src/evaluate.py`, `src/render_video.py`):** Validates fuzzy risk scores against downstream ORB tracking collapse using Spearman's rank correlation and renders an annotated HUD video.
4. **Downstream 3D Depth Impact (`src/depth_check.py`):** Runs **Depth Anything V2** (`Depth-Anything-V2-Small-hf`) on the cleanest GREEN frame vs. a RED-flagged motion-blur frame to demonstrate how poor capture quality degrades 3D structural recovery.

## Explainable AI: Mamdani Fuzzy Inference System
Unlike black-box deep learning classifiers that require post-hoc approximations (e.g., Grad-CAM), this pipeline uses an **inherently interpretable Mamdani fuzzy rule base** (`scikit-fuzzy`) so every risk score is directly traceable to human-readable rules and actionable field guidance.

### Linguistic Variables & Membership Functions
* **Sharpness (Laplacian Variance, `0–160`):** `low` (trapezoidal `[0, 0, 12, 30]`), `medium` (triangular `[18, 45, 75]`), `high` (trapezoidal `[60, 85, 160, 160]`)
* **Exposure Error (`0.0–0.70`):** `good` (trapezoidal `[0, 0, 0.08, 0.16]`), `moderate` (triangular `[0.10, 0.22, 0.35]`), `poor` (trapezoidal `[0.28, 0.40, 0.70, 0.70]`)
* **Motion Magnitude (Farneback Flow px, `0–20`):** `slow` (trapezoidal `[0, 0, 1.8, 3.2]`), `moderate` (triangular `[2.2, 4.2, 6.5]`), `fast` (trapezoidal `[5.0, 7.5, 20.0, 20.0]`)
* **Output — Capture Risk (`0–100`, Centroid Defuzzification):** `low` (GREEN: `0–35`), `medium` (AMBER: `36–65`), `high` (RED: `66–100`)

### Core Rule Base
| Condition (IF) | Consequent (THEN) | Field Action |
| :--- | :--- | :--- |
| `sharpness` is **low** OR `motion` is **fast** OR `exposure` is **poor** | `risk` is **high (RED)** | Slow down / stabilize / add lighting & recapture segment |
| `sharpness` is **medium** AND (`motion` is **moderate** OR `exposure` is **moderate**) | `risk` is **medium (AMBER)** | Flag segment for review before leaving site |
| `sharpness` is **high/medium** AND `exposure` is **good** AND `motion` is **slow** | `risk` is **low (GREEN)** | Good capture quality — no action needed |

### Sample Real-Time Explanations
* `t=0.20s` | **GREEN (17.75)** | `Good capture quality — no action needed.`
* `t=2.62s` | **AMBER (50.00)** | `Detected moderate blur (sharpness=41.8), elevated motion (flow=4.8px) -> review segment before leaving site.`
* `t=20.13s` | **RED (83.46)** | `Detected moderate blur (sharpness=32.1), fast camera movement (flow=8.2px) -> slow down walking/panning speed.`

## Key Results
Evaluated across 364 sampled frames of a multi-condition indoor walkthrough (steady walk, fast panning, poor lighting, low-texture walls):

* **Spearman Correlation (Risk vs. ORB Inlier Count):** $\rho = -0.861$ ($p = 5.30 \times 10^{-108}$)
* **Spearman Correlation (Risk vs. Inlier Ratio):** $\rho = -0.833$ ($p = 9.43 \times 10^{-95}$)

| Fuzzy Risk Band | Frame Count | Mean Risk Score | Mean ORB Inliers | Mean Inlier Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **GREEN (Good)** | 64 | 25.19 | 323.19 | 0.97 |
| **AMBER (Review)** | 102 | 49.97 | 274.93 | 0.90 |
| **RED (Recapture)** | 197 | 82.59 | 26.18 | 0.14 |

*Frames flagged as RED exhibited a **91.9% drop** in surviving visual tracking features compared to GREEN frames.*

### Capture-Quality Timeline
![Risk Timeline](outputs/risk_timeline.png)

### Downstream Tracking Validation
![Validation Plot](outputs/validation_plot.png)

### Downstream 3D Depth Impact (Depth Anything V2)
Comparing monocular depth estimation on the cleanest GREEN frame vs. a RED-flagged motion-blur frame confirms that high-risk capture degrades 3D structural recovery alongside feature tracking:

![Depth Comparison](outputs/depth_comparison.png)

## Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py