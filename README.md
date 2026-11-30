# WalkthroughQA: Explainable Capture-Quality Assessor for Building Surveys

An interpretable computer vision and fuzzy logic pipeline that assesses walkthrough video quality in real time, predicts downstream visual localisation and 3D depth-estimation failure, and outputs plain-English recapture warnings before leaving the site.

> **Scope Note:** This project uses a handheld phone walkthrough as an accessible proxy for 360° building survey pipelines, validating capture-risk predictions against frame-to-frame ORB feature tracking survival and monocular depth recovery.

## System Architecture
1. **Per-Frame Quality & Tracking Extraction (`src/metrics.py`):** Samples video at 5 FPS and computes sharpness (Laplacian variance), exposure error (mean brightness deviation + clipped pixel ratio), motion speed (Farneback dense optical flow), and a downstream localisation proxy (ORB + RANSAC homography inliers).
2. **Mamdani Fuzzy Inference Engine (`src/fuzzy_engine.py`):** Maps continuous quality metrics into an inherently interpretable capture-risk score (`0–100`) categorized into **GREEN (Good)**, **AMBER (Review)**, and **RED (Recapture)**, paired with actionable plain-English warnings.
3. **Quantitative Validation & Visualization (`src/evaluate.py`, `src/render_video.py`):** Validates fuzzy risk scores against downstream ORB tracking collapse using Spearman's rank correlation and renders an annotated HUD video.
4. **Downstream 3D Depth Impact (`src/depth_check.py`):** Runs **Depth Anything V2** (`Depth-Anything-V2-Small-hf`) on the cleanest GREEN frame vs. a RED-flagged motion-blur frame to demonstrate how poor capture quality degrades 3D structural recovery.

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