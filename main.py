from src.metrics import extract_video_metrics
from src.fuzzy_engine import run_fuzzy_assessment
from src.evaluate import evaluate_and_plot
from src.render_video import render_annotated_video
from src.depth_check import run_depth_comparison


def main():
    video_path = "data/walkthrough.mp4"
    metrics_csv = "outputs/frame_metrics.csv"
    risks_csv = "outputs/frame_risks.csv"
    output_video = "outputs/annotated_walkthrough.mp4"
    depth_img = "outputs/depth_comparison.png"

    print("1/5 Extracting frame quality & ORB tracking metrics...")
    extract_video_metrics(video_path, metrics_csv, target_fps=5)

    print("\n2/5 Running Mamdani fuzzy risk inference...")
    run_fuzzy_assessment(metrics_csv, risks_csv)

    print("\n3/5 Computing Spearman validation & generating plots...")
    evaluate_and_plot(risks_csv, "outputs")

    print("\n4/5 Rendering annotated HUD walkthrough video...")
    render_annotated_video(video_path, risks_csv, output_video)

    print("\n5/5 Running Depth Anything V2 comparison (GREEN vs. RED)...")
    run_depth_comparison(video_path, risks_csv, depth_img)

    print("\nPipeline complete! Check the outputs/ directory.")


if __name__ == "__main__":
    main()