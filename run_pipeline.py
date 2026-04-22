"""
run_pipeline.py
Master script: runs the full analysis pipeline end-to-end.
Usage:
    python run_pipeline.py
"""

from src.data_loader import load_all
from src.cleaning import run_cleaning_pipeline
from src.geospatial import run_geospatial_pipeline
from src.metrics import run_metrics_pipeline
from src.visualization import run_visualization_pipeline

if __name__ == "__main__":
    print("=" * 60)
    print("EMERGENCY ACCESS PERU — FULL PIPELINE")
    print("=" * 60)

    raw     = load_all()
    cleaned = run_cleaning_pipeline(raw)
    geo     = run_geospatial_pipeline(cleaned)
    metrics = run_metrics_pipeline(geo)
    run_visualization_pipeline(metrics, geo)

    print("\n[OK] Pipeline complete. Run the app with:")
    print("   streamlit run app.py")