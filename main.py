"""
main.py  —  One-command Pipeline Runner
-----------------------------------------
Trains the K-Means model on the real Mall_Customers.csv dataset
and saves all 12 visualisations + model artifacts to reports/.

Usage:
    python main.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model     import run_pipeline, DATA_PATH
from src.visualize import save_all

if __name__ == "__main__":
    print("=" * 60)
    print("  Mall Customer Segmentation — Full Pipeline")
    print("  Using: Real Mall_Customers.csv (200 rows)")
    print("=" * 60)

    df_seg, inertia_map, sil_map, km, scaler = run_pipeline(DATA_PATH)

    print()
    save_all(df_seg, inertia_map, sil_map)

    print()
    print("=" * 60)
    print("✅  Pipeline complete! Summary:")
    print("   • Trained K-Means (k=5) on 200 real customers")
    print("   • Model + Scaler → reports/")
    print("   • 12 plots        → reports/")
    print()
    print("🚀  Next step — launch the dashboard:")
    print("   streamlit run app/app.py")
    print("=" * 60)
