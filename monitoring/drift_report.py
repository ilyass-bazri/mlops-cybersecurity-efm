import os
import sys

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

from src.data_loader import load_nsl_kdd


REPORT_PATH = os.path.join(
    os.path.dirname(__file__),
    "reports",
    "drift_report.html"
)

DROP_COLUMNS = ["label", "difficulty"]


def generate_drift_report():
    print("Generating drift report...")

    train_df, test_df = load_nsl_kdd()

    reference_data = train_df.drop(columns=DROP_COLUMNS)
    current_data = test_df.drop(columns=DROP_COLUMNS)

    reference_data = reference_data.sample(n=5000, random_state=42)
    current_data = current_data.sample(n=5000, random_state=42)

    report = Report(metrics=[
        DataDriftPreset()
    ])

    report.run(reference_data=reference_data, current_data=current_data)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    report.save_html(REPORT_PATH)

    print(f"Drift report saved at: {REPORT_PATH}")


if __name__ == "__main__":
    generate_drift_report()