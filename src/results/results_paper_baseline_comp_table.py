"""
Create a copy/pasteable CSV summary table from result txt files, comparing the main DynamicsNet model to comparison/previous architectures.

Each model points directly to its own result .txt file.

Example:
python3 src/results/results_paper_baseline_comp_table.py \
  --models \
    DynamicsNet=results_data/addb/dynamicsnet_main/test/all_activities_yaw_root.txt \
    "Vanilla LSTM"=results_data/addb/lstm/test/all_activities_yaw_root.txt \
    "GroundLinkNet CNN"=results_data/addb/groundlink/test/all_activities_yaw_root.txt \
    "Vanilla GNN"=results_data/addb/baseline_gnn/test/all_activities_yaw_root.txt \
    ...
  --outpath results_outputs/addb
"""

import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from results.helpers import *


OUTPUT_FILENAME = "comparison_model_table.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=(
            "Models to include in table. Format: "
            '"DynamicsNet=path/to/all_activities_yaw_root.txt" '
            '"Vanilla LSTM=path/to/all_activities_yaw_root.txt"'
        ),
    )
    parser.add_argument(
        "--metric",
        choices=["MAE", "RMSE"],
        default="MAE",
        help="Metric block to parse from each results txt.",
    )
    parser.add_argument(
        "--outpath",
        default=None,
        help="Optional output directory where the CSV file will be saved.",
    )
    parser.add_argument(
        "--print-markdown",
        action="store_true",
        help="Also print a markdown table preview.",
    )

    args = parser.parse_args()

    # Parse args like:
    #   DynamicsNet=path/to/all_activities_yaw_root.txt
    #   "Vanilla LSTM"=path/to/all_activities_yaw_root.txt
    models = parse_key_value_args(args.models)

    rows = build_results_table(
        items=list(models.items()),
        row_label="Model",
        get_txt_path=lambda txt_path: txt_path,
        metric=args.metric,
        skip_missing=False,
    )

    # Sort models by GRF norm error (lowest to highest)
    rows.sort(key=lambda row: float(row["GRF norm (%BW)"]))

    print_copy_paste_csv(rows, row_label="Model")

    if args.print_markdown:
        print_markdown_table(rows, row_label="Model")

    if args.outpath is not None:
        saved_path = write_results_table_csv(
            rows=rows,
            outdir=args.outpath,
            row_label="Model",
            filename=OUTPUT_FILENAME,
        )
        print(f"\nSaved CSV to: {saved_path}")


if __name__ == "__main__":
    main()
