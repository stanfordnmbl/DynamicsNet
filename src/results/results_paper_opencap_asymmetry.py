# Computes:
#   symmetry index (SI) = 1 - ((a_involved - a_uninvolved) / a_uninvolved)
#   SI MAE relative to a reference method
#   ROC AUC for detecting asymmetric trials from trial-averaged SI
#
# Input .npy files should be peaks_dicts with structure:
#   peaks_dict[subject][data_id][trial_or_rep] = peak

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from results.helpers import (
    plot_aggregate_curves,
    calc_multi_method_errors_table,
    format_curve_errors_for_csv,
)


def load_peaks(path: str) -> dict:
    return np.load(path, allow_pickle=True).item()


def infer_output_type(path: str) -> str:
    filename = os.path.basename(path)
    if "_aggregate_grf_" in filename:
        return "grf"
    elif "_aggregate_id_knee_angle_" in filename:
        return "id_knee_angle"
    raise ValueError(f"Could not infer output type from filename: {filename}")


# Adapted from Eqn. 2 from OpenCap paper:
# https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011462
def symmetry_index(involved: float, uninvolved: float) -> float:
    if uninvolved == 0:
        return np.nan
    return 1.0 - ((involved - uninvolved) / uninvolved)


def peak_keys(peaks: dict) -> set:
    return {
        (subj, data_id, trial)
        for subj, methods in peaks.items()
        for data_id, trials in methods.items()
        for trial in trials}


def peaks_to_asymmetry_df(
    involved_peaks: dict,
    uninvolved_peaks: dict,
    involved_label: str,
    uninvolved_label: str,
) -> pd.DataFrame:
    involved_keys = peak_keys(involved_peaks)
    uninvolved_keys = peak_keys(uninvolved_peaks)
    if involved_keys != uninvolved_keys:
        raise ValueError(
            "Involved/uninvolved trials do not match exactly. "
            f"Involved-only: {sorted(involved_keys - uninvolved_keys, key=str)}; "
            f"uninvolved-only: {sorted(uninvolved_keys - involved_keys, key=str)}"
        )

    rows = []
    for subj, data_id, trial in sorted(involved_keys, key=str):
        a_inv = float(involved_peaks[subj][data_id][trial])
        a_uninv = float(uninvolved_peaks[subj][data_id][trial])
        rows.append({
            "subject": subj,
            "data_id": data_id,
            "trial_or_rep": trial,
            "involved_label": involved_label,
            "uninvolved_label": uninvolved_label,
            "involved_peak": a_inv,
            "uninvolved_peak": a_uninv,
            "asymmetry_index": symmetry_index(a_inv, a_uninv),
        })

    return pd.DataFrame(rows)


def matched_wide(df: pd.DataFrame, index_cols=None) -> pd.DataFrame:
    """Require one value per method/key and exactly matching keys across methods."""
    index_cols = index_cols or ["subject", "trial_or_rep"]
    try:
        present = df.assign(_present=True).pivot(index=index_cols, columns="data_id", values="_present")
        wide = df.pivot(index=index_cols, columns="data_id", values="asymmetry_index")
    except ValueError as e:
        raise ValueError("Duplicate subject/trial/method entries found.") from e

    if present.isna().any().any():
        missing = present.isna().stack()
        missing = missing[missing].index.tolist()
        raise ValueError(f"Trials do not match exactly across methods. Missing entries: {missing}")
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Non-finite symmetry-index values found in matched trials.")

    print(f"Exact trial match confirmed across methods ({len(wide)} observations per method).")
    return wide


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["data_id", "involved_label", "uninvolved_label"], as_index=False)
        .agg(
            n=("asymmetry_index", "count"),
            mean=("asymmetry_index", "mean"),
            std=("asymmetry_index", lambda x: x.std(ddof=0)),
            median=("asymmetry_index", "median"),
        )
    )


def calc_si_mae(
    df: pd.DataFrame,
    reference_method: str = "Mocap/Force Plates",
) -> pd.DataFrame:
    wide = matched_wide(df)

    if reference_method not in wide.columns:
        raise ValueError(
            f"Reference method '{reference_method}' not found in data_id. "
            f"Available data_id values: {list(wide.columns)}"
        )

    rows = []
    for method in wide.columns:
        if method == reference_method:
            continue

        err = wide[method] - wide[reference_method]
        rows.append({
            "method": method,
            "reference_method": reference_method,
            "n": len(err),
            "si_mae": err.abs().mean(),
            "si_mae_percent_points": 100.0 * err.abs().mean(),
            "si_bias": err.mean(),
            "si_bias_percent_points": 100.0 * err.mean(),
        })

    return pd.DataFrame(rows)


def average_reps_per_trial(df: pd.DataFrame, activity: str) -> pd.DataFrame:
    df = df.copy()
    df["trial_or_rep"] = df["trial_or_rep"].astype(str).str.replace(r"_rep\d+$", "", regex=True)
    if "dj" in activity.lower():
        df["trial_or_rep"] = df["trial_or_rep"].str.replace(r"\d+$", "", regex=True)
    return (
        df.groupby(["condition", "subject", "data_id", "trial_or_rep"], as_index=False)
        .agg(
            n_reps=("asymmetry_index", "size"),
            asymmetry_index=("asymmetry_index", "mean"),
        )
    )


def auc_score(y_true, score):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_points(y_true, score):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    y_true, score = y_true[order], score[order]
    n_pos, n_neg = np.sum(y_true == 1), np.sum(y_true == 0)

    fpr, tpr = [0.0], [0.0]
    tp = fp = i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and score[j] == score[i]:
            j += 1
        tp += int(np.sum(y_true[i:j] == 1))
        fp += int(np.sum(y_true[i:j] == 0))
        tpr.append(tp / n_pos)
        fpr.append(fp / n_neg)
        i = j

    return np.asarray(fpr), np.asarray(tpr)


def confusion_counts(y_true, pred):
    y_true = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    return tn, fp, fn, tp


def optimal_roc_threshold_metrics(y_true, score):
    """Choose the ROC threshold that maximizes Youden's J = sensitivity + specificity - 1."""
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)

    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        raise ValueError("Optimal ROC threshold requires both positive and negative classes.")

    # With prediction rule score >= threshold, every distinct observed score is a ROC threshold.
    # Thresholds are checked from high to low; np.argmax therefore selects the highest threshold
    # if multiple thresholds have the same Youden's J.
    thresholds = np.sort(np.unique(score))[::-1]

    rows = []
    for threshold in thresholds:
        pred = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_counts(y_true, pred)

        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        accuracy = (tp + tn) / len(score)
        precision = tp / (tp + fp) if tp + fp else np.nan
        f1 = 2 * precision * sensitivity / (precision + sensitivity) if np.isfinite(precision) and (precision + sensitivity) else np.nan

        rows.append({
            "optimal_threshold": float(threshold),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "accuracy": accuracy,
            "balanced_accuracy": 0.5 * (sensitivity + specificity),
            "precision": precision,
            "f1": f1,
            "fpr": 1.0 - specificity,
            "tpr": sensitivity,
            "youden_j": sensitivity + specificity - 1.0,
        })

    best = rows[int(np.argmax([row["youden_j"] for row in rows]))]
    return best


def calc_auc_metrics(trial_df, reference_method="Mocap/Force Plates", si_threshold=1.10):
    """
    Evaluate every method at the SAME predefined SI threshold.

    Ground-truth labels are defined from the reference method at si_threshold.
    For non-reference methods only, also compute a method-specific ROC-optimal
    threshold using Youden's J.
    """
    wide = matched_wide(trial_df, ["condition", "subject", "trial_or_rep"])
    if reference_method not in wide.columns:
        raise ValueError(f"Reference method '{reference_method}' not found.")

    y_true = (wide[reference_method] >= si_threshold).astype(int)
    if y_true.nunique() < 2:
        raise ValueError("ROC AUC requires both symmetric and asymmetric reference trials.")

    auc_rows, threshold_rows, optimal_threshold_rows = [], [], []
    for method in wide.columns:
        score = wide[method]

        # Metrics at the user-specified SI threshold.
        pred = (score >= si_threshold).astype(int)
        tn, fp, fn, tp = confusion_counts(y_true, pred)

        auc_rows.append({
            "method": method,
            "reference_method": reference_method,
            "si_threshold": si_threshold,
            "n_trials": len(score),
            "n_symmetric": int((y_true == 0).sum()),
            "n_asymmetric": int((y_true == 1).sum()),
            "auc": auc_score(y_true, score),
        })
        threshold_rows.append({
            "method": method,
            "si_threshold": si_threshold,
            "n_trials": len(score),
            "n_symmetric": int((y_true == 0).sum()),
            "n_asymmetric": int((y_true == 1).sum()),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "accuracy": (tp + tn) / len(score),
            "fpr": fp / (fp + tn) if fp + tn else np.nan,
            "tpr": tp / (tp + fn) if tp + fn else np.nan,
        })

        # Determine a method-specific ROC-optimal threshold
        # for non-reference methods.
        if method != reference_method:
            best = optimal_roc_threshold_metrics(y_true, score)
            optimal_threshold_rows.append({
                "method": method,
                "reference_method": reference_method,
                "ground_truth_si_threshold": si_threshold,
                "n_trials": len(score),
                "n_symmetric": int((y_true == 0).sum()),
                "n_asymmetric": int((y_true == 1).sum()),
                "auc": auc_score(y_true, score),
                **best,
            })

    labeled_df = trial_df.merge(
        wide[reference_method].rename("reference_si").reset_index().assign(
            label=lambda x: (x["reference_si"] >= si_threshold).astype(int)
        ),
        on=["condition", "subject", "trial_or_rep"],
        validate="many_to_one",
    )
    return (
        pd.DataFrame(auc_rows),
        pd.DataFrame(threshold_rows),
        pd.DataFrame(optimal_threshold_rows),
        labeled_df,
    )


def plot_classified_curves(curve_paths, labeled_df, rep_df, out_path, side, activity, output_type, peak_col, peak_type, ylim=None, fontsize=16):
    methods = ["Mocap/Force Plates", "OpenCap", "DynamicsNet"]
    colors = ["gray", "#0072B2", "#B23537"]
    labels = (labeled_df.drop_duplicates(["condition", "subject", "trial_or_rep"])
              .set_index(["condition", "subject", "trial_or_rep"])["label"])
    grouped = {label: {method: [] for method in methods} for label in [0, 1]}
    grouped_peaks = {label: {method: [] for method in methods} for label in [0, 1]}
    grouped_vectors = {label: {method: [] for method in methods} for label in [0, 1]} if output_type == "grf" else None

    for condition, path in curve_paths.items():
        curves = load_peaks(path)
        vector_curves = load_peaks(path.replace("_curves_", "_vector_curves_")) if output_type == "grf" else None

        curve_subjects = set(curves)
        expected_subjects = set(
            rep_df.loc[
                (rep_df["condition"] == condition)
                & (rep_df["data_id"] == methods[0]),
                "subject",
            ]
        )
        if curve_subjects != expected_subjects:
            raise ValueError(
                f"Curve subjects do not match peak/SI subjects for {condition}. "
                f"Curve-only: {sorted(curve_subjects - expected_subjects, key=str)}; "
                f"peak/SI-only: {sorted(expected_subjects - curve_subjects, key=str)}"
            )

        for subj, by_method in curves.items():
            curve_rep_keys = set(by_method[methods[0]])
            if any(set(by_method[m]) != curve_rep_keys for m in methods[1:]):
                raise ValueError(f"Curve reps do not match across methods for {condition}, {subj}.")

            expected_rep_keys = set(
                rep_df.loc[
                    (rep_df["condition"] == condition)
                    & (rep_df["subject"] == subj)
                    & (rep_df["data_id"] == methods[0]),
                    "trial_or_rep",
                ]
            )
            if curve_rep_keys != expected_rep_keys:
                raise ValueError(
                    f"Curve reps do not match peak/SI reps for {condition}, {subj}. "
                    f"Curve-only: {sorted(curve_rep_keys - expected_rep_keys, key=str)}; "
                    f"peak/SI-only: {sorted(expected_rep_keys - curve_rep_keys, key=str)}"
                )

            for rep_key in sorted(curve_rep_keys, key=str):
                trial = re.sub(r"_rep\d+$", "", str(rep_key))
                if "dj" in activity.lower():
                    trial = re.sub(r"\d+$", "", trial)
                try:
                    label = int(labels.loc[(condition, subj, trial)])
                except KeyError as e:
                    raise ValueError(f"No SI classification found for {condition}, {subj}, {rep_key}.") from e
                for method in methods:
                    grouped[label][method].append(by_method[method][rep_key])
                    if grouped_vectors is not None:
                        grouped_vectors[label][method].append(vector_curves[subj][method][rep_key])
                    peak = rep_df.loc[(rep_df["condition"] == condition) & (rep_df["subject"] == subj)
                                      & (rep_df["data_id"] == method) & (rep_df["trial_or_rep"] == rep_key), peak_col]
                    grouped_peaks[label][method].append(float(peak.iloc[0]))

    error_tables = []
    for label, name in [(0, "symmetric"), (1, "asymmetric")]:
        if not grouped[label][methods[0]]:
            continue
        print(f"Curve sample size for {name} {side}: {len(grouped[label][methods[0]])}")
        plot_aggregate_curves(
            curves_by_method=grouped[label], data_ids=methods, colors=colors,
            outpath=out_path / f"curves_ground_truth_{name}_{side}.png",
            add_legend=False, ylim=ylim, fontsize=fontsize,
            figsize=(4,3), no_labels=True, y_bin_size=None)
        
        errors = calc_multi_method_errors_table(
            stance_data_dict=grouped[label],
            output_type=output_type,
            true_id="Mocap/Force Plates",
            pred_ids=["OpenCap", "DynamicsNet"],
            stance_vector_data_dict=grouped_vectors[label] if grouped_vectors is not None else None,
            peak_type=peak_type)

        # Use the exact input .npy peaks for peak error; curves are used for ROI error/plots.
        scale = 100 if output_type == "grf" else 1
        true_peaks = np.asarray(grouped_peaks[label][methods[0]])
        for method in methods[1:]:
            peak_err = np.abs(np.asarray(grouped_peaks[label][method]) - true_peaks) * scale
            errors.loc[errors["method"] == method, ["peak_mae", "peak_mae_std"]] = [np.mean(peak_err), np.std(peak_err)]
        errors.insert(0, "side", side)
        errors.insert(0, "classification", name)
        errors.rename(columns={"num_trials": "num_reps"}, inplace=True)
        error_tables.append(errors)

    return pd.concat(error_tables, ignore_index=True)


def format_curve_errors_for_csv(curve_errors_df, side_order=("left", "right"), num_decimals: int = 2):
    """Format curve errors with error type in rows and methods in columns."""
    df = curve_errors_df.copy()

    # Order groups as: symmetric left, symmetric right, asymmetric left, asymmetric right.
    class_order = {"symmetric": 0, "asymmetric": 1}
    side_order_map = {side: i for i, side in enumerate(side_order)}

    # Combine each MAE with its corresponding SD, e.g. "2.34 (0.56)".
    for mae_col in ["roi_mae", "peak_mae"]:
        std_col = f"{mae_col}_std"
        if mae_col not in df.columns or std_col not in df.columns:
            raise ValueError(f"Expected columns '{mae_col}' and '{std_col}' in curve error table.")

        df[mae_col] = [
            "" if pd.isna(mae) else (
                f"{mae:.{num_decimals}f}" if pd.isna(std) else f"{mae:.{num_decimals}f} ({std:.{num_decimals}f})"
            )
            for mae, std in zip(df[mae_col], df[std_col])
        ]

    # Reshape so error type is in rows and methods are columns.
    rows = []
    method_order = ["OpenCap", "DynamicsNet"]
    error_types = [("ROI", "roi_mae"), ("peak", "peak_mae")]

    for classification in ["symmetric", "asymmetric"]:
        for side in side_order:
            group = df[(df["classification"] == classification) & (df["side"] == side)]
            if group.empty:
                continue

            num_reps_values = group["num_reps"].dropna().unique()
            if len(num_reps_values) != 1:
                raise ValueError(
                    f"Expected one num_reps value for {classification} {side}; "
                    f"found {num_reps_values.tolist()}."
                )
            num_reps = int(num_reps_values[0])

            units_values = group["units"].dropna().unique() if "units" in group.columns else []
            units = units_values[0] if len(units_values) == 1 else ""

            for error_type, value_col in error_types:
                row = {
                    "classification": classification,
                    "side": side,
                    "num_reps": num_reps,
                    "error_type": error_type,
                }
                for method in method_order:
                    vals = group.loc[group["method"] == method, value_col]
                    if len(vals) != 1:
                        raise ValueError(
                            f"Expected exactly one {method} row for {classification} {side}; "
                            f"found {len(vals)}."
                        )
                    row[method] = vals.iloc[0]
                if "units" in df.columns:
                    row["units"] = units
                rows.append(row)

    out = pd.DataFrame(rows)
    out["_class_order"] = out["classification"].map(class_order)
    out["_side_order"] = out["side"].map(side_order_map)
    out["_error_order"] = out["error_type"].map({"ROI": 0, "peak": 1})
    out = (
        out.sort_values(["_class_order", "_side_order", "_error_order"], kind="stable")
           .drop(columns=["_class_order", "_side_order", "_error_order"])
           .reset_index(drop=True)
    )

    return out


def plot_aucroc(trial_df, outpath, reference_method, si_threshold, methods=("OpenCap", "DynamicsNet"), fontsize=24):
    wide = matched_wide(trial_df, ["condition", "subject", "trial_or_rep"])
    y_true = (wide[reference_method] >= si_threshold).astype(int)
    colors = {"OpenCap": "#0072B2", "DynamicsNet": "#B23537", "Mocap/Force Plates": "gray"}

    plt.figure(figsize=(6, 6))
    for method in methods:
        if method not in wide.columns:
            continue
        fpr, tpr = roc_points(y_true, wide[method])
        plt.step(fpr, tpr, where="post", linewidth=3, color=colors.get(method),
                label=f"{method} AUC = {auc_score(y_true, wide[method]):.3f}")
        plt.fill_between(fpr, tpr, step="post", alpha=0.15, color=colors.get(method))  # shade under the curves
        # Mark performance at the method-specific ROC-optimal threshold.
        best = optimal_roc_threshold_metrics(y_true, wide[method])
        plt.scatter(best["fpr"], best["tpr"], s=200, color=colors.get(method), edgecolor="black", zorder=5)

    plt.plot([0, 1], [0, 1], "--", linewidth=2, color="black")
    plt.xlabel("false positive rate", fontsize=fontsize)
    plt.ylabel("true positive rate", fontsize=fontsize)
    plt.tick_params(axis="both", which="major", labelsize=fontsize)
    plt.xlim([-0.03, 1.0])
    plt.ylim([0.0, 1.01])
    ticks = np.arange(0, 1.01, 0.2)
    x_tick_labels = ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]
    y_tick_labels = ["0.0",    "0.2", "0.4", "0.6", "0.8", "1.0"]
    plt.xticks(ticks, x_tick_labels)
    plt.yticks(ticks, y_tick_labels)
    #plt.legend(fontsize=max(8, fontsize * 0.65))
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_asymmetry_histograms(df, outpath, bins=20, fontsize=25, xlim=None, ylim=None):
    plot_configs = {
        "all": ["Mocap/Force Plates", "OpenCap", "DynamicsNet"],
        "mocap_dynamicsnet": ["Mocap/Force Plates", "DynamicsNet"],
        "mocap_opencap": ["Mocap/Force Plates", "OpenCap"],
    }

    colors = {
        "Mocap/Force Plates": "gray",
        "OpenCap": "#0072B2",
        "DynamicsNet": "#B23537",
    }

    vals_all = df["asymmetry_index"].dropna().to_numpy()
    if len(vals_all) == 0:
        return

    if xlim is None:
        max_dev = np.max(np.abs(vals_all - 1.0))
        xlim = [1.0 - max_dev, 1.0 + max_dev]

    bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)
    outpath = Path(outpath)

    for suffix, methods in plot_configs.items():
        plt.figure(figsize=(8, 6))
        for method in methods:
            vals = df.loc[df["data_id"] == method, "asymmetry_index"].dropna()
            if vals.empty:
                continue
            plt.hist(
                vals, bins=bin_edges, color=colors.get(method), alpha=0.45,
                label=method, edgecolor="black",
            )

        plt.axvline(1.0, linestyle="--", linewidth=2, color="black")
        plt.xlim(xlim)
        if ylim is not None:
            plt.ylim(ylim)
        plt.xlabel("symmetry index", fontsize=fontsize)
        plt.ylabel("number of trials", fontsize=fontsize)
        plt.tick_params(axis="both", which="major", labelsize=fontsize)
        plt.tight_layout()

        save_path = outpath.with_name(f"{outpath.stem}_{suffix}{outpath.suffix}")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved histogram: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activity", type=str, help="Base activity type (e.g., squats, DJ, etc.)")
    parser.add_argument("--involved-peaks", required=True, help="Asymmetric-condition involved peaks (i.e., foot with less force under) .npy.")
    parser.add_argument("--uninvolved-peaks", required=True, help="Asymmetric-condition uninvolved peaks .npy.")
    parser.add_argument("--natural-involved-peaks", help="Natural-condition involved peaks .npy; required for AUC.")
    parser.add_argument("--natural-uninvolved-peaks", help="Natural-condition uninvolved peaks .npy; required for AUC.")
    parser.add_argument("--peak-type", choices=["early", "late", "overall"], default="overall")

    parser.add_argument("--out-path", required=True, help="Path to save all output CSV and plots to")

    parser.add_argument("--reference-method", default="Mocap/Force Plates")
    parser.add_argument("--si-threshold", type=float, default=1.10)
    parser.add_argument("--roc-methods", nargs="+", default=["OpenCap", "DynamicsNet"])

    parser.add_argument("--hist-bins", type=int, default=30)
    parser.add_argument("--hist-xlim", type=float, nargs=2, default=None)
    parser.add_argument("--hist-ylim", type=float, nargs=2, default=None)
    parser.add_argument("--involved-label", default="left")
    parser.add_argument("--uninvolved-label", default="right")
    parser.add_argument("--curve-ylim", type=float, nargs=2, default=None, help="Curve limits, top bottom order.")

    args = parser.parse_args()
    # Checks:
    if bool(args.natural_involved_peaks) != bool(args.natural_uninvolved_peaks):
        parser.error("Provide both --natural-involved-peaks and --natural-uninvolved-peaks, or neither.")
    if not all (f"_{args.peak_type}_" in pk_path for pk_path in [args.involved_peaks, args.uninvolved_peaks, args.natural_involved_peaks, args.natural_uninvolved_peaks] if pk_path is not None):
        parser.error(f"--peak-type {args.peak_type} not in all input peak paths.") 
    return args


def main():
    args = parse_args()

    peak_paths = [
        args.involved_peaks,
        args.uninvolved_peaks,
        args.natural_involved_peaks,
        args.natural_uninvolved_peaks,
    ]
    output_types = {infer_output_type(path) for path in peak_paths if path}
    if len(output_types) != 1:
        raise ValueError(f"Peak files have inconsistent output types: {output_types}")
    output_type = output_types.pop()
    print(f"Inferred output type: {output_type}")

    df = peaks_to_asymmetry_df(
        load_peaks(args.involved_peaks),
        load_peaks(args.uninvolved_peaks),
        args.involved_label,
        args.uninvolved_label,
    )

    out_path = Path(os.path.join(args.out_path, args.activity))
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / "out.csv", index=False)

    summary_df = summarize(df)
    summary_df.to_csv(out_path / "summary.csv", index=False)
    print("\nSummary:")
    print(summary_df)

    si_mae_df = calc_si_mae(df, args.reference_method)
    si_mae_df.to_csv(out_path / "si_mae_df.csv", index=False)
    print("\nSI MAE relative to reference:")
    print(si_mae_df)

    plot_asymmetry_histograms(
        df, out_path / "hist_asymmetric.png", bins=args.hist_bins,
        xlim=args.hist_xlim, ylim=args.hist_ylim)

    if args.natural_involved_peaks:
        natural_df = peaks_to_asymmetry_df(
            load_peaks(args.natural_involved_peaks),
            load_peaks(args.natural_uninvolved_peaks),
            args.involved_label,
            args.uninvolved_label,
        )
        matched_wide(natural_df)  # also confirms exact rep matching across methods

        plot_asymmetry_histograms(
        natural_df, out_path / "hist_natural.png", bins=args.hist_bins,
        xlim=args.hist_xlim, ylim=args.hist_ylim)

        rep_df = pd.concat([
            natural_df.assign(condition="natural"),
            df.assign(condition="asymmetric"),
        ], ignore_index=True)
        trial_df = average_reps_per_trial(rep_df, args.activity)
        auc_df, threshold_df, optimal_threshold_df, labeled_df = calc_auc_metrics(
            trial_df, args.reference_method, args.si_threshold
        )

        outputs = {
            "combined_symmetry_index_rep_level.csv": rep_df,
            "combined_symmetry_index_trial_averaged.csv": trial_df,
            "labeled_trial_level_data.csv": labeled_df,
            "summary_by_condition.csv": trial_df.groupby(["condition", "data_id"], as_index=False).agg(
                n_trials=("asymmetry_index", "count"),
                total_reps=("n_reps", "sum"),
                mean_reps_per_trial=("n_reps", "mean"),
                mean_si=("asymmetry_index", "mean"),
                std_si=("asymmetry_index", lambda x: x.std(ddof=0)),
                median_si=("asymmetry_index", "median"),
            ),
            "auc_df.csv": auc_df,
            "threshold_metrics_shared_si_df.csv": threshold_df,
            "optimal_threshold_metrics_df.csv": optimal_threshold_df,
        }
        for name, table in outputs.items():
            table.to_csv(out_path / name, index=False)

        plot_aucroc(trial_df, out_path / "aucroc_opencap_dynamicsnet.png",
                args.reference_method, args.si_threshold, args.roc_methods)
        print("\nAUC by method:")
        print(auc_df)
        print(f"\nThreshold metrics by method (shared SI threshold = {args.si_threshold:.3f}):")
        print(threshold_df)
        print("\nROC-optimal threshold metrics for non-reference methods (max Youden's J):")
        print(optimal_threshold_df)

        # Plot stance curves and calc errors for ground-truth symmetric and asymmetric trials
        involved_curves_path = args.involved_peaks.replace(f"peaks_{args.peak_type}", "curves")
        uninvolved_curves_path = args.uninvolved_peaks.replace(f"peaks_{args.peak_type}", "curves")
        natural_involved_curves_path = args.natural_involved_peaks.replace(f"peaks_{args.peak_type}", "curves")
        natural_uninvolved_curves_path = args.natural_uninvolved_peaks.replace(f"peaks_{args.peak_type}", "curves")

        for path in [involved_curves_path, uninvolved_curves_path, natural_involved_curves_path, natural_uninvolved_curves_path]:
            if not os.path.exists(path): raise FileNotFoundError(f"Curve file not found: {path}")
        
        curve_error_tables = []
        for side, asym_curves, natural_curves, peak_col in [
            (args.involved_label, involved_curves_path, natural_involved_curves_path, "involved_peak"),
            (args.uninvolved_label, uninvolved_curves_path, natural_uninvolved_curves_path, "uninvolved_peak")]:

            curve_error_tables.append(plot_classified_curves({"asymmetric": asym_curves, "natural": natural_curves},
                labeled_df, rep_df, out_path, side=side, activity=args.activity, output_type=output_type,
                peak_col=peak_col, ylim=args.curve_ylim, peak_type=args.peak_type))
        curve_errors_df = pd.concat(curve_error_tables, ignore_index=True)
        curve_errors_csv_df = format_curve_errors_for_csv(curve_errors_df, side_order=("left", "right"), num_decimals=1 if output_type == "grf" else 2)
        curve_errors_csv_df.to_csv(out_path / "curve_errors_by_ground_truth_class.csv", index=False)
        print("\nCurve errors:")
        print(curve_errors_csv_df)

        
    print(f"\nSaved outputs to: {out_path}")


if __name__ == "__main__":
    main()
