# Generate changes in peak loading for modification compared to natural between OpenCap, DynamicsNet, and Mocap/Force Plates
import os
import numpy as np
from typing import Dict
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import argparse
import pandas as pd

plt.rcParams.update({"font.size": 18})

parser = argparse.ArgumentParser(description="Make OpenCap peak loading changes bar graph")
parser.add_argument("--model-wandb-id", type=str, required=True, help="Model directory name.")
parser.add_argument("--input-type", choices=["two-video", "mocap"], default="two-video")
parser.add_argument("--basedir", type=str, required=True)
parser.add_argument("--peaks-dir", type=str, default=None, help="Directory containing input peak NPY files; defaults to intermediates/ under --basedir.")
parser.add_argument("--outdir", type=str, default=None, help="Output directory; defaults to outputs/ under --basedir.")
parser.add_argument("--marker-style", choices=["diff", "same"], default="same")
parser.add_argument("--connect-markers", action="store_true", help="Whether to connect subject markers or not.")

parser.add_argument("--activity", type=str, help="Identifying string of activity type that is the 'baseline' type")
parser.add_argument("--activity-mod", type=str, help="Identifying string of activity type that is the 'modified' type")
parser.add_argument("--output-type", type=str, default="grf")
parser.add_argument("--foot", type=str, choices=["right", "left"], default="left", help="Which foot to plot results for. Note: OpenCap validation paper only analyzed left foot stance phases.")
parser.add_argument("--outputs-ref-frame", choices=["root", "world"], default="world")
parser.add_argument("--peak-type", choices=["early", "late", "overall"], default="early", help="During which phase of ROI to take the peak at.")

args = parser.parse_args()
model_wandb_id = args.model_wandb_id
input_type = args.input_type
basedir = args.basedir
marker_style = args.marker_style
connect_markers = args.connect_markers

activity = args.activity
activity_mod = args.activity_mod
output_type = args.output_type
foot = args.foot
outputs_ref_frame = args.outputs_ref_frame
peak_type = args.peak_type


bar_colors = ["gray", "#0072B2", "#B23537"]  # true, sim, pred

peaks_dir = args.peaks_dir or os.path.join(basedir, "intermediates", model_wandb_id, input_type)
outdir = args.outdir or os.path.join(basedir, "outputs", model_wandb_id, input_type)
os.makedirs(outdir, exist_ok=True)
natural_peakspath = os.path.join(peaks_dir, f"opencap_{activity}_osim_aggregate_{output_type}_{foot}_peaks_{peak_type}_{outputs_ref_frame}.npy")
mod_peakspath = os.path.join(peaks_dir, f"opencap_{activity_mod}_osim_aggregate_{output_type}_{foot}_peaks_{peak_type}_{outputs_ref_frame}.npy")

natural_peaks_dict = np.load(natural_peakspath, allow_pickle=True).item()
mod_peaks_dict = np.load(mod_peakspath, allow_pickle=True).item()

# Validate matching sample.
assert set(natural_peaks_dict) == set(mod_peaks_dict), \
    f"Natural/mod subjects do not match: {set(natural_peaks_dict) ^ set(mod_peaks_dict)}"

for subj in natural_peaks_dict:
    assert set(natural_peaks_dict[subj]) == set(mod_peaks_dict[subj]), \
        f"Natural/mod modalities do not match for {subj}"

    for data_id in natural_peaks_dict[subj]:
        assert len(natural_peaks_dict[subj][data_id]) > 0, \
            f"No natural trials for {subj}, {data_id}"
        assert len(mod_peaks_dict[subj][data_id]) > 0, \
            f"No modified trials for {subj}, {data_id}"

print(f"Validated sample: {len(natural_peaks_dict)} subjects")

subj_p_changes_dict: Dict[str, Dict[str, float]] = {subj: {} for subj in natural_peaks_dict.keys()}

for subj in natural_peaks_dict.keys():
    for data_id in natural_peaks_dict[subj].keys():
        # Get average natural peaks
        avg_nat_peak = np.mean([val for _, val in natural_peaks_dict[subj][data_id].items()])
        # Get average mod peak changes
        avg_mod_peak_change = []
        for trial, mod_peak in mod_peaks_dict[subj][data_id].items():
            pchange = ((mod_peak-avg_nat_peak) / avg_nat_peak) * 100
            avg_mod_peak_change.append(pchange)
        avg_mod_peak_change = np.mean(avg_mod_peak_change)
        subj_p_changes_dict[subj][data_id] = avg_mod_peak_change

#print(subj_p_changes_dict)

# === Prepare data for plotting ===
modalities = ["Mocap/Force Plates", "OpenCap", "DynamicsNet"]
subjects = list(subj_p_changes_dict.keys())
data = np.array([[subj_p_changes_dict[s][m] for m in modalities] for s in subjects])
assert data.shape == (len(subjects), len(modalities))
assert np.isfinite(data).all(), "Non-finite subject-level percent changes found."

means = np.nanmean(data, axis=0)  # over all subjs, per modality
stds = np.nanstd(data, axis=0)
print(f"{means=}")
print(f"{stds=}")

# === Save bar chart summary ===
summary_df = pd.DataFrame({"modality": modalities, "mean": means, "std": stds})

summary_outpath = os.path.join(outdir, f"osim_peak_{activity}_{output_type}_{foot}_{peak_type}peak_changes_bargraph_summary.csv")

summary_df.to_csv(summary_outpath, index=False)
print(f"Saved summary to: {summary_outpath}")

# === Plot ===
fig, ax = plt.subplots(figsize=(4, 6))
x = np.arange(len(modalities))

# Bars: mean ± SD
ax.bar(x, means, yerr=stds, capsize=6, color=bar_colors, alpha=0.75, error_kw=dict(lw=2.0, capthick=2.0))
ax.set_ylim(-89, 2)
ax.yaxis.set_major_locator(MultipleLocator(20))
marker_styles = ['o', 's', 'D', '^', 'v', '<', '>', 'p', 'h', 'X', '*', 'P']
markers = marker_styles * ((len(subjects) // len(marker_styles)) + 1)
for subj_idx, subj in enumerate(subjects):
    if marker_style == "same":
        marker = 'o'
    elif marker_style == "diff":
        marker = markers[subj_idx]
    
    if connect_markers:
        ax.plot(x, data[subj_idx, :],
            color="k",
            alpha=0.25,
            linewidth=1.0,
            zorder=2)
    
    ax.scatter(
        x,
        data[subj_idx, :],
        facecolors="none",
        edgecolors="k",
        alpha=0.60,
        marker=marker,
        s=75,
        linewidths=1.2,
        zorder=3)

# Formatting
ax.axhline(0, color="k", linestyle="--", linewidth=1)
ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
if output_type == "grf":
    metric_name = f"{foot} foot peak GRF"
elif output_type == "kam":
    metric_name = "early-stance peak KAM"
else: metric_name = output_type
#ax.set_ylabel(f"change in {metric_name} (%)")
ax.grid(axis="y", linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(outdir, f"osim_peak_{activity}_{output_type}_{foot}_{peak_type}peak_changes_bargraph_marker{marker_style}{'_connected' if connect_markers else ''}.png"))
