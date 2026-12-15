from __future__ import division, print_function
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, MultipleLocator
from scipy.stats import spearmanr, pearsonr, kendalltau
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt
from typing import Dict, Any, List, Optional, Callable, Tuple
from numpy import ndarray
import os
import re
import csv
import sys

from dotenv import load_dotenv
load_dotenv()

from data.helpers import *
# # # Helper functions for evals and making paper results figures # # #

UNITS = {"grf": "BW", "cop": "cm", "kam": "%BW*Ht"}

# Shared OpenCap settings and info
OPENCAP_FILTER_PREDS_CUTOFFS = {"squats": 4, "STS": 4, "walking": 6, "DJ": 30}  # reported in OpenCap paper

OPENCAP_SKIP_TRIALS = {
    "subject4": {"DJAsym1"},
    "subject5": {"DJ1"},
}

OPENCAP_SUBJECT_DEMO_INFO = {
    "opencap_subject10": {"mass": 60.0000, "height": 1.6000},
    "opencap_subject11": {"mass": 92.9000, "height": 1.8400},
    "opencap_subject2": {"mass": 78.2000, "height": 1.9600},
    "opencap_subject3": {"mass": 63.5000, "height": 1.6900},
    "opencap_subject4": {"mass": 62.6000, "height": 1.6800},
    "opencap_subject5": {"mass": 79.4000, "height": 1.8500},
    "opencap_subject6": {"mass": 59.0000, "height": 1.6500},
    "opencap_subject7": {"mass": 61.2000, "height": 1.6800},
    "opencap_subject8": {"mass": 59.4000, "height": 1.6400},
    "opencap_subject9": {"mass": 75.7000, "height": 1.8500},
}

RESULTS_SUMMARY_KEY_MAP = {
    "coord0": "average for coord 0",
    "coord1": "average for coord 1",
    "coord2": "average for coord 2",
    "avg_mag": "average magnitude over both feet",
    "avg_l2": "average L2 error over both feet"
}


def write_to_log(log, message):
    log.write(message)
    log.flush()
    

def calc_copnet_vel(copnet_xz, fs: int = 100):
    disp = np.linalg.norm(np.diff(copnet_xz, axis=0), axis=1)
    vel = np.sum(disp) / (copnet_xz.shape[0] / fs)
    return vel


def get_stance_ixs(mask: np.ndarray, min_len: int = 2, select: str = "longest"):
    """
    Return start and end indices for one stance/contact phase.

    Args:
        mask: Boolean mask. With this implementation, this is expected to be
              no-contact mask if you are using the original edge logic.
        min_len: Minimum number of frames in a valid run.
        select: Which valid run to return:
                - "longest": longest valid run
                - "first": first valid run
    """
    mask = np.asarray(mask, dtype=bool)

    # Find boundaries between True/False
    edges = np.diff(np.concatenate(([1], mask.view(np.int8), [1])))
    starts = np.where(edges == -1)[0]
    ends = np.where(edges == 1)[0]

    runs = [(s, e - 1) for s, e in zip(starts, ends) if e - s >= min_len]

    if len(runs) == 0:
        raise ValueError("No valid stance/contact phase found.")

    if select == "longest":
        start, end = max(runs, key=lambda x: x[1] - x[0])
    elif select == "first":
        start, end = runs[0]
    else:
        raise ValueError(f"Unknown select option: {select}. Use 'longest' or 'first'.")

    return start, end


def check_ik_units(ik_stance_data: pd.DataFrame, in_degrees: bool, og_coord_names):
    if in_degrees:
        for col in og_coord_names:
            if col not in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]:
                ik_stance_data[col] = np.radians(ik_stance_data[col])


def align_grf_cop_to_ik_time(subj, trial_name, df, data_keys, data_id,
    start_stance_time, end_stance_time, ik_stance_data):
    """
    For KAM calculation, align GRF and CoP to IK timestamps over the shared
    stance window. This ensures GRF(t), CoP(t), and knee_center(t) are evaluated
    at the same time points.
    """
    time_key = data_keys[data_id]["time"]
    grf_keys = data_keys[data_id]["grf_keys"]
    cop_keys = data_keys[data_id]["cop_keys"]

    data_time = df[time_key].to_numpy(dtype=float)
    ik_time = ik_stance_data["time"].to_numpy(dtype=float)

    # Shared time window, clipped to stance.
    start = max(start_stance_time, data_time[0], ik_time[0])
    end = min(end_stance_time, data_time[-1], ik_time[-1])

    if end <= start:
        raise ValueError(
            f"No overlapping KAM time window for {subj} {trial_name} {data_id}: "
            f"data=[{data_time[0]}, {data_time[-1]}], "
            f"ik=[{ik_time[0]}, {ik_time[-1]}], "
            f"stance=[{start_stance_time}, {end_stance_time}]"
        )

    # Use IK time as the common timebase because knee centers are computed from IK.
    ik_stance_data = ik_stance_data.loc[(ik_stance_data["time"] >= start) & (ik_stance_data["time"] <= end)].copy()

    common_time = ik_stance_data["time"].to_numpy(dtype=float)

    if len(common_time) < 2:
        raise ValueError(
            f"Too few IK samples for KAM alignment in {subj} {trial_name} {data_id}: "
            f"N={len(common_time)}"
        )

    # Interpolate GRF and CoP to IK timestamps.
    grf_interp = interp1d(
        data_time,
        df[grf_keys].to_numpy(dtype=float),
        axis=0,
        bounds_error=True,
    )

    cop_interp = interp1d(
        data_time,
        df[cop_keys].to_numpy(dtype=float),
        axis=0,
        bounds_error=True,
    )

    grf_stance_data = grf_interp(common_time)
    cop_stance_data = cop_interp(common_time)

    return grf_stance_data, cop_stance_data, ik_stance_data


def compute_knee_joint_center_location(state_osim, osim_model, ik_coords_to_system_order, ik_stance_data, osim_joint_names, osim_joint_set, side: str):
    assert side in ["l", "r"], f"Invalid side {side}"

    knee_joint_center_locs = np.zeros((ik_stance_data.shape[0], 3))
    knee_joint = None
    for osim_joint_name in osim_joint_names:
        if f"knee_{side}" in osim_joint_name.lower():
            knee_joint = osim_joint_set.get(osim_joint_name)
            break
    if knee_joint is None:
        raise ValueError(f"Could not find {side} knee joint in OpenSim model.")  

    for i, t in enumerate(ik_stance_data["time"].values):
        pos_all = ik_stance_data.iloc[i, 1:].to_numpy()  # exclude time column
        update_osim_state(state_osim, osim_model, t, pos_all, np.zeros_like(pos_all), ik_coords_to_system_order)
        knee_joint_center_locs[i, :] = np.array([knee_joint.getChildFrame().getPositionInGround(state_osim).get(k) for k in range(3)])

    return knee_joint_center_locs


def compute_kam(cop_stance_data: ndarray, grf_stance_data: ndarray, knee_joint_center_locs: ndarray):
    cop_stance_data = np.column_stack((cop_stance_data[:, 0], np.zeros(len(cop_stance_data)), cop_stance_data[:, -1]))  # try adding column of 0s for y coord
    lever = cop_stance_data - knee_joint_center_locs
    knee_moments = np.cross(lever, grf_stance_data)
    kam = knee_moments[:, 0].reshape(-1,1)  # the x component for abd/add moment
    return kam


# For Grand Challenge data
gc_colors = {
    "bouncy": "#CC79A7",
    "bouncy_mid": "#DCA6C4",
    "bouncy_light": "#EDD2E1",

    "crouch": "#D55E00",
    "crouch_mid": "#E4965A",
    "crouch_light": "#F2CFB5",

    "mtpgait": "#E69F00",
    "mtpgait_mid": "#EEBE53",
    "mtpgait_light": "#F6DDA6",

    "medialthrust": "#009E73",
    "medialthrust_mid": "#52BEA0",
    "medialthrust_light": "#A5DDCD",

    "smooth": "#0072B2",
    "smooth_mid": "#56A2CC",
    "smooth_light": "#ADD1E6",

    "trunksway": "#332288",
    "trunksway_mid": "#786EB0",
    "trunksway_light": "#BEB9D9",

    "ngait": "black",
    "ngait_mid": "grey"
}

def get_shared_gait_type(activity: str) -> str:
    if "ngait" in activity: return "ngait"
    elif "bouncy" in activity: return "bouncy"
    elif "crouch" in activity: return "crouch"
    elif "thrust" in activity: return "medialthrust"
    elif "mtpgait" in activity: return "mtpgait"
    elif "smooth" in activity: return "smooth"
    elif "trunksway" in activity: return "trunksway"
    return activity

GC_SUBJ_INFO_LOOKUP = {"Fregly2012_3GC": {"side": "left", "natural": "ngait_og", "gait_mods": ["bouncy", "crouch_og", "medialthrust", "mtpgait", "smooth_og", "trunksway"]},
                            "Fregly2012_4GC": {"side": "right", "natural": "ngait_og", "gait_mods": ["bouncy", "medthrust", "mildcrouch", "mtpgait"]},
                            "Fregly2012_6GC": {"side": "right", "natural": "ngait_og", "gait_mods": ["bouncy", "crouch_og", "mtpgait", "smooth"]}}
    

# Hyperellipsoid function from Santos et al., 2017 (https://peerj.com/articles/3626)
"""Prediction hyperellipsoid for multivariate data."""
import numpy as np

__author__ = 'Marcos Duarte, https://github.com/demotu/BMC'
__version__ = "1.0.3"
__license__ = "MIT"


def hyperellipsoid(P, y=None, z=None, pvalue=.95, units=None, show=True, ax=None):
    """
    Prediction hyperellipsoid for multivariate data.

    The hyperellipsoid is a prediction interval for a sample of a multivariate
    random variable and is such that there is pvalue*100% of probability that a
    new observation will be contained inside the hyperellipsoid [1]_.  
    The hyperellipsoid is also a tolerance region such that the average or
    expected value of the proportion of the population contained in this region
    is exactly pvalue*100% (called Type 2 tolerance region by Chew (1966) [1]_).

    The directions and lengths of the semi-axes are found, respectively, as the
    eigenvectors and eigenvalues of the covariance matrix of the data using
    the concept of principal components analysis (PCA) [2]_ or singular value
    decomposition (SVD) [3]_ and the length of the semi-axes are adjusted to
    account for the necessary prediction probability.

    The volume of the hyperellipsoid is calculated with the same equation for
    the volume of a n-dimensional ball [4]_ with the radius replaced by the
    semi-axes of the hyperellipsoid.

    This function calculates the prediction hyperellipsoid for the data,
    which is considered a (finite) sample of a multivariate random variable
    with normal distribution (i.e., the F distribution is used and not
    the approximation by the chi-square distribution).

    Parameters
    ----------
    P : 1-D or 2-D array_like
        For a 1-D array, P is the abscissa values of the [x,y] or [x,y,z] data.
        For a 2-D array, P is the joined values of the multivariate data.
        The shape of the 2-D array should be (n, p) where n is the number of
        observations (rows) and p the number of dimensions (columns).
    y : 1-D array_like, optional (default = None)
        Ordinate values of the [x, y] or [x, y, z] data.
    z : 1-D array_like, optional (default = None)
        Ordinate values of the [x, y] or [x, y, z] data.
    pvalue : float, optional (default = .95)
        Desired prediction probability of the hyperellipsoid.
    units : str, optional (default = None)
        Units of the input data.
    show : bool, optional (default = True)
        True (1) plots data in a matplotlib figure, False (0) to not plot.
        Only the results for p=2 (ellipse) or p=3 (ellipsoid) will be plotted.
    ax : a matplotlib.axes.Axes instance (default = None)

    Returns
    -------
    hypervolume : float
        Hypervolume (e.g., area of the ellipse or volume of the ellipsoid).
    axes : 1-D array
        Lengths of the semi-axes hyperellipsoid (largest first).
    angles : 1-D array
        Angles of the semi-axes hyperellipsoid (only for 2D or 3D data).
        For the ellipsoid (3D data), the angles are the Euler angles
        calculated in the XYZ sequence.
    center : 1-D array
        Centroid of the hyperellipsoid.
    rotation : 2-D array
        Rotation matrix for hyperellipsoid semi-axes (only for 2D or 3D data).

    References
    ----------
    .. [1] http://www.jstor.org/stable/2282774
    .. [2] http://en.wikipedia.org/wiki/Principal_component_analysis
    .. [3] http://en.wikipedia.org/wiki/Singular_value_decomposition
    .. [4] http://en.wikipedia.org/wiki/Volume_of_an_n-ball

    Examples
    --------
    >>> from hyperellipsoid import hyperellipsoid
    >>> y = np.cumsum(np.random.randn(3000)) / 50
    >>> x = np.cumsum(np.random.randn(3000)) / 100
    >>> area, axes, angles, center, R = hyperellipsoid(x, y, units='cm')
    >>> print('Area =', area)
    >>> print('Semi-axes =', axes)
    >>> print('Angles =', angles)
    >>> print('Center =', center)
    >>> print('Rotation matrix =\n', R)

    >>> P = np.random.randn(1000, 3)
    >>> P[:, 2] = P[:, 2] + P[:, 1]*.5
    >>> P[:, 1] = P[:, 1] + P[:, 0]*.5
    >>> volume, axes, angles, center, R = hyperellipsoid(P, units='cm')
    """

    from scipy.stats import f as F
    from scipy.special import gamma

    P = np.array(P, ndmin=2, dtype=float)
    if P.shape[0] == 1:
        P = P.T
    if y is not None:
        y = np.array(y, copy=False, ndmin=2, dtype=float)
        if y.shape[0] == 1:
            y = y.T
        P = np.concatenate((P, y), axis=1)
    if z is not None:
        z = np.array(z, copy=False, ndmin=2, dtype=float)
        if z.shape[0] == 1:
            z = z.T
        P = np.concatenate((P, z), axis=1)
    # covariance matrix
    cov = np.cov(P, rowvar=0)
    # singular value decomposition
    U, s, Vt = np.linalg.svd(cov)
    p, n = s.size, P.shape[0]
    # F percent point function
    fppf = F.ppf(pvalue, p, n-p)*(n-1)*p*(n+1)/n/(n-p)
    # semi-axes (largest first)
    saxes = np.sqrt(s*fppf)
    hypervolume = np.pi**(p/2)/gamma(p/2+1)*np.prod(saxes)
    # rotation matrix
    if p == 2 or p == 3:
        R = Vt
        if s.size == 2:
            angles = np.array([np.rad2deg(np.arctan2(R[1, 0], R[0, 0])),
                               90-np.rad2deg(np.arctan2(R[1, 0], -R[0, 0]))])
        else:
            angles = rotXYZ(R, unit='deg')
        # centroid of the hyperellipsoid
        center = np.mean(P, axis=0)
    else:
        R, angles = None, None

    if show and (p == 2 or p == 3):
        _plot(P, hypervolume, saxes, center, R, pvalue, units, ax)

    return hypervolume, saxes, angles, center, R


def _plot(P, hypervolume, saxes, center, R, pvalue, units, ax):
    """Plot results of the hyperellipsoid function, see its help."""

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is not available.')
    else:
        # code based on https://github.com/minillinim/ellipsoid:
        # parametric equations
        u = np.linspace(0, 2*np.pi, 100)
        if saxes.size == 2:
            x = saxes[0]*np.cos(u)
            y = saxes[1]*np.sin(u)
            # rotate data
            for i in range(len(x)):
                [x[i], y[i]] = np.dot([x[i], y[i]], R) + center
        else:
            v = np.linspace(0, np.pi, 100)
            x = saxes[0]*np.outer(np.cos(u), np.sin(v))
            y = saxes[1]*np.outer(np.sin(u), np.sin(v))
            z = saxes[2]*np.outer(np.ones_like(u), np.cos(v))
            # rotate data
            for i in range(len(x)):
                for j in range(len(x)):
                    [x[i,j],y[i,j],z[i,j]] = np.dot([x[i,j],y[i,j],z[i,j]], R) + center

        if saxes.size == 2:
            if ax is None:
                fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            # plot raw data
            ax.plot(P[:, 0], P[:, 1], '.-', color=[0, 0, 1, .5])
            # plot ellipse
            ax.plot(x, y, color=[0, 1, 0, 1], linewidth=2)
            # plot axes
            for i in range(saxes.size):
                # rotate axes
                a = np.dot(np.diag(saxes)[i], R).reshape(2, 1)
                # points for the axes extremities
                a = np.dot(a, np.array([-1, 1], ndmin=2))+center.reshape(2, 1)
                ax.plot(a[0], a[1], color=[1, 0, 0, .6], linewidth=2)
                ax.text(a[0, 1], a[1, 1], '%d' % (i + 1),
                        fontsize=20, color='r')
            plt.axis('equal')
            plt.grid()
            title = r'Prediction ellipse (p=%4.2f): Area=' % pvalue
            if units is not None:
                units2 = ' [%s]' % units
                units = units + r'$^2$'
                title = title + r'%.2f %s' % (hypervolume, units)
            else:
                units2 = ''
                title = title + r'%.2f' % hypervolume
        else:
            from mpl_toolkits.mplot3d import Axes3D
            if ax is None:
                fig = plt.figure(figsize=(7, 7))
                ax = fig.add_axes([0, 0, 1, 1], projection='3d')
            ax.view_init(20, 30)
            # plot raw data
            ax.plot(P[:, 0], P[:, 1], P[:, 2], '.-', color=[0, 0, 1, .4])
            # plot ellipsoid
            ax.plot_surface(x, y, z, rstride=5, cstride=5, color=[0, 1, 0, .1],
                            linewidth=1, edgecolor=[.1, .9, .1, .4])
            # ax.plot_wireframe(x, y, z, color=[0, 1, 0, .5], linewidth=1)
            #                  rstride=3, cstride=3, edgecolor=[0, 1, 0, .5])
            # plot axes
            for i in range(saxes.size):
                # rotate axes
                a = np.dot(np.diag(saxes)[i], R).reshape(3, 1)
                # points for the axes extremities
                a = np.dot(a, np.array([-1, 1], ndmin=2))+center.reshape(3, 1)
                ax.plot(a[0], a[1], a[2], color=[1, 0, 0, .6], linewidth=2)
                ax.text(a[0, 1], a[1, 1], a[2, 1], '%d' % (i+1),
                        fontsize=20, color='r')
            lims = [np.min([P.min(), x.min(), y.min(), z.min()]),
                    np.max([P.max(), x.max(), y.max(), z.max()])]
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_zlim(lims)
            title = r'Prediction ellipsoid (p=%4.2f): Volume=' % pvalue
            if units is not None:
                units2 = ' [%s]' % units
                units = units + r'$^3$'
                title = title + r'%.2f %s' % (hypervolume, units)
            else:
                units2 = ''
                title = title + r'%.2f' % hypervolume
            ax.set_zlabel('Z' + units2, fontsize=18)

        ax.set_xlabel('X' + units2, fontsize=18)
        ax.set_ylabel('Y' + units2, fontsize=18)
        plt.title(title)
        plt.show()

        return ax


def rotXYZ(R, unit='deg'):
    """ Compute Euler angles from matrix R using XYZ sequence."""

    angles = np.zeros(3)
    angles[0] = np.arctan2(R[2, 1], R[2, 2])
    angles[1] = np.arctan2(-R[2, 0], np.sqrt(R[0, 0]**2 + R[1, 0]**2))
    angles[2] = np.arctan2(R[1, 0], R[0, 0])

    if unit[:3].lower() == 'deg':  # convert from rad to degree
        angles = np.rad2deg(angles)

    return angles


def make_corr_plot(x, y, ax, outfile: str, rank_corr: str = "spearman", ax_lims: Tuple[float] = None, axis_increment: float = None, show_stats: bool = True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if ax_lims is None:
        # set mutual axes limits
        xy_min = np.min(np.concatenate([x, y]))
        xy_max = np.max(np.concatenate([x, y]))
        pad = 0.05 * (xy_max - xy_min) if xy_max > xy_min else 1.0
        xy_min -= pad
        xy_max += pad
    else:
        xy_min, xy_max = ax_lims[0], ax_lims[1]

    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)

    # Set x tick increment (or use automatic ticks)
    if axis_increment is not None:
        ax.xaxis.set_major_locator(MultipleLocator(axis_increment))
    ax.figure.canvas.draw()
    ticks = ax.get_xticks()

    # Keep only ticks inside the shared axis limits so they do not expand the y-axis
    ticks = ticks[(ticks >= xy_min) & (ticks <= xy_max)]

    # Force y ticks to match x ticks
    ax.yaxis.set_major_locator(FixedLocator(ticks))

    # Re-assert identical limits because setting ticks can change limits
    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)

    # Make the data scale and the axes box square
    ax.set_aspect("equal", adjustable="box")
    ax.set_box_aspect(1)

    # y = x line
    ax.plot(
        [xy_min, xy_max],
        [xy_min, xy_max],
        linestyle=':',
        linewidth=3,
        color='black'
    )

    # Pearson
    r, p_pearson = pearsonr(x, y)
    print(f"pearson r: {r} (p={p_pearson})")
    if p_pearson < 0.001:
        p_pearson_sign = "<"
        p_pearson_disp = 0.001
    else:
        p_pearson_sign = "="
        p_pearson_disp = p_pearson

    # Rank correlation
    rank_corr = rank_corr.lower()
    if rank_corr == "spearman":
        rank_stat, p_rank = spearmanr(x, y)
        rank_label_text = r"$\rho$"
        print(f"spearman's rho: {rank_stat} (p={p_rank})")
    elif rank_corr == "kendall":
        rank_stat, p_rank = kendalltau(x, y)
        rank_label_text = r"$\tau$"
        print(f"kendall's tau: {rank_stat} (p={p_rank})")
    else:
        raise ValueError("rank_corr must be 'spearman' or 'kendall'")

    if p_rank < 0.001:
        p_rank_sign = "<"
        p_rank_disp = 0.001
    else:
        p_rank_sign = "="
        p_rank_disp = p_rank

    if show_stats:
        ax.text(
            0.05, 0.95,
            f"$r$ = {r:.2f} (p{p_pearson_sign}{p_pearson_disp:.3f})\n"
            f"{rank_label_text} = {rank_stat:.2f} (p{p_rank_sign}{p_rank_disp:.3f})\n"
            f"N = {len(x)}",
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontsize=18)

    ax.figure.savefig(outfile, bbox_inches="tight", transparent=True, dpi=300)


def get_point_metric(metric: str, point_metric_type: str, data: pd.DataFrame, ic_time: float = 0.05) -> float:
    """
    Calculate peak over initial contact period (first 50 ms) or over entire region of interest for given metric of interest.
    """
    assert len(data) > 10, f"Not enough data to compute point metric on for {metric}, {point_metric_type}"
    
    if point_metric_type == "initial_contact":  # look within the first ic_time sec for the peak
        t_start = data.index[0]
        data_roi = data.loc[data.index <= t_start + ic_time]
    elif point_metric_type == "peak":
        data_roi = data
    else:
        raise ValueError(f"Invalid point_metric_type: {point_metric_type}")

    data_roi_arr = data_roi.to_numpy(dtype=float)
    if "id" in metric and ("flexion" in metric or "angle" in metric or "adduction" in metric):  # want to take the min value
        idx = int(np.nanargmin(data_roi_arr))
    else:  # this will also work for metric == "kam", referring to knee adduction moment for walking, where convention is positive
        idx = int(np.nanargmax(data_roi_arr))

    return float(data_roi_arr[idx]), float(data_roi.index[idx])


# # # HELPERS FOR OPENCAP / GRAND CHALLENGE CURVE EVALS # # #
def get_output_ylabel(output_type: str) -> str:
    if output_type == "kam":
        return "KAM (%BW*Ht)"
    elif "id_" in output_type:
        return f"{output_type.replace('id_', '').replace('_', ' ')} moment (%BW*Ht)"
    else:  # GRF
        return f"{output_type.upper()} mag. ({UNITS[output_type]})"


def get_results_unit(output_type: str, percent_bw_for_grf: bool = False) -> str:
    if output_type == "grf" and percent_bw_for_grf:
        return "%BW"
    elif "id_" in output_type:
        return UNITS["kam"]
    else:
        return UNITS[output_type]


def make_stance_mask(df: pd.DataFrame, time_key: str, start_time: float, end_time: float) -> np.ndarray:
    return ((df[time_key] >= start_time) & (df[time_key] <= end_time)).to_numpy()


def direct_output_curve(df: pd.DataFrame, data_keys: Dict[str, Dict[str, Any]], data_id: str, output_type: str, 
                        stance_mask: np.ndarray, subj_mass: float, convert_newtons_to_bw: bool = False, convert_meters_to_cm: bool = False) -> np.ndarray:
    """
    Handles direct GRF / CoP outputs.

    Assumes DynamicsNet files are already in BW for GRF and cm for CoP.
    For raw .mot force plate / OpenCap simulation files, set conversion flags.
    """
    stance_data = df.loc[stance_mask, data_keys[data_id][f"{output_type}_keys"]].to_numpy()
    stance_data_interp = interp_to_percent_roi(stance_data)

    if output_type == "grf" and convert_newtons_to_bw:
        stance_data_interp = stance_data_interp / (subj_mass * 9.81)

    if output_type == "cop" and convert_meters_to_cm:
        stance_data_interp = stance_data_interp * 100

    return stance_data_interp


def kam_curve(*, subj: str, trial_name: str, df: pd.DataFrame, data_keys: Dict[str, Dict[str, Any]], data_id: str,
    start_stance_time: float, end_stance_time: float, subj_mass: float, subj_height: float, foot: str,
    ik_datapath: str, osim_model_path: str, grf_is_bw: bool = True, cop_is_cm: bool = True) -> np.ndarray:
    """
    Computes normalized KAM curve in %BW*Ht and interpolates to 101 points.

    grf_is_bw / cop_is_cm should be True for DynamicsNet-style CSVs.
    They should be False for raw OpenSim .mot files already in N and m.
    """
    ik_stance_data, in_degrees, _ = read_storage_file(ik_datapath)
    grf_stance_data, cop_stance_data, ik_stance_data = align_grf_cop_to_ik_time(subj, trial_name, df, data_keys, data_id, start_stance_time, end_stance_time, ik_stance_data)

    # Convert to N and m before KAM calculation.
    if grf_is_bw:
        grf_stance_data *= subj_mass * 9.81
    if cop_is_cm:
        cop_stance_data /= 100

    og_coord_names = [c for c in ik_stance_data.columns if c != "time"]
    check_ik_units(ik_stance_data, in_degrees, og_coord_names)

    osim_model, num_osim_coords, osim_joint_set, osim_joint_names = load_osim_model(osim_model_path)

    state_osim = osim_model.initSystem()
    ik_coords_to_system_order = map_ik_coords_to_osim_system_order(osim_model, num_osim_coords, og_coord_names)

    knee_joint_center_locs = compute_knee_joint_center_location(state_osim, osim_model, ik_coords_to_system_order, ik_stance_data, osim_joint_names, osim_joint_set, foot[0])

    kam = compute_kam(cop_stance_data, grf_stance_data, knee_joint_center_locs)
    return (interp_to_percent_roi(kam) / ((subj_mass * 9.81) * subj_height)) * 100


def stance_curve_to_scalar_curve(stance_data_interp: np.ndarray, output_type: str, foot: str) -> np.ndarray:
    """
    Converts interpolated vector output to scalar curve.

    GRF / CoP: magnitude.
    KAM: signed scalar, with left-foot sign flipped so KAM is positive.
    """
    if output_type == "kam":
        scaler = -1 if foot == "left" else 1
        return stance_data_interp.squeeze() * scaler

    return np.linalg.norm(stance_data_interp, axis=-1)


def get_stance_output_curve(
    *,
    output_type: str,
    df: pd.DataFrame,
    data_keys: Dict[str, Dict[str, Any]],
    data_id: str,
    start_stance_time: float,
    end_stance_time: float,
    subj: str,
    trial_name: str,
    subj_mass: float,
    subj_height: float,
    foot: str,
    outputs_ref_frame: str,
    ik_datapath: Optional[str] = None,
    osim_model_path: Optional[str] = None,
    raw_data_ids: Optional[List[str]] = None,
    return_vector: bool = False,
) -> Optional[np.ndarray]:
    """
    Main shared function:
    returns a scalar 101-point stance curve for GRF, CoP, or KAM.
    If return_vector=True, returns the 101 x 3 GRF/CoP curve before magnitude reduction.
    """
    raw_data_ids = raw_data_ids or []

    time_key = data_keys[data_id]["time"]
    stance_mask = make_stance_mask(df, time_key, start_stance_time, end_stance_time)

    if not np.any(stance_mask):
        print(f"Skipping {trial_name} for {data_id}: no data inside stance window.")
        return None

    if output_type in ["grf", "cop"]:
        stance_data_interp = direct_output_curve(
            df=df,
            data_keys=data_keys,
            data_id=data_id,
            output_type=output_type,
            stance_mask=stance_mask,
            subj_mass=subj_mass,
            convert_newtons_to_bw=(data_id in raw_data_ids and output_type == "grf"),
            convert_meters_to_cm=(data_id in raw_data_ids and output_type == "cop"))

    elif output_type == "kam":
        assert outputs_ref_frame == "world"
        assert ik_datapath is not None
        assert osim_model_path is not None

        stance_data_interp = kam_curve(
            subj=subj,
            trial_name=trial_name,
            df=df,
            data_keys=data_keys,
            data_id=data_id,
            start_stance_time=start_stance_time,
            end_stance_time=end_stance_time,
            subj_mass=subj_mass,
            subj_height=subj_height,
            foot=foot,
            ik_datapath=ik_datapath,
            osim_model_path=osim_model_path,
            grf_is_bw=(data_id not in raw_data_ids),
            cop_is_cm=(data_id not in raw_data_ids))

    else:
        raise ValueError(f"Unsupported output_type: {output_type}")

    if return_vector:
        if output_type not in ["grf", "cop"]:
            raise ValueError("return_vector=True is only supported for GRF and CoP.")
        return stance_data_interp

    return stance_curve_to_scalar_curve(
        stance_data_interp=stance_data_interp,
        output_type=output_type,
        foot=foot)


def plot_aggregate_curves(
    curves_by_method: Dict[str, List[np.ndarray]],
    data_ids: List[str],
    colors: List[str],
    outpath: str,
    ylabel: str = None,
    add_legend: bool = False,
    ylim: List[float] = None,
    fontsize: int = 16,
    figsize = (6.4, 4.8),
    no_labels: bool = False,
    y_bin_size: float = None,
):
    percent_stance = np.linspace(0, 100, 101)

    plt.figure(figsize=figsize)
    for i, data_id in enumerate(data_ids):
        curves = np.vstack(curves_by_method[data_id])
        mean = np.mean(curves, axis=0)
        std = np.std(curves, axis=0)

        plt.fill_between(percent_stance, mean - std, mean + std, alpha=0.2, color=colors[i], linewidth=2)
        plt.plot(percent_stance, mean, label=data_id, linewidth=3, linestyle="--" if data_id == "Mocap/Force Plates" else "-", color=colors[i])

    if add_legend:
        plt.legend(fontsize=fontsize)
    if ylim is not None:
        plt.ylim(ylim[1], ylim[0])  # bottom, top

    if not no_labels: plt.xlabel("percent stance", fontsize=fontsize)
    if not no_labels: plt.ylabel(ylabel, fontsize=fontsize)
    plt.xticks([0, 50, 100],
           ["0", "50", "100"])
    if y_bin_size is not None:
        plt.gca().yaxis.set_major_locator(MultipleLocator(y_bin_size))
    else:  # integer bins
        plt.gca().yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    plt.tick_params(axis="both", which="major", labelsize=fontsize)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_individual_curves(
    curves: Dict[str, Dict[str, np.ndarray]],
    stance_keys: List[str],
    data_id: str,
    color: str,
    ylabel: str,
    outpath: str,
    ylim: List[float] = None,
    fontsize: int = 16,
):
    percent_stance = np.linspace(0, 100, 101)

    plt.figure()
    for stance_key in stance_keys:
        plt.plot(percent_stance, curves[stance_key][data_id], color=color, alpha=0.5)

    if ylim is not None:
        plt.ylim(ylim[1], ylim[0])  # bottom, top 

    plt.xlabel("percent stance", fontsize=fontsize)
    plt.ylabel(ylabel, fontsize=fontsize)
    plt.tick_params(axis="both", which="major", labelsize=fontsize)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_individual_curves_from_list(
    curves_by_method: Dict[str, List[np.ndarray]],
    data_id: str,
    color: str,
    ylabel: str,
    outpath: str,
    ylim: List[float] = None,
    fontsize: int = 16,
):
    percent_stance = np.linspace(0, 100, 101)

    plt.figure()
    for curve in curves_by_method[data_id]:
        plt.plot(percent_stance, curve, color=color, alpha=0.5)

    if ylim is not None:
        plt.ylim(ylim[1], ylim[0])

    plt.xlabel("percent stance", fontsize=fontsize)
    plt.ylabel(ylabel, fontsize=fontsize)
    plt.tick_params(axis="both", which="major", labelsize=fontsize)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def calc_pairwise_curve_errors(
    true_curves: np.ndarray,
    pred_curves: np.ndarray,
    output_type: str,
    split_peaks: bool = False,
    peak_type: str = None,
    true_vector_curves: Optional[np.ndarray] = None,
    pred_vector_curves: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    true_curves, pred_curves shape: [num_stances, 101].
    Optional vector curves shape: [num_stances, 101, 3] and are used only
    for ROI L2 error; peak errors continue to use the scalar curves.
    """
    scale = 100 if output_type == "grf" else 1

    if true_vector_curves is not None or pred_vector_curves is not None:
        if true_vector_curves is None or pred_vector_curves is None:
            raise ValueError("Both true_vector_curves and pred_vector_curves are required.")
        err = np.linalg.norm(pred_vector_curves - true_vector_curves, axis=-1)
    else:
        err = np.abs(true_curves - pred_curves)

    out = {"roi_mean": np.mean(err) * scale,
        "roi_std": np.std(np.mean(err, axis=1)) * scale}

    def get_curve_peaks(curves: np.ndarray) -> np.ndarray:
        return np.asarray([
            get_point_metric(metric=output_type, point_metric_type="peak", data=pd.Series(curve))[0]
            for curve in curves])

    mid = int(0.5 * true_curves.shape[1])
    if split_peaks:
        true_peak1 = get_curve_peaks(true_curves[:, :mid])
        pred_peak1 = get_curve_peaks(pred_curves[:, :mid])

        true_peak2 = get_curve_peaks(true_curves[:, mid:])
        pred_peak2 = get_curve_peaks(pred_curves[:, mid:])

        peak1_err = np.abs(true_peak1 - pred_peak1)
        peak2_err = np.abs(true_peak2 - pred_peak2)

        out.update({
            "peak1_mean": np.mean(peak1_err) * scale,
            "peak1_std": np.std(peak1_err) * scale,
            "peak2_mean": np.mean(peak2_err) * scale,
            "peak2_std": np.std(peak2_err) * scale,
        })

    else:  # only calculate one peak
        if peak_type == "early":
            true_peak_curves = true_curves[:, :mid]
            pred_peak_curves = pred_curves[:, :mid]
        elif peak_type == "late":
            true_peak_curves = true_curves[:, mid:]
            pred_peak_curves = pred_curves[:, mid:]
        elif peak_type == "overall":
            true_peak_curves = true_curves
            pred_peak_curves = pred_curves
        else:
            raise ValueError(f"Unsupported peak_type: {peak_type}")

        true_peak = get_curve_peaks(true_peak_curves)
        pred_peak = get_curve_peaks(pred_peak_curves)

        peak_err = np.abs(true_peak - pred_peak)

        out.update({
            "peak_mean": np.mean(peak_err) * scale,
            "peak_std": np.std(peak_err) * scale,
        })

    return out


def calc_multi_method_errors_table(
    *,
    stance_data_dict: Dict[str, List[np.ndarray]],
    output_type: str,
    true_id: str = "Mocap/Force Plates",
    pred_ids: Optional[List[str]] = None,
    stance_vector_data_dict: Optional[Dict[str, List[np.ndarray]]] = None,
    peak_type: str = None
) -> pd.DataFrame:
    """
    For OpenCap validation-style aggregate table:
    compares each prediction/simulation method to the true method.

    stance_data_dict format:
        {
            "Mocap/Force Plates": [curve1, curve2, ...],
            "OpenCap": [curve1, curve2, ...],
            "DynamicsNet": [curve1, curve2, ...],
        }

    Each curve should be shape [101].
    """
    if pred_ids is None:
        pred_ids = [k for k in stance_data_dict.keys() if k != true_id]

    true_curves = np.vstack(stance_data_dict[true_id])
    if stance_vector_data_dict is not None:
        true_vector_curves = np.stack(stance_vector_data_dict[true_id], axis=0)
    else: true_vector_curves = None

    rows = []
    for pred_id in pred_ids:
        pred_curves = np.vstack(stance_data_dict[pred_id])
        if stance_vector_data_dict is not None:
            pred_vector_curves = np.stack(stance_vector_data_dict[pred_id], axis=0)
        else: pred_vector_curves = None

        errs = calc_pairwise_curve_errors(
            true_curves=true_curves,
            pred_curves=pred_curves,
            output_type=output_type,
            split_peaks=False,
            peak_type=peak_type,
            true_vector_curves=true_vector_curves,
            pred_vector_curves=pred_vector_curves,
        )

        rows.append({
            "method": pred_id,
            "roi_mae": errs["roi_mean"],
            "roi_mae_std": errs["roi_std"],
            "peak_mae": errs["peak_mean"],
            "peak_mae_std": errs["peak_std"],
            "units": get_results_unit(output_type, percent_bw_for_grf=True),
            "num_trials": true_curves.shape[0],
        })

    return pd.DataFrame(rows)

def parse_key_value_args(items: List[str]) -> Dict[str, str]:
    """
    Parse command-line args like:
        running=fearless-terrain-954
        "Vanilla LSTM"=wandb-id
    """
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid argument '{item}'. Expected key=value.")
        key, value = item.split("=", 1)
        out[key] = value
    return out


def parse_error_value(
    txt_path: str,
    metric: str = "MAE",
    quantity: str = "groundContactForce",
    summary_key: str = "average for coord 1",
    output_units: str = "BW",
    return_ci: bool = False,
) -> Any:
    """
    Parse an error value from a results txt file.

    Example:
        MAE for groundContactForce in root ref frame:
            average for coord 1: 2.7813 %BW
    """
    with open(txt_path, "r") as f:
        text = f.read()

    block_match = re.search(
        rf"{re.escape(metric)} for {re.escape(quantity)}.*?(?=\n(?:MAE|RMSE) for |\n\n|$)",
        text,
        flags=re.DOTALL)
    if block_match is None:
        raise ValueError(f"Could not find {metric} block for {quantity} in:\n{txt_path}")

    output_units = {"percentBW": "%BW",
                    "percentPeakGRF": "% peak true GRF magnitude",
                    }.get(output_units, output_units)

    value_matches = re.finditer(
        rf"{re.escape(summary_key)}:\s*\[?([0-9.eE+-]+)\]?\s*([^\n]+)",
        block_match.group(0))

    for match in value_matches:
        value = float(match.group(1))
        parsed_units = re.sub(r"^±\s*[0-9.eE+-]+\s*", "", match.group(2).strip())
        source_units = parsed_units.split(" (")[0].strip()
        conversions = {("%BW", "BW"): 0.01, ("BW", "%BW"): 100.0}
        scale = 1.0 if source_units == output_units else conversions.get((source_units, output_units))
        if scale is None:
            continue
        if return_ci:
            ci = re.search(r"95% CI:\s*\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]", parsed_units)
            if ci is None:
                raise ValueError(f"Missing 95% CI for '{summary_key}' in {txt_path}")
            return value * scale, float(ci[1]) * scale, float(ci[2]) * scale
        return value * scale

    raise ValueError(
        f"Could not find '{summary_key}' with units '{output_units}' "
        f"in {metric} block for {quantity} in:\n{txt_path}"
    )

# # # FOR RESULTS TABLES # # #
TABLE_SPECS = [
    {
        "column": "GRF norm (%BW)",
        "quantity": "groundContactForce",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["avg_l2"],
        "output_units": "percentBW",
        "decimals": 1,
    },
    {
        "column": "GRF ant-post (%BW)",
        "quantity": "groundContactForce",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["coord0"],
        "output_units": "percentBW",
        "decimals": 1,
    },
    {
        "column": "GRF vertical (%BW)",
        "quantity": "groundContactForce",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["coord1"],
        "output_units": "percentBW",
        "decimals": 1,
    },
    {
        "column": "GRF med-lat (%BW)",
        "quantity": "groundContactForce",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["coord2"],
        "output_units": "percentBW",
        "decimals": 1,
    },
    {
        "column": "CoP norm (cm)",
        "quantity": "groundContactCenterOfPressureInBodyFrame",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["avg_l2"],
        "output_units": "cm",
        "decimals": 1,
    },
    {
        "column": "CoP ant-post (cm)",
        "quantity": "groundContactCenterOfPressureInBodyFrame",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["coord0"],
        "output_units": "cm",
        "decimals": 1,
    },
    {
        "column": "CoP med-lat (cm)",
        "quantity": "groundContactCenterOfPressureInBodyFrame",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["coord2"],
        "output_units": "cm",
        "decimals": 1,
    },
    {
        "column": "GRM norm (Nm/kg)",
        "quantity": "groundContactOriginMoment",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["avg_l2"],
        "output_units": "Nm/kg",
        "decimals": 2,
    },
    {
        "column": "Vertical Torque norm (Nm/kg)",
        "quantity": "groundContactTorque",
        "summary_key": RESULTS_SUMMARY_KEY_MAP["avg_l2"],
        "output_units": "Nm/kg",
        "decimals": 2,
    },
]


def get_table_fieldnames(row_label: str) -> List[str]:
    return [row_label] + [spec["column"] for spec in TABLE_SPECS]


def parse_results_row(
    row_label: str,
    row_name: str,
    txt_path: str,
    metric: str,
    include_ci: bool = False,
) -> Dict[str, str]:
    row = {row_label: row_name}

    for spec in TABLE_SPECS:
        value = parse_error_value(
            txt_path=txt_path,
            metric=metric,
            quantity=spec["quantity"],
            summary_key=spec["summary_key"],
            output_units=spec["output_units"],
            return_ci=include_ci,
        )

        d = spec["decimals"]
        row[spec["column"]] = (f"{value[0]:.{d}f} [{value[1]:.{d}f}, {value[2]:.{d}f}]"
                               if include_ci else f"{value:.{d}f}")

    return row


def build_results_table(
    items: List[Tuple[str, str]],
    row_label: str,
    get_txt_path: Callable[[str], str],
    metric: str,
    skip_missing: bool = False,
    include_overall_ci: bool = False,
) -> List[Dict[str, str]]:
    rows = []

    for row_name, item_id in items:
        txt_path = get_txt_path(item_id)

        if not os.path.exists(txt_path):
            if skip_missing:
                print(f"Skipping missing file: {txt_path}")
                continue

            raise FileNotFoundError(f"Missing results file:\n{txt_path}")

        rows.append(
            parse_results_row(
                row_label=row_label,
                row_name=row_name,
                txt_path=txt_path,
                metric=metric,
                include_ci=include_overall_ci and row_name == "Overall",
            )
        )

    return rows


def write_results_table_csv(
    rows: List[Dict[str, str]],
    outdir: str,
    row_label: str,
    filename: str,
) -> str:
    os.makedirs(outdir, exist_ok=True)

    fieldnames = get_table_fieldnames(row_label)
    outpath = os.path.join(outdir, filename)

    with open(outpath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return outpath


def print_copy_paste_csv(rows: List[Dict[str, str]], row_label: str):
    """
    Print CSV to terminal so it can be copied directly into Excel,
    Google Sheets, Word, PowerPoint, etc.
    """
    fieldnames = get_table_fieldnames(row_label)

    print("\nCopy/paste CSV:\n")
    writer = csv.writer(sys.stdout, lineterminator="\n")  # quote CI cells containing commas
    writer.writerow(fieldnames)
    for row in rows:
        writer.writerow([row[col] for col in fieldnames])


def print_markdown_table(rows: List[Dict[str, str]], row_label: str):
    """
    Optional terminal-friendly preview.
    """
    fieldnames = get_table_fieldnames(row_label)

    print("\nMarkdown preview:\n")
    print("| " + " | ".join(fieldnames) + " |")
    print("| " + " | ".join(["---"] * len(fieldnames)) + " |")

    for row in rows:
        print("| " + " | ".join(row[col] for col in fieldnames) + " |")


# For OpenCap evals:
def get_opencap_pred_root(basedir: str, model_wandb_id: str) -> str:
    """Model-level prediction directory under the OpenCap results directory."""
    return os.path.join(basedir, "predictions", model_wandb_id)


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text for text in re.split(r"(\d+)", s)]


def get_squat_sim_rep_paths(
    basedir: str,
    reg_subj_id: str,
    trial_name: str,
    filename: str = "forces_resultant.mot",
) -> List[str]:
    dynamics_path = os.path.join(
        basedir,
        "reference_data",
        "LabValidation_withVideos",
        reg_subj_id,
        "OpenSimData",
        "Video",
        "HRNet",
        "2-cameras",
        "Dynamics",
    )

    if not os.path.isdir(dynamics_path):
        return []

    rep_folders = sorted(
        [
            folder for folder in os.listdir(dynamics_path)
            if os.path.isdir(os.path.join(dynamics_path, folder))
            and folder.startswith(f"{trial_name}_")
        ],
        key=natural_sort_key,
    )

    return [
        os.path.join(dynamics_path, folder, filename)
        for folder in rep_folders
        if os.path.isfile(os.path.join(dynamics_path, folder, filename))
    ]


def read_storage_df(path: str, index_time: bool = False) -> pd.DataFrame:
    """Read an OpenSim storage file into a DataFrame, optionally indexing by time."""
    from data.OpenSimDataset import read_storage_file
    df, _, _ = read_storage_file(path)
    return df.set_index("time") if index_time else df


def filter_opencap_simulation_data(
    df: pd.DataFrame,
    trial_name: str,
    order: int = 4,
) -> pd.DataFrame:
    """
    Low-pass filter OpenCap simulation outputs using the activity-specific
    cutoffs reported in the OpenCap paper.

    A second-order Butterworth section is applied forward and backward with
    filtfilt, giving a fourth-order zero-lag response overall. This matches the
    filtering behavior observed in OpenCap's stored GRF_filt trajectories.
    """
    trial_name_lower = trial_name.lower()
    cutoff = next(
        (
            cutoff
            for activity, cutoff in OPENCAP_FILTER_PREDS_CUTOFFS.items()
            if activity.lower() in trial_name_lower
        ),
        None,
    )
    if cutoff is None:
        raise ValueError(
            f"No OpenCap filter cutoff defined for trial '{trial_name}'. "
            f"Available activity keys: {list(OPENCAP_FILTER_PREDS_CUTOFFS.keys())}"
        )

    if order != 4:
        raise ValueError("OpenCap simulation filtering is implemented for fourth-order zero-lag filtering only.")

    if "time" in df.columns:
        time = df["time"].to_numpy(dtype=float)
        data_cols = [col for col in df.columns if col != "time"]
    else:
        time = df.index.to_numpy(dtype=float)
        data_cols = list(df.columns)

    sampling_rate = calculate_sampling_rate(time)
    if cutoff >= sampling_rate / 2:
        raise ValueError(
            f"Filter cutoff ({cutoff} Hz) must be below Nyquist "
            f"({sampling_rate / 2:.3f} Hz) for trial '{trial_name}'."
        )

    # filtfilt applies the filter once forward and once backward. A second-order
    # section therefore yields the fourth-order zero-lag response used here.
    b, a = butter(order // 2, cutoff / (sampling_rate / 2), btype="low")

    filtered = df.copy()
    filtered[data_cols] = filtfilt(
        b,
        a,
        df[data_cols].to_numpy(dtype=float),
        axis=0,
        padtype='odd', padlen=3 * (max(len(b), len(a)) - 1))
    
    return filtered


def load_filtered_opencap_storage(
    path: str,
    trial_name: str,
    index_time: bool = False,
) -> pd.DataFrame:
    """Read OpenCap simulation output; filter forces_resultant.mot only, since kinetics.mot is already filtered."""
    df = read_storage_df(path)

    if os.path.basename(path) == "forces_resultant.mot":
        print(f"Filtering {path}...")
        df = filter_opencap_simulation_data(df, trial_name)

    return df.set_index("time") if index_time else df


def get_opencap_dn_pred_base(
    basedir,
    model_wandb_id,
    subj,
    processing_type,
    input_type,
    trial_name,
):
    return os.path.join(
        get_opencap_pred_root(basedir, model_wandb_id),
        subj,
        processing_type,
        input_type,
        trial_name,
    )


def get_opencap_id_paths(
    basedir: str,
    model_wandb_id: str,
    subj: str,
    reg_subj_id: str,
    processing_type: str,
    input_type: str,
    trial_name: str,
    trial_id: str,
) -> Dict[str, str]:
    """Paths for Mocap ID, OpenCap simulation kinetics, and DynamicsNet ID."""
    if processing_type != "osim":
        raise NotImplementedError("ID paths currently implemented only for processing_type='osim'.")

    pred_base = get_opencap_dn_pred_base(
        basedir=basedir,
        model_wandb_id=model_wandb_id,
        subj=subj,
        processing_type=processing_type,
        input_type=input_type,
        trial_name=trial_name,
    )

    return {
        "Mocap/Force Plates": os.path.join(
            basedir,
            "reference_data",
            "LabValidation_withVideos",
            reg_subj_id,
            "OpenSimData",
            "Mocap",
            "ID",
            f"{trial_id}.sto",
        ),
        "OpenCap": os.path.join(
            basedir,
            "reference_data",
            "LabValidation_withVideos",
            reg_subj_id,
            "OpenSimData",
            "Video",
            "HRNet",
            "2-cameras",
            "Dynamics",
            trial_id,
            "kinetics.mot",
        ),
        "DynamicsNet": os.path.join(
            pred_base,
            f"pred_{trial_name}_ID_results.sto",
        ),
    }



def extract_opencap_roi_curve(
    df: pd.DataFrame,
    value_col: str,
    start_time: float,
    end_time: float,
    time_col: Optional[str] = "time",
    scale: float = 1.0,
    num_points: int = 101,
) -> Optional[np.ndarray]:
    """
    Match OpenCap's ROI/time-normalization logic as closely as possible:
    map ROI boundaries to nearest samples, take an inclusive slice, and
    linearly interpolate using the actual time vector.
    """
    if value_col not in df.columns:
        return None

    if time_col is not None:
        if time_col not in df.columns:
            return None
        time = df[time_col].to_numpy(dtype=float)
    else:
        try:
            time = df.index.to_numpy(dtype=float)
        except (TypeError, ValueError):
            return None

    values = df[value_col].to_numpy(dtype=float)

    if len(time) != len(values) or len(time) < 2:
        return None

    start_idx = int(np.argmin(np.abs(time - start_time)))
    end_idx = int(np.argmin(np.abs(time - end_time)))
    if end_idx < start_idx:
        return None

    time_roi = time[start_idx:end_idx + 1]
    values_roi = values[start_idx:end_idx + 1] * scale

    # OpenCap does not drop samples before interpolation. For the kinetic
    # signals used here, non-finite values should therefore invalidate the ROI
    # rather than silently changing its timebase.
    if (
        len(time_roi) < 2
        or not np.all(np.isfinite(time_roi))
        or not np.all(np.isfinite(values_roi))
        or np.any(np.diff(time_roi) <= 0)
    ):
        return None

    time_out = np.linspace(time_roi[0], time_roi[-1], num_points)
    return np.asarray(interp1d(time_roi, values_roi)(time_out), dtype=float)


def get_opencap_id_curve(
    df: pd.DataFrame,
    dof: str,
    start_time: float,
    end_time: float,
    subj_mass: float,
    subj_height: float,
) -> Optional[np.ndarray]:
    """Extract a 101-point joint-moment curve in %BW*Ht over an OpenCap ROI."""
    col = f"{dof}_moment"
    if col not in df.columns:
        raise KeyError(
            f"Could not find '{col}'. Available moment columns:\n"
            + "\n".join([c for c in df.columns if c.endswith("_moment")])
        )

    scale = 100.0 / (subj_mass * 9.81 * subj_height)
    return extract_opencap_roi_curve(
        df=df,
        value_col=col,
        start_time=start_time,
        end_time=end_time,
        time_col="time" if "time" in df.columns else None,
        scale=scale,
    )


def load_and_resample_opencap_force_data(
    basedir: str,
    reg_subj_id: str,
    trial_id: str,
    target_fs: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load OpenCap validation force-plate data and resample to the model rate."""
    path = os.path.join(
        basedir,
        "reference_data",
        "LabValidation_withVideos",
        reg_subj_id,
        "ForceData",
        f"{trial_id}_forces.mot",
    )
    force_raw = read_storage_df(path)
    force_data = force_raw.copy()

    time = force_data["time"].to_numpy()
    cols = [c for c in force_data.columns if c != "time"]
    original_fs = calculate_sampling_rate(time)

    if not np.isclose(original_fs, target_fs, atol=1e-3, rtol=0):
        if target_fs != 100:
            raise ValueError(
                "Need to implement OpenCap force-data time rounding for "
                f"target sampling rate {target_fs} Hz."
            )

        time_resampled, x_resampled = resample_data(
            time,
            force_data[cols].to_numpy(),
            target_fs=target_fs,
            original_fs=original_fs,
            round_time_num_digs=2,
        )
        force_data = pd.DataFrame(x_resampled, columns=cols)
        force_data.insert(0, "time", time_resampled)

    return force_raw, force_data


def resample_opencap_reference_to_sim(
    reference_df: pd.DataFrame,
    sim_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reproduce the reference resampling observed in OpenCap validation dataset
    optimaltrajectories.npy.

    Reference values are interpolated over an endpoint-preserving grid with
    the same number of samples as the simulation, extending one simulation
    timestep beyond the simulation's final stored time.

    The returned DataFrame uses the simulation time vector, matching the
    OpenCap reproduction workflow (time[:-1]).
    """

    # Reference time/data.
    if "time" in reference_df.columns:
        ref_time = reference_df["time"].to_numpy(dtype=float)
        data_cols = [c for c in reference_df.columns if c != "time"]
    else:
        ref_time = reference_df.index.to_numpy(dtype=float)
        data_cols = list(reference_df.columns)

    # Simulation time.
    if "time" in sim_df.columns:
        sim_time = sim_df["time"].to_numpy(dtype=float)
    else:
        sim_time = sim_df.index.to_numpy(dtype=float)

    dt = float(np.median(np.diff(sim_time)))

    # This is the behavior we reproduced exactly from optimaltrajectories.npy.
    interp_time = np.linspace(sim_time[0], sim_time[-1] + dt, len(sim_time))
    values = interp1d(ref_time, reference_df[data_cols].to_numpy(dtype=float), axis=0, bounds_error=True)(interp_time)
    out = pd.DataFrame(values, columns=data_cols)

    # OpenCap's gathering script associates the N reference samples with
    # time[:-1], i.e. the N simulation timestamps.
    out.insert(0, "time", sim_time)

    return out


def segment_opencap_dj_times(force_data: pd.DataFrame) -> Tuple[float, float]:
    """OpenCap paper drop-jump segmentation using summed L/R vertical GRF."""
    vertical_forces = np.column_stack((
        force_data["R_ground_force_vy"].to_numpy(),
        force_data["L_ground_force_vy"].to_numpy(),
    ))
    diff_forces = np.diff(np.sum(vertical_forces, axis=1))

    nonzero = np.argwhere(diff_forces != 0)
    if len(nonzero) == 0:
        raise ValueError("Could not segment drop jump: summed vertical GRF is constant.")
    start_idx = nonzero[0][0] + 1

    zeros_after_start = np.argwhere(diff_forces[start_idx - 1:] == 0)
    if len(zeros_after_start) == 0:
        raise ValueError("Could not segment drop jump: no force plateau after landing.")
    end_idx = zeros_after_start[0][0] + start_idx - 2

    return (
        float(np.round(force_data.iloc[start_idx]["time"], 2)),
        float(np.round(force_data.iloc[end_idx]["time"], 2)),
    )


def segment_opencap_walk_times(
    force_data: pd.DataFrame,
    force_threshold: float = 10,
) -> Tuple[float, float]:
    """OpenCap paper walking ROI: first-to-last LEFT vGRF sample above 10 N."""
    vertical_force = force_data["L_ground_force_vy"].to_numpy()
    stance_idx = np.argwhere(vertical_force > force_threshold).reshape(-1)
    if len(stance_idx) == 0:
        raise ValueError("Could not segment walking: no left GRF samples above threshold.")

    return (
        float(force_data.iloc[stance_idx[0]]["time"]),
        float(force_data.iloc[stance_idx[-1]]["time"]),
    )


def get_opencap_roi_times(
    activity: str,
    true_force_raw: pd.DataFrame,
    roi_source: Any = None,
) -> List[Tuple[float, float]]:
    """Activity-specific ROIs matching the OpenCap validation reproduction workflow."""
    if "walk" in activity.lower():
        return [segment_opencap_walk_times(true_force_raw)]

    if "DJ" in activity:
        return [segment_opencap_dj_times(true_force_raw)]

    if "squat" in activity.lower():
        if not isinstance(roi_source, list):
            raise ValueError("Expected a list of segmented squat simulation repetitions.")
        return [
            (float(df["time"].iloc[0]), float(df["time"].iloc[-1]))
            for df in roi_source
        ]

    if "STS" in activity:
        if isinstance(roi_source, list):
            if len(roi_source) != 1:
                raise ValueError("Unexpected multiple STS ROI sources.")
            roi_source = roi_source[0]
        if roi_source is None or "time" not in roi_source.columns:
            raise ValueError("STS requires an ROI source with a time column.")
        return [(float(roi_source["time"].iloc[0]), float(roi_source["time"].iloc[-1]))]

    raise ValueError(f"Unsupported OpenCap activity: {activity}")


def format_curve_errors_for_csv(
    curve_errors_df: pd.DataFrame,
    side_order=("left", "right"),
) -> pd.DataFrame:
    """
    Format curve errors with error type in rows and methods in columns.

    Works for:
      - standard curve-error tables from calc_multi_method_errors_table()
      - asymmetry tables containing classification + side
    """
    df = curve_errors_df.copy()

    # Use the same sample-size column name in all formatted outputs.
    if "num_trials" in df.columns and "num_reps" not in df.columns:
        df.rename(columns={"num_trials": "num_reps"}, inplace=True)

    # Combine MAE and SD, e.g. "2.34 (0.56)".
    for mae_col in ["roi_mae", "peak_mae"]:
        std_col = f"{mae_col}_std"
        if mae_col not in df.columns or std_col not in df.columns:
            raise ValueError(
                f"Expected columns '{mae_col}' and '{std_col}' "
                "in curve error table."
            )

        df[mae_col] = [
            "" if pd.isna(mae) else (
                f"{mae:.2f}"
                if pd.isna(std)
                else f"{mae:.2f} ({std:.2f})"
            )
            for mae, std in zip(df[mae_col], df[std_col])
        ]

    method_order = ["OpenCap", "DynamicsNet"]
    error_types = [
        ("ROI", "roi_mae"),
        ("peak", "peak_mae"),
    ]

    has_classification = {"classification", "side"}.issubset(df.columns)

    if has_classification:
        groups = [
            (classification, side)
            for classification in ["symmetric", "asymmetric"]
            for side in side_order
        ]
    else:
        groups = [(None, None)]

    rows = []

    for classification, side in groups:
        if has_classification:
            group = df[
                (df["classification"] == classification)
                & (df["side"] == side)
            ]
        else:
            group = df

        if group.empty:
            continue

        num_reps_values = group["num_reps"].dropna().unique()
        if len(num_reps_values) != 1:
            raise ValueError(
                f"Expected one num_reps value; found "
                f"{num_reps_values.tolist()}."
            )

        num_reps = int(num_reps_values[0])

        units_values = (
            group["units"].dropna().unique()
            if "units" in group.columns
            else []
        )
        units = units_values[0] if len(units_values) == 1 else ""

        for error_type, value_col in error_types:
            row = {}

            if has_classification:
                row["classification"] = classification
                row["side"] = side

            row["num_reps"] = num_reps
            row["error_type"] = error_type

            for method in method_order:
                vals = group.loc[group["method"] == method, value_col]

                if len(vals) != 1:
                    raise ValueError(
                        f"Expected exactly one {method} row"
                        + (
                            f" for {classification} {side}"
                            if has_classification else ""
                        )
                        + f"; found {len(vals)}."
                    )

                row[method] = vals.iloc[0]

            if "units" in df.columns:
                row["units"] = units

            rows.append(row)

    return pd.DataFrame(rows)
