"""
Helpers for running Face Rhythm (https://github.com/RichieHakim/face-rhythm)
on a session's face video and splitting its outputs by trial.

Nothing here imports face_rhythm, so the same functions work in the
`face_rhythm` env (preparing inputs) and the `pyNeuroDAP` env (analysis).

Layout used throughout, for one session folder:

    <session>/cam1-<time>.avi
    <session>/behavior_<session>.mat      trialTable
    <session>/sync_<session>.mat          params.sync (timeNI, timeCamera, camFs)
    <session>/facerhythm/params.json      Face Rhythm parameters
    <session>/facerhythm/ROIs.h5          face ROI, background mask, points
    <session>/facerhythm/trial_frames.csv trialTable plus video frame columns
    <session>/facerhythm/analysis_files/  Face Rhythm outputs (large)
    <session>/facerhythm/facerhythm_results.npz  factors + time axis (small)
"""

import copy
import glob
import json
import os
import re
import subprocess
import warnings

import numpy as np
import pandas as pd

PROJECT_FOLDER = 'facerhythm'
VIDEO_REGEX = r'cam1.*\.avi'


# ----------------------------------------------------------------------------
# Session files
# ----------------------------------------------------------------------------

def find_session_files(session_folder, video_glob='cam1-*.avi'):
    """
    Locate the video, behavior and sync files of one session folder.

    Returns a dict with keys 'session', 'video', 'behavior', 'sync' and
    'project' (the <session>/facerhythm folder, not created here).
    """
    session_folder = os.path.abspath(os.path.expanduser(session_folder))
    session = os.path.basename(session_folder.rstrip(os.sep))

    videos = sorted(glob.glob(os.path.join(session_folder, video_glob)))
    if len(videos) != 1:
        raise FileNotFoundError(
            f"Expected exactly one video matching {video_glob!r} in {session_folder}, "
            f"found {len(videos)}: {[os.path.basename(v) for v in videos]}"
        )

    files = {
        'session': session,
        'video': videos[0],
        'behavior': os.path.join(session_folder, f'behavior_{session}.mat'),
        'sync': os.path.join(session_folder, f'sync_{session}.mat'),
        'project': os.path.join(session_folder, PROJECT_FOLDER),
    }
    for key in ('behavior', 'sync'):
        if not os.path.isfile(files[key]):
            raise FileNotFoundError(
                f"{os.path.basename(files[key])} not found. Run the MATLAB "
                f"loadSessions / analyzeSessions_clamp pipeline on this session first."
            )
    return files


def load_trial_table(behavior_path, variable='trialTable'):
    """
    Read the MATLAB `trialTable` saved by analyzeSessions_clamp.m as a DataFrame.

    MATLAB tables are stored as opaque objects that mat73 / scipy cannot
    decode, so this goes through the `mat-io` package instead.
    """
    try:
        from matio import load_from_mat
    except ImportError as err:
        raise ImportError(
            "Reading a MATLAB table needs the mat-io package: pip install mat-io"
        ) from err

    table = load_from_mat(behavior_path, variable_names=[variable])[variable]
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{variable} in {behavior_path} did not load as a table "
                        f"(got {type(table).__name__}).")
    return table.reset_index(drop=True)


def load_sync(sync_path):
    """Load params.sync (timeNI, timeCamera, camFs, ...) from a sync_*.mat file."""
    from .mat import load_mat
    return load_mat(sync_path)['params']['sync']


def get_video_info(video_path):
    """
    Frame count, frame rate and frame size of a video, read with ffprobe.

    Returns a dict with keys 'n_frames', 'fps', 'width', 'height'.
    """
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=nb_frames,r_frame_rate,width,height',
         '-of', 'json', video_path],
        capture_output=True, text=True, check=True,
    ).stdout
    stream = json.loads(out)['streams'][0]
    num, den = stream['r_frame_rate'].split('/')
    return {
        'n_frames': int(stream['nb_frames']),
        'fps': float(num) / float(den),
        'width': int(stream['width']),
        'height': int(stream['height']),
    }


# ----------------------------------------------------------------------------
# Trials -> video frames
# ----------------------------------------------------------------------------

def ni_samples_to_frames(ni_samples, sync):
    """
    Convert NI sample indices (MATLAB, 1-based) to video frame indices (0-based).

    Returns (frames, times) where `times` are the event times in seconds on the
    common session clock. Frame i of the video is row i of times_cam1-*.csv,
    which is entry i of sync['timeCamera']. Events outside the camera
    recording get frame -1.
    """
    time_ni = np.asarray(sync['timeNI'], float).ravel()
    # timeCamera can step back by a fraction of a ms where sync segments join
    time_cam = np.maximum.accumulate(np.asarray(sync['timeCamera'], float).ravel())

    samples = np.asarray(ni_samples, float).ravel()
    valid = np.isfinite(samples) & (samples >= 1) & (samples <= time_ni.size)
    times = np.full(samples.shape, np.nan)
    times[valid] = time_ni[samples[valid].astype(np.int64) - 1]

    frames = np.full(samples.shape, -1, dtype=np.int64)
    in_cam = valid & (times >= time_cam[0]) & (times <= time_cam[-1])
    idx = np.clip(np.searchsorted(time_cam, times[in_cam]), 1, time_cam.size - 1)
    left_closer = (times[in_cam] - time_cam[idx - 1]) <= (time_cam[idx] - times[in_cam])
    frames[in_cam] = np.where(left_closer, idx - 1, idx)
    return frames, times


# Sessions whose name contains one of these have no clamping at all, whatever
# isClamp says in their trial table.
UNCLAMP_SESSION_REGEX = r'unclamp|ctrl|control'


def is_unclamp_session(session):
    """True if the session name marks it as having no clamping (unclamp / ctrl / control)."""
    return re.search(UNCLAMP_SESSION_REGEX, os.path.basename(str(session).rstrip('/')),
                     flags=re.IGNORECASE) is not None


def get_trial_frames(trial_table, sync, n_video_frames=None, session=None):
    """
    Add video-frame columns to the trial table.

    New columns:
        trial_type      'clamp' or 'unclamp' (from isClamp). If `session` is
                        given and its name marks a no-clamp session (see
                        `is_unclamp_session`), every trial is 'unclamp'.
        cue_time_s      cue time on the session clock
        cue_frame       video frame at cue
        outcome_frame   video frame at outcome (CueTime + OutcomeTime)
        next_cue_frame  video frame at the next trial's cue
    A frame of -1 means the event falls outside the camera recording.

    If `n_video_frames` is given it is checked against the number of camera
    timestamps: fewer video frames than timestamps is an error, surplus frames
    (the camera kept writing after the timestamps stopped) only warn.
    """
    n_timestamps = np.asarray(sync['timeCamera']).size
    if n_video_frames is not None:
        if n_video_frames < n_timestamps:
            raise ValueError(
                f"Video has {n_video_frames} frames but there are {n_timestamps} "
                f"camera timestamps; frames cannot be matched to timestamps."
            )
        if n_video_frames > n_timestamps:
            warnings.warn(
                f"Video has {n_video_frames - n_timestamps} more frames than camera "
                f"timestamps. Assuming frame i is timestamp i and the surplus is at "
                f"the end of the video (verified on 20261122-SL484; see NOTES.md).",
                stacklevel=2,
            )

    out = trial_table.copy()
    out['trial_type'] = np.where(out['isClamp'].astype(bool), 'clamp', 'unclamp')
    if session is not None and is_unclamp_session(session):
        out['trial_type'] = 'unclamp'

    cue = out['CueTime'].to_numpy(float)
    out['cue_frame'], out['cue_time_s'] = ni_samples_to_frames(cue, sync)
    out['outcome_frame'], _ = ni_samples_to_frames(cue + out['OutcomeTime'].to_numpy(float), sync)
    out['next_cue_frame'], _ = ni_samples_to_frames(out['NextCue'].to_numpy(float), sync)
    return out


# ----------------------------------------------------------------------------
# Face Rhythm parameters
# ----------------------------------------------------------------------------

# Face Rhythm's scripts/params_pipeline_basic.json (release 0.3.3) with the
# session-specific fields left as None. Paths and use_GPU are filled in by
# run_facerhythm.py on the machine that runs the job.
_DEFAULT_PARAMS = {
    "steps": ["load_videos", "ROIs", "point_tracking", "VQT", "TCA"],
    "project": {
        "directory_project": None,
        "overwrite_config": True,
        "update_project_paths": True,
        "random_seed": None,
        "initialize_visualization": False,
        "use_GPU": None,
        "verbose": 2,
    },
    "figure_saver": {
        "formats_save": ["png"],
        "kwargs_savefig": {"bbox_inches": "tight", "pad_inches": 0.1,
                           "transparent": True, "dpi": 300},
        "overwrite": True,
        "verbose": 2,
    },
    "paths_videos": {
        "directory_videos": None,
        "filename_videos_strMatch": VIDEO_REGEX,
        "depth": 0,
    },
    "BufferedVideoReader": {
        "buffer_size": 1000,
        "prefetch": 1,
        "posthold": 1,
        "method_getitem": "by_video",
        "verbose": 1,
    },
    "Dataset_videos": {"contiguous": False, "frame_rate_clamp": None, "verbose": 2},
    "ROIs": {
        "initialize": {"select_mode": "file", "path_file": None, "verbose": 2},
        "make_points": {"rois_points_idx": 0, "point_spacing": 9},
    },
    "PointTracker": {
        "contiguous": False,
        "params_optical_flow": {
            "method": "lucas_kanade",
            "mesh_rigidity": 0.025,
            "mesh_n_neighbors": 8,
            "relaxation": 0.0015,
            "kwargs_method": {"winSize": [20, 20], "maxLevel": 2, "criteria": [3, 2, 0.03]},
        },
        "visualize_video": False,
        "params_visualization": {"alpha": 0.2, "point_sizes": 2},
        "params_outlier_handling": {"threshold_displacement": 150,
                                    "framesHalted_before": 10, "framesHalted_after": 10},
        "verbose": 2,
    },
    "VQT_Analyzer": {
        "params_VQT": {
            "Fs_sample": None,
            "Q_lowF": 4.0,
            "Q_highF": 10.0,
            "F_min": 1.0,
            "F_max": 60,
            "n_freq_bins": 36,
            "window_type": "hann",
            "symmetry": "center",
            "taper_asymmetric": True,
            "downsample_factor": 10,
            "padding": "valid",
            "fft_conv": True,
            "fast_length": True,
            "take_abs": True,
            "filters": None,
            "plot_pref": False,
        },
        "batch_size": 10,
        "normalization_factor": 0.95,
        "spectrogram_exponent": 1.0,
        "one_over_f_exponent": 0.5,
        "verbose": 2,
    },
    "TCA": {
        "verbose": 2,
        "rearrange_data": {
            "names_dims_array": ["xy", "points", "frequency", "time"],
            "names_dims_concat_array": [["xy", "points"]],
            "concat_complexDim": False,
            "name_dim_concat_complexDim": "time",
            "name_dim_dictElements": "session",
            "method_handling_dictElements": "separate",
            "name_dim_concat_dictElements": "time",
            "idx_windows": None,
            "name_dim_array_window": "time",
        },
        "normalize_data": {"mean_subtract": False, "std_divide": True, "dim_name": "time"},
        "fit": {
            "method": "CP_NN_HALS",
            "params_method": {"rank": 12, "n_iter_max": 200, "init": "random",
                              "svd": "truncated_svd", "random_state": None,
                              "tol": 1e-09, "verbose": True},
            "verbose": 2,
        },
        "rearrange_factors": {"undo_concat_complexDim": False,
                              "undo_concat_dictElements": False},
    },
}


def make_params(fs, rank=12, downsample_factor=10, f_min=1.0, f_max=60.0,
                n_freq_bins=36, point_spacing=9, overrides=None):
    """
    Build the Face Rhythm parameter dict for one session.

    fs                 video frame rate in Hz (sync['camFs'])
    rank               number of TCA factors
    downsample_factor  spectrogram time bins are fs / downsample_factor Hz
    f_min, f_max       spectrogram frequency range in Hz (f_max is capped at Nyquist)
    overrides          nested dict merged on top, e.g.
                       {'PointTracker': {'params_optical_flow': {'mesh_rigidity': 0.01}}}
    """
    params = copy.deepcopy(_DEFAULT_PARAMS)
    vqt = params['VQT_Analyzer']['params_VQT']
    vqt['Fs_sample'] = float(fs)
    vqt['F_min'] = float(f_min)
    vqt['F_max'] = float(min(f_max, fs / 2))
    vqt['n_freq_bins'] = int(n_freq_bins)
    vqt['downsample_factor'] = int(downsample_factor)
    params['TCA']['fit']['params_method']['rank'] = int(rank)
    params['ROIs']['make_points']['point_spacing'] = int(point_spacing)

    def merge(base, extra):
        for key, value in extra.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merge(base[key], value)
            else:
                base[key] = value

    if overrides:
        merge(params, overrides)
    return params


def save_params(params, project_folder):
    """Write params.json into the session's facerhythm folder and return its path."""
    os.makedirs(project_folder, exist_ok=True)
    path = os.path.join(project_folder, 'params.json')
    with open(path, 'w') as f:
        json.dump(params, f, indent=4)
    return path


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------

def _h5_to_dict(item):
    import h5py
    if isinstance(item, h5py.Dataset):
        value = item[()]
        return value.decode() if isinstance(value, bytes) else value
    return {key: _h5_to_dict(item[key]) for key in item.keys()}


def load_facerhythm_results(project_folder, video_key='0'):
    """
    Load the TCA factors and the spectrogram time axis of a finished run.

    Returns a dict:
        temporal    (n_bins, rank)  factor time courses
        spectral    (n_freqs, rank) factor frequency profiles
        spatial     (2 * n_points, rank) factor point loadings, x then y
        frames      (n_bins,) video frame at the centre of each time bin
        freqs       (n_freqs,) frequencies in Hz
        point_positions (n_points, 2) x, y of each tracked point
        fs          video frame rate used for the spectrograms
    """
    # Small summary written by run_facerhythm.py; preferred because the full
    # analysis_files are several GB and usually stay on the cluster.
    summary = os.path.join(project_folder, 'facerhythm_results.npz')
    if os.path.isfile(summary):
        with np.load(summary) as f:
            results = {key: f[key] for key in f.files}
        results['fs'] = float(results['fs'])
        return results

    import h5py

    folder = os.path.join(project_folder, 'analysis_files')
    with h5py.File(os.path.join(folder, 'TCA.h5'), 'r') as f:
        factors = _h5_to_dict(f['factors'])[video_key]
    with h5py.File(os.path.join(folder, 'VQT_Analyzer.h5'), 'r') as f:
        frames = np.asarray(f['x_axis'][video_key][()])
        freqs = np.asarray(f['frequencies'][video_key][()]) if isinstance(
            f['frequencies'], h5py.Group) else np.asarray(f['frequencies'][()])
    with h5py.File(os.path.join(folder, 'PointTracker.h5'), 'r') as f:
        point_positions = np.asarray(f['point_positions'][()])

    by_size = {np.asarray(v).shape[0]: k for k, v in factors.items()}
    temporal = np.asarray(factors[by_size[frames.size]])
    spectral_key = next(k for k in factors if 'freq' in k)
    spatial_key = next(k for k in factors if 'points' in k)

    fs = None
    params_path = os.path.join(project_folder, 'params.json')
    if os.path.isfile(params_path):
        with open(params_path) as f:
            fs = json.load(f)['VQT_Analyzer']['params_VQT']['Fs_sample']

    return {
        'temporal': temporal,
        'spectral': np.asarray(factors[spectral_key]),
        'spatial': np.asarray(factors[spatial_key]),
        'frames': np.round(frames).astype(np.int64),
        'freqs': freqs,
        'point_positions': point_positions,
        'fs': fs,
    }


def align_to_frames(data, data_frames, event_frames, fs, time_range=(-2.0, 10.0)):
    """
    Cut windows around events from a signal sampled on a sparse frame axis.

    data          (n_bins, ...) signal, e.g. temporal factors (n_bins, rank)
    data_frames   (n_bins,) video frame of each bin, evenly spaced
    event_frames  (n_events,) video frame of each event (e.g. cue_frame)
    fs            video frame rate in Hz
    time_range    window around each event in seconds

    Returns (aligned, t): aligned is (n_events, n_time, ...) with NaN where the
    window runs past the data or the event frame is -1; t is in seconds.
    """
    data = np.asarray(data, float)
    data_frames = np.asarray(data_frames, float)
    event_frames = np.asarray(event_frames, float)

    step = float(np.median(np.diff(data_frames)))          # frames per bin
    offsets = np.arange(int(np.floor(time_range[0] * fs / step)),
                        int(np.ceil(time_range[1] * fs / step)) + 1)
    centers = np.round((event_frames - data_frames[0]) / step).astype(np.int64)

    idx = centers[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < data.shape[0]) & (event_frames[:, None] >= 0)

    aligned = np.full(idx.shape + data.shape[1:], np.nan)
    aligned[valid] = data[idx[valid]]
    return aligned, offsets * step / fs


# ----------------------------------------------------------------------------
# Tracking quality
# ----------------------------------------------------------------------------

def plot_tracking_quality(project_folder, fs=None, video_key='0', max_frames=50000,
                          drift_px=20.0):
    """
    Show how far tracked points wander from their starting positions.

    Reads <project_folder>/analysis_files/PointTracker.h5 (and ROIs.h5 for the
    background image). Points that sit far from home for most of the video are
    usually on dark or textureless fur or at the ROI border; redraw the ROI to
    leave them out.

    max_frames  long videos are subsampled evenly to about this many frames
    drift_px    a point is flagged when its median distance from home exceeds this

    Returns (fig, stats) where stats holds per-point 'median_px' and 'p95_px',
    the 'flagged' boolean mask and 'point_positions'.
    """
    import h5py
    import matplotlib.pyplot as plt

    folder = os.path.join(project_folder, 'analysis_files')
    with h5py.File(os.path.join(folder, 'PointTracker.h5'), 'r') as f:
        tracked = f['points_tracked'][video_key]
        step = max(1, int(np.ceil(tracked.shape[0] / max_frames)))
        points = tracked[::step]
        home = f['point_positions'][()]

    image = None
    for path in (os.path.join(project_folder, 'ROIs.h5'), os.path.join(folder, 'ROIs.h5')):
        if os.path.isfile(path):
            with h5py.File(path, 'r') as f:
                image = f['exampleImage'][()]
            break

    if fs is None:
        with open(os.path.join(project_folder, 'params.json')) as f:
            fs = json.load(f)['VQT_Analyzer']['params_VQT']['Fs_sample']

    offset = points - home[None]
    dist = np.hypot(offset[..., 0], offset[..., 1])        # (n_frames, n_points)
    median_px = np.median(dist, axis=0)
    p95_px = np.percentile(dist, 95, axis=0)
    flagged = median_px > drift_px
    t = np.arange(dist.shape[0]) * step / fs

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    if image is not None:
        ax.imshow(image, cmap='gray')
    else:
        ax.invert_yaxis()
    sc = ax.scatter(home[:, 0], home[:, 1], c=median_px, s=8, cmap='magma',
                    vmin=0, vmax=1.5 * drift_px)
    fig.colorbar(sc, ax=ax, label='median distance from home (px)')
    ax.set_title(f'{int(flagged.sum())} of {flagged.size} points over {drift_px:g} px')
    ax.axis('off')

    ax = axes[1]
    ax.plot(t, np.median(dist, axis=1), label='median point')
    ax.plot(t, np.percentile(dist, 95, axis=1), label='95th percentile point')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('distance from home (px)')
    ax.set_title('Displacement over time (should not build up)')
    ax.legend(frameon=False)

    ax = axes[2]
    typical = int(np.argsort(median_px)[median_px.size // 2])
    worst = int(np.argmax(median_px))
    ax.plot(t, offset[:, typical, 0], label='typical point, x')
    ax.plot(t, offset[:, worst, 0], label='worst point, x')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('x displacement (px)')
    ax.set_title('Example traces')
    ax.legend(frameon=False)

    fig.tight_layout()
    stats = {'median_px': median_px, 'p95_px': p95_px, 'flagged': flagged,
             'point_positions': home}
    return fig, stats
