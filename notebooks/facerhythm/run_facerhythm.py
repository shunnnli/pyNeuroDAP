"""
Run Face Rhythm on one staged session.

    python run_facerhythm.py --session_dir /path/to/staged_session

The session folder must hold the video and what 00_prepare_inputs.ipynb wrote:

    <session_dir>/cam1-*.avi
    <session_dir>/facerhythm/params.json
    <session_dir>/facerhythm/ROIs.h5

Results are written to <session_dir>/facerhythm/analysis_files/
(PointTracker.h5, VQT_Analyzer.h5, TCA.h5), plus a small
<session_dir>/facerhythm/facerhythm_results.npz holding everything the
analysis notebook needs.

This script only needs the face_rhythm environment; it does not import
pyNeuroDAP. Paths and the GPU switch in params.json are filled in here, so the
same params.json works on any machine.
"""

import argparse
import json
import time
from pathlib import Path

ALL_STEPS = ['load_videos', 'ROIs', 'point_tracking', 'VQT', 'TCA']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session_dir', required=True,
                        help='Folder holding the video and the facerhythm/ inputs.')
    parser.add_argument('--params', default=None,
                        help='Params JSON (default: <session_dir>/facerhythm/params.json).')
    parser.add_argument('--steps', nargs='+', default=None, choices=ALL_STEPS,
                        help='Run only these steps, e.g. "--steps VQT TCA" to redo the '
                             'spectrograms and factors from saved point tracking. '
                             '(default: the steps listed in params.json)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU even if a GPU is available.')
    parser.add_argument('--demo_frames', type=int, default=0,
                        help='Also write facerhythm/visualizations/point_tracking_demo.avi '
                             'showing the tracked points on the first N frames (0 = skip).')
    return parser.parse_args()


def write_demo_video(fr, session_dir, project_dir, params, n_frames):
    """Overlay the tracked points on the first n_frames of the video."""
    import numpy as np

    paths_videos = fr.helpers.find_paths(
        dir_outer=str(session_dir),
        reMatch=params['paths_videos']['filename_videos_strMatch'],
        depth=0,
    )
    videos = fr.helpers.BufferedVideoReader(paths_videos=paths_videos,
                                            **params['BufferedVideoReader'])
    points = fr.h5_handling.simple_load(
        str(project_dir / 'analysis_files' / 'PointTracker.h5'))['points_tracked']['0']
    n_frames = min(n_frames, points.shape[0])

    path_save = project_dir / 'visualizations' / 'point_tracking_demo.avi'
    path_save.parent.mkdir(exist_ok=True)
    visualizer = fr.visualization.FrameVisualizer(
        display=False,
        path_save=str(path_save),
        frame_height_width=videos.frame_height_width,
        frame_rate=params['VQT_Analyzer']['params_VQT']['Fs_sample'],
        point_sizes=2,
        points_colors=(0, 255, 255),
        alpha=0.5,
    )
    fr.visualization.play_video_with_points(
        bufferedVideoReader=videos[0],
        frameVisualizer=visualizer,
        points=points[:n_frames],
        idx_frames=np.arange(n_frames),
    )
    print(f'Demo video: {path_save}')


def write_summary(project_dir, params):
    """
    Collect what the analysis needs into one small file, facerhythm_results.npz,
    so the multi-GB PointTracker.h5 / VQT_Analyzer.h5 need not be downloaded.
    """
    import h5py
    import numpy as np

    folder = project_dir / 'analysis_files'
    if not all((folder / name).exists() for name in ('TCA.h5', 'VQT_Analyzer.h5', 'PointTracker.h5')):
        return None

    with h5py.File(folder / 'TCA.h5', 'r') as f:
        factors = {key: f['factors']['0'][key][()] for key in f['factors']['0']}
    with h5py.File(folder / 'VQT_Analyzer.h5', 'r') as f:
        frames = f['x_axis']['0'][()]
        freqs = f['frequencies'][()]
    with h5py.File(folder / 'PointTracker.h5', 'r') as f:
        point_positions = f['point_positions'][()]

    path = project_dir / 'facerhythm_results.npz'
    np.savez(
        path,
        temporal=factors['time'],                 # (n_bins, rank)
        spectral=factors['frequency'],            # (n_freqs, rank)
        spatial=factors['(xy points)'],           # (2 * n_points, rank), x then y
        frames=np.round(frames).astype(np.int64),  # video frame of each time bin
        freqs=freqs,
        point_positions=point_positions,          # (n_points, 2) x, y
        fs=params['VQT_Analyzer']['params_VQT']['Fs_sample'],
    )
    return path


def main():
    args = parse_args()

    session_dir = Path(args.session_dir).expanduser().resolve()
    project_dir = session_dir / 'facerhythm'
    path_params = Path(args.params) if args.params else project_dir / 'params.json'
    path_rois = project_dir / 'ROIs.h5'

    for path in (session_dir, path_params, path_rois):
        if not path.exists():
            raise FileNotFoundError(f'Missing input: {path}')

    import torch
    import face_rhythm as fr

    with open(path_params) as f:
        params = json.load(f)

    use_gpu = torch.cuda.is_available() and not args.cpu
    params['project']['directory_project'] = str(project_dir)
    params['project']['use_GPU'] = use_gpu
    params['paths_videos']['directory_videos'] = str(session_dir)
    params['ROIs']['initialize']['path_file'] = str(path_rois)
    if args.steps:
        # later steps reuse the video reader and ROIs made by the first two
        needs_inputs = 'point_tracking' in args.steps
        params['steps'] = [s for s in ALL_STEPS
                           if s in args.steps or (needs_inputs and s in ALL_STEPS[:2])]

    print(f'face_rhythm {fr.__version__} | torch {torch.__version__} | '
          f'GPU: {torch.cuda.get_device_name(0) if use_gpu else "not used"}')
    print(f'Session:  {session_dir}')
    print(f'Steps:    {params["steps"]}')
    print(f'Fs:       {params["VQT_Analyzer"]["params_VQT"]["Fs_sample"]} Hz', flush=True)

    start = time.time()
    fr.pipelines.pipeline_basic(params)
    minutes = (time.time() - start) / 60

    # Record what was actually run, next to the results
    with open(project_dir / 'params_used.json', 'w') as f:
        json.dump(params, f, indent=4, default=str)
    print(f'Done in {minutes:.1f} min. Results in {project_dir / "analysis_files"}')

    path_summary = write_summary(project_dir, params)
    if path_summary:
        print(f'Summary for analysis: {path_summary}')

    if args.demo_frames > 0:
        write_demo_video(fr, session_dir, project_dir, params, args.demo_frames)


if __name__ == '__main__':
    main()
