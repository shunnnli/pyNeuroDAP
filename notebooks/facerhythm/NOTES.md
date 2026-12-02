# Face Rhythm on clamp sessions: working notes

Last updated 2026-12-02. Status: pipeline written and tested on a 90 s clip.
Not yet run on a full session or on Kempner.

## Goal

Run Face Rhythm once on a whole session's face video, then split its outputs by
trial type (clamp vs unclamp) to see whether facial movement differs.
Priority is getting the model to run; analysis comes after.

## Files

| File | Runs where | Env | Does what |
|---|---|---|---|
| `00_prepare_inputs.ipynb` | Mac | `face_rhythm` | Trial frames, draw the two ROIs, write params, optional local tracking preview |
| `run_facerhythm.py` | Kempner (or Mac) | `face_rhythm` | Run Face Rhythm from `params.json` + `ROIs.h5` |
| `run_facerhythm.sbatch` | Kempner | | Submit the script on a GPU node |
| `02_analyze_by_trial.ipynb` | Mac | `pyNeuroDAP` | Factor overview, cue-aligned factors by trial type |
| `../../pyNeuroDAP/facerhythm.py` | both | | Helpers (trial table, frames, params, results) |

Per session everything lives in `<session>/facerhythm/`:

| File | Written by | Size |
|---|---|---|
| `trial_frames.csv`, `ROIs.h5`, `params.json` | notebook 00 | small |
| `analysis_files/PointTracker.h5`, `VQT_Analyzer.h5`, `TCA.h5` | cluster run | several GB for a full session |
| `facerhythm_results.npz` | cluster run | under 1 MB; all notebook 02 needs |
| `params_used.json`, `slurm_logs/` | cluster run | small |

## Workflow for one session

1. Open `00_prepare_inputs.ipynb` (kernel `face_rhythm`), set `SESSION_FOLDER`,
   run it. Draw two ROIs: the face region to track, then a background mask
   around the whole animal. Or set `ROI_SOURCE` to an existing `ROIs.h5`.
2. Copy to Kempner: the avi, and the `facerhythm/` folder with `ROIs.h5` and
   `params.json`, keeping the layout `<staged>/cam1-*.avi`,
   `<staged>/facerhythm/...`.
3. `sbatch run_facerhythm.sbatch /path/to/staged`
4. Download `<staged>/facerhythm/facerhythm_results.npz` into the session's
   `facerhythm/` folder.
5. Open `02_analyze_by_trial.ipynb` (kernel `pyNeuroDAP`).

Useful script options: `--steps VQT TCA` redoes spectrograms and factors from
saved point tracking; `--demo_frames 1500` writes an overlay video of the
tracked points; `--cpu` forces CPU.

## Batch workflow (added 2026-12-02)

For many sessions, use the scripts instead of notebook 00:

1. Mac, `face_rhythm` env: `python prepare_sessions.py SESSION ...` or
   `--root <folder> --pattern '202611*-SL48*'`. An ROI editor opens per
   session with default polygons already in place (the session's own saved
   ROIs, else the previous session of the same animal, else the previous
   session, else a generic shape). Adjust, press Enter, next session. After
   the last one it writes `trial_frames.csv`, `ROIs.h5`, `params.json` and
   `roi_polygons.json` for every session without further input, and lists the
   prepared sessions in `prepared_sessions.txt`.
2. Mac: `./upload_sessions.sh` uploads the scripts plus each session's video
   and inputs to `<REMOTE_DIR>/data/<session>/` over one login.
3. Kempner: `./submit_all.sh` submits one job per session that has inputs and
   no results (`--dry-run` to list, `--force` to rerun).
4. Mac: `./upload_sessions.sh --download` fetches each session's
   `facerhythm_results.npz`.

Tested: editor logic with simulated mouse and key events; the full prepare run
on three real sessions with a scripted stand-in for the editor (about 10 s per
session); `submit_all.sh` selection logic on a mock folder. Not tested: the
editor window with a real mouse, and `upload_sessions.sh` / `submit_all.sh`
against the cluster.

## Environments

- Mac `face_rhythm` env (created 2026-12-02): Python 3.12, `pip install
  face-rhythm` (0.3.3), plus `pip install -e .` of this repo and `mat-io`.
  Kernel registered as `face_rhythm`. The conda-forge torchcodec step from the
  Face Rhythm docs hung in the solver for 25 min and was skipped; the pip
  wheels work on the Mac.
- Mac `pyNeuroDAP` env: `mat-io` added (also in `requirements.txt` and
  `pyproject.toml`).
- Kempner `face_rhythm` env: not created yet. Commands are in the last cell of
  notebook 00. Needs only `face-rhythm`, not this repo.

## What a real session looks like

Checked `20261122-SL484-RewardClamp-withRPE3_g0` (moved on 2026-12-02 from
`202604-BiPOLES/` to `202611-BadClamp/`).

| Item | Value |
|---|---|
| Video | 512 x 410, mpeg4, 143.9 fps, 34 min, 11 GB |
| Frames in avi (counted) | 293,034 |
| Rows in `times_cam1-*.csv` = `sync.timeCamera` | 292,035 |
| Trials | 100 in `trialTable`; 63 clamp and 29 unclamp with `isTone & isReward` |

- `trialTable` (MATLAB table in `behavior_*.mat`) is read directly with the
  `mat-io` package: 24 columns including `isClamp`, `isTone`, `isReward`,
  `CueTime`, `NextCue`, `OutcomeTime`. No MATLAB re-run needed.
- `CueTime` is an NI sample (10 kHz, 1-based). It is converted to seconds via
  `sync.timeNI`, then to the nearest entry of `sync.timeCamera`.
- `timeCamera` has one tiny backwards step (0.09 ms) where sync segments join;
  the helper smooths it before searching.

## Frame alignment (settled for this session)

The avi really has 999 more frames than there are timestamps. Matching the
csv's per-frame intensity column against the eye region of the video, at both
the start and the end of the recording, gives offset 0 both times: csv row i is
video frame i, and the 999 surplus frames are at the end of the video (the
camera kept writing for about 7 s after the timestamps stopped).

- Evidence strength: correlation 0.26 to 0.31 at offset 0 versus 0.14 to 0.18
  for the next best offset, same eye pixel at both ends. Clear, not
  overwhelming.
- Checked on this one session only. `get_trial_frames` warns whenever a video
  has surplus frames and errors if it has fewer frames than timestamps.

## Test run (90 s clip of the session above, Mac CPU)

- Whole pipeline: 2.4 min. Point tracking ran at 120 frames/s with 1,179
  points, so a full 293k-frame session is roughly 40 min of tracking on CPU.
- TCA converged in 176 iterations, 12 factors.
- Spectrogram time bins come out at 14.4 Hz. The first and last ~2 s of the
  video have no bins (filter edge).
- Bin times are exact: Face Rhythm saves `x_axis`, the video frame at each
  bin, and the helpers use it.
- ROIs in the test were hand-typed polygons, not drawn in the GUI.
- Both notebooks were executed end to end (notebook 00 with a saved ROI file in
  place of the GUI cell; notebook 02 on the clip's results, which contain only
  2 unclamp trials and no clamp trials).

## My calls (correct me if wrong)

- Trial labels come from `trialTable.isClamp`, except that a session whose name
  contains `unclamp`, `ctrl` or `control` (any case) has every trial labelled
  unclamp (`frh.is_unclamp_session`; rule from Shun, 2026-12-02). `isClamp` in
  `trial_frames.csv` is left as MATLAB wrote it; only `trial_type` changes. 12 of
  the 251 prepared sessions had `isClamp` set in such a session. Default trial selection in
  notebook 02 is `isTone and isReward`, matching the MATLAB script.
- Trials are cut around the cue, default -2 s to +10 s, set in notebook 02.
- Spectrogram `downsample_factor` is 10 (Face Rhythm's template uses 20), for
  14.4 Hz bins on roughly 10 s trials.
- Other Face Rhythm parameters are the template defaults with `Fs_sample` set
  from `sync.camFs`. `point_spacing` 9 gave 1,179 points on the test ROI.
- sbatch resources: 1 GPU, 16 CPUs, 128 GB, 8 h.

## Not yet verified

- The ROI drawing GUI (Plotly widget) in your notebook front end.
- Anything on Kempner: env creation, torchcodec/ffmpeg on the node, GPU run.
- Full-session memory. The spectrogram tensor is about 10 GB for 1,179 points
  at 14.4 Hz, and TCA on the GPU needs a multiple of that. If it runs out of
  memory, raise `POINT_SPACING` or `DOWNSAMPLE_FACTOR` in notebook 00, then
  rerun with `--steps VQT TCA`.
- Tracking parameters are untuned defaults. On the test clip the typical point
  stays about 5 px from home, but 41 of 1,179 points at the dark lower edge of
  the hand-typed ROI sat over 20 px away. Notebook 00 now has a "Tracking
  quality" cell (`frh.plot_tracking_quality`) to check this after the preview.
- The repo's existing tests were not run (`pytest` is not in the `pyNeuroDAP` env).

## Risks to keep in mind

- Clamp light visible to the camera could create a fake clamp vs unclamp
  difference. Check brightness by trial type before trusting any result.
- Sessions without `sync_` / `behavior_` files (e.g. 20261123-SL493,
  20261125-SL493) need the MATLAB pipeline first.
