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

Batches by animal (added 2026-12-02, because lab storage on Kempner is tight):
the remote folder is now `/n/holylfs06/LABS/bsabatini_lab/Lab/shunnnli/facerhythm`
(about 2.3 TiB free of the lab's 12 TiB; `holylabs` is full at 4 TiB). Upload one
animal with `./upload_sessions.sh --match M445` (200 to 365 GB per animal), run
`./submit_all.sh`, fetch with `./upload_sessions.sh --download --match M445`,
then on Kempner `./cleanup_done.sh --delete` removes the videos of sessions
that have results (`--analysis` also removes `analysis_files`).

Server-to-server route (added 2026-12-02): the Mac upload ran at about 12 MB/s,
and the O2 transfer node cannot open a connection to Kempner, but Kempner can
log in to O2. So `pull_sessions.sh` runs ON KEMPNER and pulls each session from
`transfer.rc.hms.harvard.edu:/n/files/Neurobio/...`. One command in tmux:
`./pull_sessions.sh --match M445 --jobs 4 --submit` pulls, submits each
session's job as its video lands, and the job deletes its own video and
`analysis_files` once `facerhythm_results.npz` exists (`--keep-files` to keep
them). Pulling pauses while the lab has under 300 GB left (`--keep-free`).
`./pull_sessions.sh --push-results` writes the result files back to Neurobio.
All of this was tested only with stand-in commands on the Mac.

One command per animal (added 2026-12-02): on Kempner, in tmux,
`./run_facerhythm.sh --animal M445` (or several `--animal`, or `--all`) pulls
the sessions from O2 4 at a time, submits each job as its video lands, lets
jobs clean up after themselves, waits for them, and copies the results back to
Neurobio. `--status` shows where each animal stands. It wraps
`pull_sessions.sh --submit --finish`. Tested with stand-ins only.

Tested: editor logic with simulated mouse and key events; the full prepare run
on three real sessions with a scripted stand-in for the editor (about 10 s per
session); `submit_all.sh` selection logic on a mock folder. Not tested: the
editor window with a real mouse, and `upload_sessions.sh` / `submit_all.sh`
against the cluster.

## One face baseline for all animals and sessions (2026-12-03)

Goal (Shun): every point of the grid sits on the same face location in every
session of every animal. The published Face Rhythm paper does this with one
point grid moved onto each session by rigid registration; each session is then
factorized separately and factors are matched afterwards. Our first pass drew
ROIs per session, which breaks that. `prepare_sessions.py` now works like this
(fourth design of the day; this one adds the non-rigid step):

- **Reference picture** per session: its middle frame. A median of ~300
  licking frames was tried and dropped the same day (Shun): it was blurry
  around the snout, showed no tongue, cost ~12 s per session, and registered
  two M445 sessions no better than single frames or a pre-cue median (face
  correlation 0.86-0.88 for all four).
- **Face baseline**: one tight outline of the face, drawn once. The arrow keys
  browse the video, starting 0.3 s after a reward (from an earlier
  `trial_frames.csv`, else the middle of the session), to find a licking frame.
- **Margin** (Shun's method): the tracked region is the baseline expanded
  uniformly by a percentage (slider, default 5%). The background mask is a
  further expansion (slider, default 12% beyond). Neither is drawn.
- **Landmarks**: keys 1-5 = eye front corner (towards the nose), eye back
  corner, nose tip, mouth corner, chin (changed 2026-12-04 from a single eye
  point, which was ambiguous by several px). Draggable. Two are the minimum;
  the intended three give a best fit and a fit error in the title.
  The session where two are first clicked is the baseline session. In any
  other session with the same landmarks the coarse placement is the shift +
  rotation + size change that best puts the baseline's landmarks on that
  session's. Priya's 3x weight for face over apparatus landmarks has no effect
  here because we click no apparatus landmarks.
- **Within an animal**: `A` registers the other sessions' middle frame to
  the animal's first session (OpenCV ECC, shift + rotation) and they then
  follow that session's placement. Or place by hand (drag, `[ ]`, `- =`).
- **Non-rigid step** (`face_registration.py`, port of Priya Srikanth's
  `facemesh.core.register`): DeepFlow on the coarsely aligned pictures, three
  smoothing zones (mouth raw / face interior light / outside strong), fold
  repair, and fallbacks to the coarse placement where DeepFlow is worse. Chain:
  session -> its animal's first session -> baseline session. Her pixel
  constants are scaled by (width of our tracked region / 400). Our one
  addition: within ~30 px of the picture border the field fades to the coarse
  placement, because our snouts reach the frame edge and DeepFlow was 15 px
  wrong there. Runs after Enter for all sessions (about 1 s per session);
  `n` previews it in the registered view. `--no-nonrigid` switches it off.
- **Checking**: `v` registered view, `n` non-rigid on/off in it, `g` / `G`
  overviews. After Enter: `roi_qc/<animal>.png` (every session moved onto the
  baseline session) and `roi_qc/registration.csv`.
- **Points**: one grid (9 px) in baseline coordinates inside the tracked
  region. `facerhythm/point_grid.npz` holds `grid`, `points_px` (where each
  grid point sits in this session), `grid_index` (which grid points were inside
  the picture and tracked, in the order of the spatial factor), `transform`
  (coarse) and `placement` (method used). Under half in view = refused.
- `roi_polygons.json`: `ROI_0` / `ROI_1` as placed (coarse), plus `shared`
  (baseline, margins, transform, clicked landmarks, registration).
- Selecting sessions: `--animal NAME` (repeatable), `--drawn-only` (the 11
  animals that had ROIs), `--pattern`. `prepared_sessions.txt` accumulates.

Commands:

    conda activate face_rhythm
    python prepare_sessions.py --root "<202604-BiPOLES>" --drawn-only
    # then on Kempner (copy the scripts and prepared_sessions.txt there first)
    ./run_facerhythm.sh --animal M445 --redo

Editor workflow as of the evening of 2026-12-03 (Shun's request: no explicit
baseline session, see the warp before committing, buttons):
- Button panel on the right; every button shows its key.
- Draw the outline and place eye + nose in any session. The first session
  with two landmarks is what the others are lined up to (no `b` key any more).
- In another session: place eye + nose (needed only in an animal's first
  session), press `a` ("apply here"): coarse placement, then the fine
  (non-rigid) warp, and the outline is DRAWN through that warp. `A` does the
  rest of the animal.
- Outline edits made in a warped session are mapped back through the warp
  into the one shared outline, so they appear in every session.
- `n` switches the fine warp off / on for one session (saved, respected when
  preparing). Moving a landmark makes the fine warp stale until `a` again.

Tests (headless: simulated mouse / key events, output to a scratch folder):
- Made-up animal = M445's reference picture 5% smaller, turned 5 degrees,
  shifted, plus a smooth 5 px bend. Grid-point error: landmarks only median
  6.3 px (95%: 10.1); with the non-rigid step 0.2 px (95%: 0.7).
- Real pictures (middle frames): 3 further M445 sessions and SL478 by eye +
  nose landmarks read off a picture; the eye lands on the same spot in the
  check sheets (`examples/check_sheet_*_test.png`).
Not tested: the live window with a real mouse, a full run over all animals,
`--redo` on Kempner. Analysis code does not use `point_grid.npz` yet.

## Factor video (added 2026-12-03)

`frh.make_factor_video(session_folder, factor, trial_number=..., duration_s=20,
speed=1.0)` writes an mp4 to `facerhythm/visualizations/`: face video with the
tracked points (size = loading on the factor, brightness = factor activity)
next to all factor time courses with cue and outcome lines. Last cell of
notebook 02. Runs on the Mac from `facerhythm_results.npz` plus the original
avi; uses ffmpeg, about 30 s to render 20 s. Points are drawn at their resting
positions because per-frame positions are deleted after the cluster run. Frame
seeking was checked to be exact on 31 consecutive frames of one M445 session.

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
  contains `unclamp`, `ctrl`, `control` or `bringback` (any case; bringback added 2026-12-03) has every trial labelled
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

## Matching factors across sessions (03_match_factors.ipynb)

Each session's TCA is fit on its own, so factors are paired up afterwards
(`frh.load_factor_sets`, `frh.match_factors` in `pyNeuroDAP/facerhythm.py`):

- Factors go onto the shared point grid via `point_grid.npz` (`grid_index`);
  points a session lost off-screen are NaN and left out of every comparison.
- Similarity of two factors = cosine of their face maps (x and y loadings,
  over the points both have) x (1 + r) / 2, r = correlation of log spectra.
  A plain cosine of the spectra was ~0.95 for almost any pair; with it, ~25%
  of factors changed group when matching started from another session. With
  the log-spectrum correlation, ~5% did.
- Consensus: start from the medoid session, Hungarian-match every session's
  12 factors to 12 templates, average, repeat until nothing changes
  (14 passes for 257 sessions; ~2 min plus ~1 min to load over the network).
- Synthetic check (real factors shuffled, lognormal noise, up to 30% of the
  face removed): 99-100% assigned correctly.
- Result on all 257 sessions (Dec 7): 10 of 12 templates are stable (>0.87).
  Templates 5 (6.5 Hz) and 7 (60 Hz) are not (~0.57): both peak near lick
  rate, load on the same area and have the same post-reward time course, so
  they look like one licking movement that some sessions split in two.
  Template 9 (around the eye) is found well only in M431, M445, SL479, SL481.
  Templates 1 and 10 load mostly at the rim of the tracked region and 3 is
  broadband up to 60 Hz: possibly tracking artifacts.
- Output: `factor_matching/factor_matching.csv` (one row per session factor,
  with similarity and runner-up) and `factor_templates.npz`.
