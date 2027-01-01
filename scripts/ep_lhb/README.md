# EP→LHb sign and dopamine

These five executed notebooks use the [study design](../../docs/ep_lhb_analysis_plan.md). Each Markdown section states a hypothesis, prediction and readout. The results are exploratory. The terminal observations are cross-sectional.

## Results worth inspecting

| Notebook | Main observation | Qualification |
|---|---|---|
| [A · DA trajectories](../../notebooks/EP_LHb_A_trajectory.ipynb) | In 34 mice, adding the average trend over MATLAB offsets 15–40 lowers held-out SI error from 0.301 to 0.270. Stable mice contribute 82 cells with mean SI 0.037, compared with 0.050 in 28 random-control cells. | Including contingency, reversal and their interaction changes the baseline MAE to 0.251. Adding the MATLAB trend gives 0.263. No temporal association survives the whole-cell window search. |
| [B · Hotspot strength](../../notebooks/EP_LHb_B_hotspots.ipynb) | Intermediate inputs have the lowest held-out slope error (0.0387). | Strong and intermediate slope correlations are both .745, with Holm p = .104 across six comparisons. |
| [C · Fixed signs](../../notebooks/EP_LHb_C_fixed_sign.ipynb) | Signs taken from successful sweeps only. The share of inhibitory-dominant responding sites differs by 36% of sites between the high and low slope thirds. Inhibitory event rate rises with DA slope (ρ = +0.88). | The mouse-bootstrap interval for the group difference includes zero (−4% to +71%). If both groups sample one fixed population, 36% of sites switched, but total responding sites per spot also rise with slope, which suggests new sites more than switched ones. |
| [D · Mini events](../../notebooks/EP_LHb_D_mini_events.ipynb) | With matched detection, the median hotspot-to-spontaneous peak ratios are 0.96 inward and 1.13 outward. | The 1.5-fold margin is supported for the mouse median. Background activity and sparse repeats limit inference about individual release sites. |
| [H6 · Outcome feedback](../../notebooks/EP_LHb_H6_outcome_feedback.ipynb) | Of 10,596 candidate EP-only intervals, 9,416 have complete classified histories. DA change averages −0.253 when puff deliveries outnumber omissions and −0.004 when water deliveries predominate. | Few intervals have more omissions. Matching cue order, session and previous outcome gives uncertain omission effects. In 7,481 adjacent delivered-outcome pairs from 41 mice, feedback reduces held-out error from 1.228 to 1.222. |

Across 112 session boundaries from 29 mice, the prior terminal response modestly improves first-five forecasts. Only four boundaries lead from punishment to reward. The middle slope cluster is a descriptive stability criterion. Overlap with random controls cannot establish equivalence or a return to baseline.

SL468 and CM023 have old-direction DA in both sessions and new-direction DMD balance. SL468 has four sites on one cell. CM023 depends on the DA measure. CM030 and CM028 show the opposite pattern by signed peak. CM028 retains negative baseline-relative DA. Terminal snapshots leave the order of changes unresolved.

### Reading the updated plots

- **A4–6.** OLS is the main prediction model with ridge as a sensitivity check. A5 rebuilds matched pairs for each slope definition. A6 uses the original MATLAB plotScatterBar on total peak magnitude. Stable cells average 560 pA and random cells 630 pA. Whiskers describe cell variation around the mean. The notebook separately reports mouse-bootstrap intervals.
- **A7.** The DMD terminal heatmaps vary window length at the endpoint and use Holm correction across 440 decile tests. A7f compares available and fixed cohorts for the three strength groups. A7g maps end offsets and deciles separately for 10- and 20-trial windows.
- **A8.** Run 1,000 seeded random repeat partitions per stimulation level using the retained waveform cache. The heatmap reports the percentage of splits with new-direction bias in each band for ten mice. All ten have paired DA. Of six retaining old DA polarity, CM023 and SL468 favor the new task on at least 95% of splits in every band. The companion plots use mean signed contributions across splits.
- **B3–4.** Rank absolute contribution within each cell. Strong covers the top 20%, intermediate the 40th–60th percentiles and weak the bottom 20%. Fractional rank overlap handles sparse cells. The two gaps remain in the total absolute current. B3a uses peak SI. For paired DA analyses rank and score on opposite sweep halves. B4a uses `trial_length` for the terminal DA slope in both the band scatters and decile plot. Mean signed DA uses up to 20 terminal trials. B4e predicts DA with OLS.

### Default site table

- Notebooks A–D read hotspots through `retained.py`, which follows one pipeline (`unified.py`).
  1. **Preprocess.** Each sweep minus its median over −30 to −1 ms, then a 1 ms boxcar, levelled once more so the smoothed baseline median is exactly zero. Selection and every value read this array.
  2. **Hotspot versus null.** Unchanged: the source call on the mean of all sweeps. `sites.csv` and `qc_hotspot_trace_cache.pkl` stay as the all-sweep inputs.
  3. **Kept sweeps.** A sweep is retained when its outward or inward peak in 5–25 ms exceeds the 90th percentile of the no-stimulus peaks (65–100 ms) pooled over the hotspots of its map, per direction. A crossing that follows a crossing of the same cutoff in −10 to 0 ms counts only when the response still exceeds the cutoff after the sweep is re-levelled on its median over −2 to 0 ms, that is, when it is a separate peak. A hotspot needs one retained sweep.
  4. **Values.** I and E are the largest outward and inward sample of the retained mean over 0–50 ms, and the net peak is the largest plus the smallest sample over 5–50 ms. Peaks are single samples because the boxcar has already averaged over 1 ms. SI is (I − E)/(I + E) and contribution is the net peak over the summed absolute net peaks of the cell.
- 1,618 of 1,987 hotspots and 4,634 of 19,271 sweeps remain, in 45 cells and 15 mice. `retained_trace_cache.pkl` holds the preprocessed retained sweeps.
- Strength is the within-map rank of I + E on those sweeps. Ranks and scores use the same sweeps, with no repeat split. Weak, intermediate and strong are ranks 0–20%, 40–60% and 80–100%.
- SL457 cell 10 is excluded at the source by its depth marker (fast spontaneous transients in 20% of its no-stimulus windows). Until the exports are rebuilt from the drive, the local tables in `Results/ep_lhb` have that cell removed by hand; the untouched copies are in `Results/ep_lhb/with_artifact_cells/`.
- Notebook B's percentile detector analysis (`sweep_audit` with `method="percentile"`, `sweep_ranking.run` with `percentile`) notebook C's percentile success classification and the H6 generator (`virtual.py`: hits, event lists and the values of virtual sweeps) follow the same rule. The 2 SD rule keeps its own levelling and source measurements, as do the all-sweep and split-repeat analyses. `release_bands.py` still counts plain crossings on all sweeps.
- Rebuild order after `dmd_source.py`: `sites.py`, `replay.py`, `minis.py`, `retained.py`, then the notebooks. `unified_check.py` holds the side-by-side comparison of the variants that led to this choice.
- The observations table above and the B3–4 notes predate this rule. The notebooks hold the current numbers.

### C · H4d–f and H6

- `crossing.py` rebuilds each site's peaks from its QC sweeps, reruns the H4b minimum-crossing fit, and holds the hierarchical bootstrap (H4d), the split-repeat control (H4e) and the known-switching injection (H4f). `crossing_plots.py` draws them.
- `virtual.py` is the fixed-sign generator of H6: latent inputs estimated from each site's detected events, same-cell baseline as background, three nulls with zero true switching, predictive checks, and the recovery runs. `virtual_plots.py` draws them.
- Draws are seeded (`crossing.SEED`) and cached in `Results/ep_lhb` as `C_H4d_*`, `C_H4e_*`, `C_H4f_*` and `C_H6*` tables, each with a JSON fingerprint of its inputs and settings. A changed input or setting recomputes the table, which takes about 35 minutes in total on 11 cores. The 7,000 null experiments are 15 of those.
- Synthetic checks are in `tests/test_ep_lhb_crossing.py`.

## How the files fit together

- Whole-cell peak magnitudes use the same NeuroDAP `getCellStats` and `changeIncluded` convention as [Shun_figure_patch.m](../../../NeuroDAP/Paper/Shun_figure_patch.m). `getAmplitude` picks the signed extremum with largest absolute value. Every performing-trial amplitude was verified against the DAtrend archive. A separate comparison removes SL253 and SL254, whose Stim labels conflict with the cue flags. The Analyze flag is retained for audit. No slice is moved to an earlier training prefix.
- The inventory uses both summary and recording folders, including Other opsins and Other recordings. It joins combined-file session labels to recording names and uses acquisition timestamps to order same-day sessions when available. Unknown tasks stay unknown. The nominal reversal list follows the paper. SL044 has unresolved day codes and SL253 has a previous random session in the inventory. Recording minutes are an exposure proxy. Cell-specific recording delay was unavailable.
- The DMD extraction reuses selected code cells by stable ID from the trusted [source notebook](../../notebooks/Shun_dmd_analysis.ipynb). Nominal −35 mV only. Sweep QC uses the smaller of fitted and header Rs ≤30 MΩ and two initial sweeps. The later evoked filter uses the source charge criterion, followed by depth ≥2. B3a uses the source peak sign option. Other sign profiles use the configured AUC ratio. Contribution uses net peaks. The updated retained sample has 2–10 sweeps per site across 2,019 hotspots, 47 cells and 15 mice. Reward contributes 572 sites, punishment 375 and random controls 1,072. CM028 contributes 201 reward sites and 40 patch-day EP-only trials. The DMD group comparison and paired analyses use ten nonrandom mice. The source excludes SL448, SL469 lacks an analyzed DMD table and SL458 has no retained hotspot. B3b and B3c use the source hotspot_sign over 5–50 ms. B3a computes the peak index over 0–50 ms. B4 uses odd/even repeat splits.
- Search attempts are unique illuminated coordinates per acquisition search and depth. Repeated visits count once, including those with no online positive. The 19,048 attempts represent adaptive maps. They are not independent synapses. Replay uses 55–100 ms control windows and observed waveforms, so it addresses offline detection conditional on acquisition. The fixed-sign construction is a feasibility example. A calibrated joint generative model for hidden contacts and adaptive recruitment is still unidentified.
- H6 uses the longitudinal combined archive, terminal combined archive, and paired DMD patch and immediately preceding sessions. It uses exact event labels, trial identifiers and cue clocks. Unresolved segments require at least two consistent matches to an independently labeled event. SL468 has 39 usable Stim-only traces and 40 labels. Its ordered traces enter A and B, with no inferred individual trial links for that segment. For CM023 the acquisition folder takes precedence over an abbreviated internal name.
- Omissions were scheduled randomly in advance. The exported trials used here identify non-delivery via task flags, zero amount and absent physical event. Assignment itself is not separately verified. Missing scheduled times prevent an omission-aligned DA analysis. Delivered events use water and air-puff times from behavior MAT files and amplitudes from the corresponding event-aligned traces. The analysis keeps nonperforming trials wherever present. An acquisition export can already have removed trials.
- The conservative H6 filter sets aside the paAIP2, LHbChR2 and LHbWiChR cohorts and SL448 based on folder labels or source exclusion. Actual manipulation status on every session remains unverified. An expanded comparison is included. SL064 P3 has opposite-valence outcomes on over 80% of EP trials and is excluded by a 20% session threshold. That threshold, the five-omission sensitivity, ranking splits and five-minute history scale are analyst choices. Estimates across small groups and numerous comparisons are descriptive.

## Reproduce

The notebooks can be viewed with their outputs or rerun from the local cache. The original project files and network data are read-only inputs. Generated exports, figures and cached copies use the git-ignored `Results/ep_lhb` directory, including large local map and waveform files. Use the Python environment with NumPy, SciPy, pandas ≥2.2, scikit-learn, h5py, Matplotlib, nbformat, nbclient, a python3 kernel and the repository dependencies. Run from the repository root. A6 requires the adjacent NeuroDAP checkout and uses MATLAB to regenerate its panel when inputs or plotting code change. Set MATLAB_BIN to the MATLAB executable if needed. The figure helpers use Matplotlib 3.7 or later.

```sh
python3 scripts/ep_lhb/run_notebooks.py
python3 -m pytest -o addopts= -q tests/test_ep_lhb.py
```

To rebuild the exports on this Mac with the drive mounted, use the following order. The default root is `/Volumes/Neurobio/MICROSCOPE/Shun/Project valence`. Set EP_ROOT for an alternate mount. MATLAB reads the adjacent NeuroDAP checkout. The DMD source selects the newest results directory for each listed animal, so different versions of the source notebook or drive may change the cohort. Use a clean output directory for a different dataset. Staged MAT files are reused by filename and size.

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
python3 scripts/ep_lhb/inventory.py
/Applications/MATLAB_R2024b.app/bin/matlab -batch "addpath(fullfile(pwd,'scripts','ep_lhb'),fullfile(pwd,'..','NeuroDAP','Methods')); export_cells; export_trials('combined_animals*.mat'); export_trials('analysis_*.mat')"
python3 scripts/ep_lhb/delivery.py
python3 scripts/ep_lhb/dmd_source.py
python3 scripts/ep_lhb/searches.py
python3 scripts/ep_lhb/sites.py
python3 scripts/ep_lhb/replay.py
python3 scripts/ep_lhb/minis.py
python3 scripts/ep_lhb/retained.py
python3 scripts/ep_lhb/run_notebooks.py
```

The execution scripts use local pickle intermediates produced by the DMD source extraction. Use only this project's trusted inputs. The result tables include `whole_endpoints.csv`, `session_pairs.csv`, `A_paper_groups.csv`, `A_windows.csv`, `A_dmd_windows.csv`, `A_reversal.csv`, `B_range_tests.csv`, `B_cell_ranges.csv`, `B_signed_profiles.csv`, `B_rank_profiles.csv`, `B_removal.csv`, `B_range_predictions.csv`, `B_strength_profiles.csv`, `B_paired_tails.csv`, `D_intervals.csv`, `D_exact_histories.csv`, `dmd_cells.csv`, `sites.csv`, `C_yield.csv`, `C_bounds.csv`, `H6_omission_mice.csv`, `H6_prediction_errors.csv` and `H6_terminal.csv`.

## Notebook C · Endpoint mechanisms

Shun_dmd_analysis contains extraction, sweep QC and descriptive spatial and miniature-event checks. B contains input-strength and DA-prediction panels. C combines the switching analyses. The earlier two-parameter held-out models are now in appendix B of C, with output names beginning with `C_predict`.

- H1–H3 use continuous DA, cell-balanced summaries, split-repeat ranks, and actual pixel-box positions expressed in local stimulation-tile widths. The main results are in `C_composition.csv`, `C_correlations.csv`, `C_transition.csv` and `C_spatial.csv`.
- H4 optimizes a balanced transport plan between a compressed random-control population and each recorded mouse. It is a direct feasibility fit. A rule fits when both the current mismatch (pA) and the sign-index mismatch are inside the repeat-half tolerance. `C_transport.csv` reports the joint mismatch ratio, the tolerances, cost components and crossing caps. Missing objectives indicate infeasibility. See `C_calibration.csv` for the alternative distance scales.
- H5 takes each site's sign from its successful sweeps. A sweep is a success if its outward or inward peak 5–40 ms after the stimulus is more than 2 robust SD above the median peak of no-stimulus windows (65–100 ms) in the same map. Sites with at least three successes are kept. `C_success_sites.csv` and `C_success_mice.csv` hold the classifications, `C_success_bounds.csv` and `C_bounds.csv` the switching bounds, and `C_success_sensitivity.csv` the same comparison at other thresholds and success counts.
- `C_validation.csv` compares held-out mouse log scores relative to the shared cell-count model. The sign fractions count positive net peaks, while the current-plane fits define dominance by the larger of the two extrema. The two definitions can disagree near equality.

## Notebook D · Spontaneous events and hotspots

D reuses the source detector on the local baseline pools and compares it with independent, padded windows from the same cells. Run the notebook after `sites.py` and `minis.py`. The opening code cell has a `REFRESH` option for rebuilding the event caches. Select another animal, cell or start time in D1 to inspect the raw samples.

D1b checks prominent unmarked peaks against all eligible recovery windows. D7 fits current and charge against final search depth within mice. D8 compares the three original amplitude estimates and overlays same-cell spontaneous histograms across all sites, depths and strength bands. The strength panels rank on the opposite repeat parity. The source notebook keeps extraction and baseline QC.

Figures, matched window detections, per-cell and per-mouse comparisons, equivalence tests and repeat checks are saved under `Results/ep_lhb/mini_D`. The older feedback tables `D_intervals.csv` and `D_exact_histories.csv` remain in the parent directory for H6.

### After changing a microscope depth marker

A–D read the local sites export. The extraction script executes selected saved cells from Shun_dmd_analysis and reads the depth marker in the newest eligible results folder. Running that notebook interactively does not update the exports. For a depth-only change with the drive mounted, run these commands from the repository root before restarting D.

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
python3 scripts/ep_lhb/dmd_source.py &&
python3 scripts/ep_lhb/sites.py &&
python3 scripts/ep_lhb/minis.py
```

Check the animal, cell, search_idx and final_depth in `Results/ep_lhb/sites.csv` and exclusions in `analysis_log_df.csv`. D invalidates its event caches when these site and QC exports change. Its REFRESH option alone cannot re-read the depth marker. D currently requires one retained map per cell. A BOTH marker can yield two maps and prevent D from running. The current minimum retained depth is 2. The marker selects among available repeated searches. The standard source falls back to the other recording if the preferred one is absent.
