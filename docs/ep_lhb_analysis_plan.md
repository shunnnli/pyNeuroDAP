# Does EP→LHb balance track the response to an EP cue or its recent change?

**Study design and implementation notes** · Companion to [Shun_dmd_analysis](../notebooks/Shun_dmd_analysis.ipynb) and the [H6 notebook](../notebooks/EP_LHb_H6_outcome_feedback.ipynb). The planning counts below describe the earlier saved outputs. See the [executed results and reproduction instructions](../scripts/ep_lhb/README.md) for the current filters, counts and limitations.

## Two claims to keep separate

1. **Circuit function.** Can the same EP cue retrieve an established DA response while the sampled synaptic balance indicates an ongoing correction? This can be tested with terminal snapshots and longitudinal DA.
2. **Individual transitions.** Does the population of input signs change enough that fixed-sign inputs cannot explain the observations? The answer depends on what could have changed in sampling, detectability, and recruitment. Even a positive result for the first claim leaves the second open.

| Analysis | Questions combined | Most discriminating observation |
|---|---|---|
| A. Retention and reversal | Previous-session carryover, same endpoint approached differently, early reversal, stable learning | After a contingency change, the DA response still resembles the previous contingency while synaptic bias already favors the new one. |
| B. Hotspot strength | Within-cell peak SI, agreement and DA correlates | Strong sites preferentially track recent DA slope and weak sites preferentially track signed DA amplitude. |
| C. Necessity of sign changes | New test for competing fixed-sign accounts | The fixed-sign model fails even after allowing the largest defensible amount of differential detection and changing input composition. |
| H6. Outcome feedback | Separate analysis that uses all eligible behavioral trials | Outcome activity predicts the next EP cue beyond cue history and state, and its recent history predicts the terminal slice measurement. |

**Priority.** Start A and the observation checks for C together. B depends on reliable signs and a definition of strength that is independent of the scoring noise. H6 can proceed on unpatched sessions once the trial chronology is validated.

## Inputs and design decisions

The current analysis uses the Neurobio mount. Paths below are relative to `Project valence`. Omissions were randomly scheduled before the trial independently of licking. Preserve all eligible trials when comparing delivery and omission. The current exports identify non-delivery from behavioral flags and recorded events.

| Source | Planned use |
|---|---|
| [Whole-cell paper script](../../NeuroDAP/Paper/Shun_figure_patch.m#L33) and [cell analysis](../../NeuroDAP/Shun_analyzeCellEI.m) | Reproduce the isolated-current cohort from `Patch/Combined/combined_cells_20250722.mat` and check endpoints against `Results/Summary-LastSessions/20250702/DAtrend_20250702_stim-withLick.mat`. |
| Combined longitudinal behavioral datasets | Start from saved sessions and trial streams for A and H6. Check coverage against the [OptoPair example](../../NeuroDAP/Paper/Shun_figure_OptoPair.m#L265) and recording folders. Keep mice without a patch for behavioral estimation. |
| [DMD notebook](../notebooks/Shun_dmd_analysis.ipynb) | Link `Patch/from_DC_PLOM` and `Recordings/202606-Photometry-DMD` by animal and patch day. Use only nominal −35 mV maps for DMD. Defer other DMD holding potentials. |

**History varies across mice.** Search all recording folders by exact animal ID. Keep original session names and reconstruct chronological order, contingency, previous contingency, days and sessions since each reversal, previous training exposure and last available pre-reversal DA. Resolve same-day order against timestamps and combined tables. Flag missing sessions and ambiguous labels. Never assign a standard training history to all reversal mice. Show this history beside each terminal measurement. Match on prior experience where possible and limit comparisons to the overlap.

**Stopping rule.** Training lasts at least **15 minutes**. Assume practical stopping times are independent of the DA trajectory conditional on logistics. This assumption applies to the endpoint only. Training history and assay assignment can still differ systematically. Record elapsed training time, trial counts, EP exposures and time since the last eligible cue separately. Check short or truncated files against actual session times. Compare earlier DA and performance across shorter and longer sessions within each direction. Repeat comparisons over common durations if stopping appears informative. Slice preparation followed promptly. Use recorded delays descriptively when available and leave undocumented cell times missing.

## A · A trajectory test using one terminal observation per mouse

### Establish the reference for each observable

- **DA level.** Keep [the paper's](https://doi.org/10.1101/2025.07.23.666367) signed cue amplitude primary. [getAmplitude](../../NeuroDAP/Methods/getAmplitude.m) retains the extremum with larger absolute magnitude, choosing the maximum on ties. Distinguish the terminal estimate, session mean and unsigned magnitude |DA|. Verify event windows against outcome onset. Plot the waveform and check mean dLight over 0–500 ms minus the preceding 500 ms, a longer baseline and fitted baseline adjustment. Show pre-cue trends and compare normalization across days. Call a rise or dip evoked only when local baseline and timing support it.
- **DA update.** Reproduce the [performing-trial extraction and five-trial moving mean](../../NeuroDAP/Experiments/Shun_202503_LastSession.m#L266) and [15–40 offset average](../../NeuroDAP/Paper/Shun_figure_patch.m#L386). The inclusive MATLAB indices give up to 16–41 observations. Average all 26 slopes per mouse. Sort three k-means centers and compare the middle group’s cell SI distribution and CDF with random controls. Test literal lengths 15 through 40 separately. For the matched comparison, use the first 15 of the final 20 raw EP-only trials for trend and the last five for level.
- **DA polarity and progress.** Report the signs of both the paper metric and baseline-relative response. Estimate progress between old and new reference responses from independent sessions when distinguishable. If punishment attenuates a rise toward zero, there may be no negative crossing. Restrict crossing analyses to well-supported opposite-polarity references.
- **Synaptic bias.** Positive denotes relative inhibition onto LHb. Use the whole-cell peak index and summed DMD peak contributions defined in B. Average cells within mouse and report each assay's departure from its own controls alongside physical zero. The updated DMD random reference contains five retained mice. Treat it as uncertain. Analyze both reversal directions separately before aligning the direction of change.

### A1 · Does yesterday's response survive into today?

The reset section of [Shun_figure_OptoPair.m](../../NeuroDAP/Paper/Shun_figure_OptoPair.m#L262) requests separate sessions, but groups them by task before constructing neighbors. Consecutive entries can skip an intervening contingency. Its inclusive end−10 through end range gives 11 prior trials. Rebuild true chronological neighbors by mouse and session time before labeling reward→reward, punishment→punishment and both reversals. Flag absent sessions. Verify actual exposure histories, including prior pairings on the patch day. [combineTraces.m](../../NeuroDAP/Methods/combineTraces.m#L104) uses substring event matching. Audit matches to Stim and keep EP-only distinct from other light events.

Compare the previous terminal level with the **first cue before any new informative outcome**. Where Pair came first, the first EP-only trial may already follow feedback. Separate those cases and use the first few trials as a precision check with prior outcomes recorded. Test whether the previous endpoint improves prediction over a model with previous and current contingency, gap and mouse-specific response scale. Use within-mouse fluctuations and a matched nonadjacent previous-session control to guard against stable mouse differences. If histories are sparse, report the four transition types descriptively.

Carryover is expected under both a retained-value model and many single-state models. It establishes the time course of behavior. The location of the retained memory requires A2 and B.

### A2 · Which quantity explains the terminal sign?

Compare the following preselected predictions of terminal sign on the same held-out mice, with a shared adjustment for task or reversal direction when supported. Use the whole-cell cohort as the primary test. Plot continuous estimates with uncertainty.

| Account | Prediction at the same final DA level | Prediction on a well-learned plateau |
|---|---|---|
| Static response | Similar sign despite different histories | Bias scales with persistent DA level |
| Recent correction | More inhibitory bias when arriving from below, more excitatory from above | Bias approaches the control distribution even when DA remains large |
| Both | Direction still matters after conditioning on level | Some bias persists in proportion to retained DA |
| Shared state or measurement | The association is explained by pre-cue baseline, engagement or response definition | Similar trends appear before stimulation or in matched control windows |

A useful model is a circuit that retains a fraction of its previous state. If the next response is approximately the retained part plus a correction, the correction needed to sustain a plateau grows with the amount forgotten. Thus persistent bias on a plateau can be evidence for ongoing maintenance. Compare a slope-only predictor with level-only and level-plus-slope predictors. Estimate per-trial retention from longitudinal data independently of the slice outcome if feasible. Overnight retention and per-trial retention have different time units.

For the matched-endpoint contrast, find mice with overlapping endpoint uncertainty and opposing trends within task where possible. Show the raw trajectories. Let a continuous model with noisy DA predictors carry the inference. A slope computed from the same noisy endpoint can create apparent differences through regression to the mean. Use disjoint windows and simulations under the static response model with the observed trial counts. Compare prediction errors within held-out mice and report uncertainty on differences.

The middle cluster provides a relative stability criterion. Equivalence to random controls and return to a learned plateau each require stronger evidence.

### A3 · How does the amplitude window affect the reversal interpretation?

Fit OLS with mouse-level cross-validation and compare ridge predictions using the same folds. Display standardized coefficients from a joint model with bootstrap intervals stratified by task and reversal. Rebuild the rising/falling matches using each slope definition independently. In the stable-versus-random comparison show cell SI distributions, CDFs and total absolute peak magnitude.

Scan amplitude and chronological slope within the same windows in one-trial increments. For whole-cell recordings use lengths 10–40 and offsets 0–20. Plot Spearman correlation, nominal p and held-out error relative to contingency alone. Show available mice and a fixed cohort with at least 60 trials. Use a joint permutation check for searching across windows.

For the DMD timing analysis, limit windows to the final 31 trials. Compare available mice and seven fixed mice separately for strong and weak deciles. Compare raw DA with the S14-style smoothed moving window. A8 aligns DA and the three synaptic measures to the new contingency and checks the prior sign. A mismatch at sacrifice leaves the ordering of changes unresolved.

## B · How does strength relate to hotspot sign and DA?

**New question.** Does apparent balance reflect weak transmission, individually balanced sites, cancellation among strong opposing sites on one cell, or opposite biases across cells? These are different circuit mechanisms and can all yield the same mouse average.

### Measurement definitions

**Whole cell.** Set I and E to the magnitudes of the isolated IPSC and EPSC peaks. Compute S = (I − E)/(I + E) per cell as in the [paper analysis](../../NeuroDAP/Paper/Shun_figure_patch.m#L69), then average by mouse. Compare with the ratio of sums. Test S against signed DA trend and total peak magnitude T = I + E against the magnitude of the underlying trend. Compare the signed difference I − E and a joint I, E model to see if either current explains both associations. Model slope uncertainty because noisy sessions inflate absolute slopes. Check recording quality and recruitment. Reserve conclusions about learning for effects corroborated by a behavioral measure such as anticipatory licking.

**DMD at −35 mV.** Use the [notebook's](../notebooks/Shun_dmd_analysis.ipynb) peak-based synaptic contribution as the primary measure. Each retained final hotspot contributes one mean trace across eligible repeats. Use the pre-stimulus median correction and the sum of the signed maximum and minimum averaged locally over 1 ms each in the 5–50 ms window. Verify the precise implementation against `get_synaptic_peak` before reproducing the saved output.

| Quantity | Definition | Question |
|---|---|---|
| Net peak qᵢ | `peak_amplitude_pa` in pA | How large is this site's net response and which way does it point? |
| Absolute sampled drive W | Σ abs(qᵢ) across retained sites of a cell | Could a balanced cell still have large opposing currents? Report site count and mean absolute peak alongside W. |
| Contribution cᵢ | qᵢ / W, with `CONTRIBUTION_METRIC = "peak"` | How much does this site contribute to the cell's signed balance? |
| Balance B | Σ cᵢ | Does strength-weighted bias track DA? |
| Inhibitory fraction | Fraction of sites with qᵢ > 0, propagating uncertainty near zero | Does the mix of signs also change when each site counts equally? |

Contribution retains relative size. Doubling all currents leaves it unchanged. Keep raw pA for absolute strength and treat zero or poorly resolved W as indeterminate. W depends on sampled area and yield and cannot reconstruct isolated I + E. The notebook's separate `hotspot_sign` defaults to AUC and its peak option uses another normalization. Explicitly distinguish these from `peak_contribution`. Audit disagreements with the peak sign score on matched windows. Treat charge as a waveform sensitivity check only.

**Freeze the near-final quality filters.** Record the effective settings and exclusions with the first cohort table. Reconcile the initial two-sweep cutoff and later one-sweep setting, evoked detection, depth ≥ 2, series-resistance rule and SL448 exclusion against the saved results. Report how many sites support independent ranking and scoring. A single surviving sweep cannot establish repeatability.

### B3 · What signs do strong and weak hotspots have?

Show paired cell estimates of peak hotspot sign in the top 20%, intermediate 40–60% and bottom 20% of absolute contribution rank. Plot signed contribution values separately from magnitudes relative to the cell maximum. For the continuous profiles, scale absolute contribution by the strongest site in the same cell. Check agreement with the sign of summed peak contributions including the focal site. For agreement use the configured AUC sign and group by task, DA amplitude relative to task, rising versus falling DA and slope toward versus away from the current contingency.

### B4 · Do strong sites track slope and weak sites track amplitude?

Use odd and even repeats to rank and score independently, then swap. Compare all three strength groups using the same whole-cell denominator for held-out currents. Average within cell and mouse. Contrast paired Spearman correlations, resampling mice jointly. Check wider tails and repeat coverage. Compare equal-mass rank deciles, ordered versus random site removal and individual profiles for opposite versus matching DA signs. Split fractional boundary sites across bins to retain sparse maps. Use exact rank permutations and Holm adjustment within each family. Compare the ten-decile profile with whole-site tail estimates. Evaluate continuous DA predictions from the three specified ranges with mouse-level cross-validation. Negative associations for both tails cannot establish preferential positive encoding.

## C · Can fixed-sign inputs explain everything that was observed?

Define the target as a sustained change of the same input's expected postsynaptic net current across a fixed zero, at matched voltage and time window. A change in one sweep, release failure, a switch between peak and charge, or a change in which inputs dominate a cell need not meet this definition.

**Why even equal hotspot yield is insufficient.** Imagine 50 permanently inhibitory and 50 permanently excitatory inputs. Suppose one history brings 40 inhibitory and five excitatory sites above threshold, and the other brings 21 inhibitory and 24 excitatory sites above threshold. Both maps contain 45 detected sites. Their inhibitory fractions are 89% and 47% with zero sign changes. This deliberately constructed example shows why the most useful extra measurement is the sign-specific chance that a weak input enters the map. Ask whether selection that large is compatible with the recorded sweeps.

### Three nested challenges

| Challenge | What can vary under fixed individual signs? | What the comparison can establish |
|---|---|---|
| Magnitudes only | E- and I-dominant sites strengthen or weaken, with all identities observed accurately | A reliable sign-fraction difference challenges this restricted account |
| Magnitude plus observation | Magnitude changes affect detection, failure, site merging and classification | Test whether a fixed latent sign distribution generates the observed joint counts, strengths and sign summaries |
| Composition also changes | Recruitment, silence, cell sampling, bouton turnover or cohort differences may vary freely | Unpaired endpoint distributions alone admit a fixed-sign explanation |

### C1 · Is a final hotspot compatible with one bouton?

First reuse the existing cell-matched comparison of hotspot peaks with spontaneous miniature events, including the notebook's application of the same event detector to evoked and spontaneous windows. Compare distributions within cell and polarity. Check spatial duplication, neighboring responses and parent versus child responses where available. A mixed parent may resolve into opposing children. Repeat B and C in a spatially isolated, reproducible subset and report selection losses.

If enough identical repeats are available, adapt the [Kim et al. (2022) co-release checks](https://pmc.ncbi.nlm.nih.gov/articles/PMC9056948/). At each site compare joint detection of inward and outward components with the product of marginal detection probabilities. Compare component amplitudes conditional on detection of the other component and correlate magnitudes across all sweeps and successful sweeps. Use within-site shuffled repeats and matched baseline windows to check noise and component overlap. Flag insufficient trials, drift and weak component separation. These tests address coupled release. Similar miniature sizes or coupled release alone cannot count boutons or establish a learning-induced transition.

### C2 · Why retain attempted locations that failed detection?

**Use them only to test selection.** A and B use accepted final hotspots for DMD. An attempted location without a detected response provides evidence about what passed through the search procedure. Its bouton count and sign remain unknown. A release failure on one repeat of a confirmed hotspot is a different observation.

1. Count illuminated locations, detections, subdivisions, retests and final acceptances by mouse, cell and search level, including zero-yield maps. Match coverage, settings, depth and number of sweeps. Keep an unvisited child separate from a tested location. Avoid counting parents and children as independent candidate boutons. If the search stopped after a weak coarse response, the finer sites were never tested.
2. Compare response statistics near threshold and repeat consistency across histories. Calibrate detection and sign error by adding measured positive and negative waveforms of varying size to matched pre-stimulus noise and replaying the recorded criteria where possible. Failed locations may contain real subthreshold responses. Do not assume pure noise, impute zero current or assign them a sign.
3. Compare the sign-dependent loss required by the fixed-sign explanation with what the measured noise, thresholds and search histories allow. Detection of a waveform of known size can be calibrated. The number and sign of silent inputs remain assumptions. If failed searches are incomparable, report a sensitivity range and keep the accepted-site analyses intact.

### C3 · Challenge fixed signs with the full pattern

Simulate fixed signs with history-dependent magnitudes, release failures, detection and sign uncertainty. Require joint agreement on yield, ambiguous fraction, reproducible positive and negative counts, magnitude by sign, cell balance, rank contrast and between-mouse spread. Compare held-out mice when possible. Report the smallest differential detection or composition change that reconciles the groups. Improved prediction after adding switches alone cannot identify an actual switch. Repeated traces can reveal within-recording instability but never follow a bouton through behavioral reversal.

### A conditional lower bound

For a common, well-defined population of sites, let [L_R,U_R] and [L_P,U_P] bound the **true** inhibitory fractions under the two histories, allowing for sampling uncertainty, possible sign errors and missing sites. If the denominator were known and there were no sign errors, assign every unknown site first to excitation and then to inhibition to obtain the extreme fractions. Include uncertainty at the mouse level. On a matched population with well-defined binary signs in both conditions, the smallest required fraction of different signs is bounded below by

**max(0, L_R − U_P, L_P − U_R).**

This statement requires a common underlying population or exchangeable assignment to histories with the same weighting and defensible bounds on differential observation. The two reversal directions also differ in prior training. Even under exchangeability, a difference in counterfactual endpoint signs does not date an actual transition to the final reversal session. For a before/after claim one needs the starting distribution for the relevant prior history. Where no defensible denominator or comparability bound exists, show the range of assumptions under which the bound becomes positive, including the zero case.

Use the notebook's existing marginal bounds only as an idealized reference. In its saved section 5 the reward–punishment difference is about 41 percentage points with equal cell and mouse weighting versus about 5 points pooled. These refer to different target populations. Neither number is a measured switching rate. A null that freely changes which fixed-sign sites enter the observed sample can always fit two independent sign histograms.

## Figure sequence

1. **Retention and correction** — true session boundaries, trajectories with comparable endpoints, plateau estimates, old-like DA versus new-directed bias at reversal.
2. **Where the bias resides** — isolated current strength, cancellation within and across cells, independent strength-rank contrast, and directional predictions for strong versus remaining inputs.
3. **How much can selection explain?** — acquisition denominators, reliability, joint fixed-sign predictions and conditional lower-bound sensitivity.

Keep [H6](../notebooks/EP_LHb_H6_outcome_feedback.ipynb) independent of these figures. Use all eligible unmanipulated opto-pairing mice, physical delivery times and amounts, and genuine EP-only and Pair omissions. Test whether outcome DA predicts the next cue beyond experienced outcomes and whether omission effects follow the expected valence. A positive feedback result alone cannot identify the synapse that changed.


### Consecutive EP-only intervals in D3b

Calculate the current minus preceding signed MATLAB stimulation-stage amplitude within session. Preserve every intervening cue in order and require unbroken trial and clock links. Separate the preceding probe’s outcome from strictly intervening deliveries, omissions and neutral tones. Compare intervals with and without omissions at matched cue order, previous outcome and session. Short and long intervals may occur in different behavioral states.
