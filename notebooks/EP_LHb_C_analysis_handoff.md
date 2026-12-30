# Implementation brief for notebook C — Can fixed-sign plasticity explain the maps?

Please implement these analyses in `notebooks/EP_LHb_C_fixed_sign.ipynb` in the pyNeuroDAP repository. Preserve current edits and existing analyses. Keep analyses 1 and 3 in H4 immediately after H4c. Put analysis 2 in a new H6 after H5 and before Appendix A. H6 here is a section in C, separate from the behavioral feedback notebook.

## Scientific question

Can we reject a model in which every underlying EP→LHb input retains its dominant sign, even if within-sign plasticity is substantial? The primary question is whether *any* crossing is required. Report the minimum weighted fraction as a diagnostic. A less costly fit with switching allowed does not establish necessity.

These are cross-sectional −35 mV maps. We repeatedly sampled individual coordinates within a session, but did not follow individual synapses across learning. A change in measured hotspot sign, a change in latent expected net current, and a physical bouton switching are three different claims. State the assumptions required to connect them.

## Shared implementation

- Read the current notebook setup and H4b.1 first. Reuse `peak_sites`, `da`, `transport`, the current QC sweep cache, and the code in `scripts/ep_lhb/{sites,organization,switching,switch_transport,paired_cost}.py`. Reconstruct the mean waveform before measuring its peaks. Use the existing baseline, time windows, polarity convention and peak SI definition. Positive SI is inhibitory dominant. Verify reconstruction against the existing unsplit measurements before resampling.
- Use all ranks for the primary analysis. Use M6c as the flexible fixed-sign comparator. Reuse the nested M6 problem in `paired_cost.contrast` and its `allowed_crossing` objective. Minimize opposite-sign transport weight subject to both current and SI tolerances. Keep all M6c options available. No replacement in the primary fit. Use exact tolerances from the current run, approximately 2.43 pA and 0.177 SI. Distinguish infeasible fits from zero. Do not use the energy-minimizing plan's crossing fraction as the minimum.
- Preserve equal mouse, then cell, then site weights. Use the current map compression. Validate against H4b.1 before changing anything. The current reference is 11.1% for SL456 and zero for the other nine DA mice and five held-out controls. Recompute if inputs changed. Never hardcode these results.
- For every section, start with a schematic, then a real or simulated cell example, then individual mice and finally the population. Use short Markdown bullets for hypothesis, prediction, readout, interpretation and limitations. Explain both axes, colors, uncertainty and denominators. Clearly distinguish illustrations and simulations from recordings. Use plots as the primary output.
- The analysis numbers below retain the original discussion order. Analysis 3 includes the split-repeat negative control and the known-switching sensitivity check. The full virtual experiment belongs in H6.

## H4d — Analysis 1. How robust is the minimum crossing requirement?

**Intuition.** If we had sampled a slightly different control pool and obtained different repeats from the same cells, would the apparent need for switching survive?

1. **Schematic and example.** Show pooled controls → resampled maps → fixed-sign and crossing-allowed fits → minimum crossing. Use SL456 and one mouse that already fits, such as SL455. Show the recorded I/E map beside one seeded bootstrap replicate with its fitted minimum. Do not draw arrows that imply observed longitudinal identity.
2. **Run 1,000 hierarchical bootstrap experiments.** In each draw, resample control mice with replacement, then cells within mice. Resample QC sweeps within each hotspot with replacement at the original repeat count. Preserve paired I/E information by drawing whole sweeps. Keep the observed coordinates within a sampled map together. Give duplicate mouse and cell draws unique replicate IDs so grouping preserves their multiplicity. Use one shared resampled control pool for all targets in a draw.
3. Keep every DA mouse's identity fixed for its individual estimate. Resample its cells and sweeps as above. Rebuild maps and rerun only the minimum-crossing optimization. Hold the tolerances fixed first. As sensitivity analyses, repeat with recalibrated repeat-half tolerances and omit each control in turn. For held-out control targets, exclude that animal from the source pool before resampling.
4. **Plots.** Show a distribution per mouse ordered by DA slope, observed dots, bootstrap medians and 95% percentile intervals. Show how often each mouse exceeds numerical zero. Next show the distribution of the maximum across the same ten DA mice per draw and the equal-mouse mean separately. For a population mean interval, also resample DA mice as clusters. Keep the fixed-cohort maximum separate from that population bootstrap.
5. **Interpretation.** Report whether the result is driven by one mouse or one choice of controls. A bootstrap frequency is a stability measure, not a p-value or the probability that switching is real. The estimate is bounded below by zero. Use H6 for a calibrated null test.

## H4e — Analysis 3. How much apparent switching can repeat noise create?

**Intuition.** Two sets of sweeps from one stable recording give us a comparison where no learning manipulation occurred between conditions.

1. **Cell example.** Show a repeat raster or individual traces, two independently averaged halves and their SI for the same spot. Include a clearly signed and a near-balanced example from a well-sampled cell such as CM020 cell 2 or SL455 cell 2. State the reproducible selection criterion. Plot SI in half A versus half B for the full cell and highlight opposite-sign quadrants.
2. Randomly split repeats without replacement 1,000 times per site into balanced disjoint halves. Randomize the omitted sweep for odd counts or alternate which half gets it. Report eligibility, exact ties, low-repeat sites and exclusions. Do not classify missing responses as switches. Check first versus last repeats separately for drift.
3. **Population.** Show sign disagreement by within-cell strength, distance from SI zero and repeat count. Avoid defining strength from the same noisy values used to score disagreement where possible. Use an independent ranking subset or label the dependence explicitly. Average within cell and mouse. Plot individual mice with mouse-level uncertainty. Compare the raw disagreement of identified coordinates with the minimum crossing between half maps fitted using H4. These are different quantities.
4. Half maps have fewer repeats than full maps. Include a matched-count comparison or a repeat-count curve. Do not directly subtract half-map disagreement from the full-map H4 result.
5. **H4f positive control.** Demonstrate on one cell how swapping the relative I/E dominance of known inputs produces a controlled crossing. Start with a simple map-level recovery test at 0, 2, 5, 10, 20 and 30% injected crossing weight. Include unidirectional changes and balanced opposite-direction changes. Track the realized weighted fraction and verify the latent signs. Plot injected versus recovered minimum, then detection frequency versus injected fraction using the null cutoff from H6 once available. Balanced switches may cancel in the population and be fundamentally unidentifiable. Label this as algorithm validation. Repeat with realistic sweep noise and selection in H6.

## H6 — Analysis 2. Can a realistic zero-switching experiment produce the observed result?

**Intuition.** Construct virtual experiments whose latent signs are known to stay fixed. Ask how often sampling, visibility and measurement alone make H4 report at least as much crossing as in the data.

### H6a. Show the generator before testing it

- Draw a simple diagram of latent input → stochastic paired I/E responses → waveform plus same-cell background → detection and QC → H4. Show a single virtual cell beside a recorded cell, including successes, failures, overlapping responses and a weak site whose measured sign differs from its latent sign. Mark the example as illustrative.
- Begin with a control-resampling null with no systematic plasticity. Independently sample source and target maps from a shared population using the actual numbers of cells, locations and repeats. Then add a fixed-sign plasticity null allowing changes in response probability, conditional amplitude and joint I/E occurrence. Finally explore the most favorable plausible fixed-sign parameter ranges. Report each null separately.
- Preserve sign on the underlying noise-free expected waveform, using C's peak definition. Do not force the measured noisy SI to retain sign. Allow within-sign changes and selective loss or emergence. Keep track of latent and detected populations separately.

### H6b. Constrain and validate the virtual experiment

- Use the real experimental design, including task, DA slope, depth, numbers of mice, cells, tested positions, and repeat counts. Use the current DA definition. Do not assume random controls are longitudinal pre-reversal recordings.
- Estimate between-mouse, between-cell and within-cell variation from training animals. Constrain success probabilities, I/E dependence and latency using repeated sweeps and H5. Use D's uncapped same-cell baseline and successful-event amplitudes to constrain noise and event size. Preserve waveform kinetics. Avoid adding spontaneous noise twice. Review extreme baseline artifacts and report sensitivity.
- Apply the actual selection and re-test rules where the source recordings permit. Include locations failing detection. Avoid fixing both the number tested and the final yield when evaluating detection. If an upstream search stage cannot be reproduced, specify the conditioning and vary that unobserved selection separately. H5's three-success criterion and D's mini detector are different from the original hotspot selection.
- Fit on other mice and predict held-out animals. Rotate held-out controls and DA mice. Flag extrapolation to SL456's extreme DA slope. Keep the observed H4 minimum out of parameter fitting. Predefine fitting summaries and independent checks. Show observed values against simulated 95% predictive ranges for sweep successes, amplitudes, latencies, I/E co-occurrence, split-repeat disagreement, detection yield and joint I/E distributions. Avoid treating a failed generator as evidence for switching.

### H6c. Population null test and sensitivity

- Simulate at least 1,000 complete experiments per validated null with fresh randomness, including uncertainty in starting maps and estimated parameters. Repeat the same fitting, tolerance and selection decisions as for the observed statistic. Use a pilot to check runtime and correctness. Increase replicates if Monte Carlo uncertainty affects the conclusion.
- Primary statistic is the maximum all-rank minimum crossing among the ten DA mice because SL456 was identified after examining the cohort. In each simulation take the maximum over the same number of targets. Plot this reference distribution with the observed maximum marked. Report the simulated upper-tail fraction using (1 + number at least as large as observed)/(1 + simulations), its Monte Carlo uncertainty and the null assumptions. Also show the equal-mouse mean, individual estimates and held-out control results as secondary checks.
- Include a known-switching recovery curve using the H4f injection levels, realistic noise and selection. Show how power changes with repeat count, visibility and the direction of switching. Where zero-switching explanations are poorly constrained, report sensitivity across plausible values. Do not present a plug-in simulation as a universal test of every fixed-sign mechanism.
- State whether zero switching is compatible with each adequately validated model. If the conclusion depends on unknown visibility, explicitly say so. A rejection is conditional on the model. A non-rejection may reflect insufficient power. Cross-sectional data alone cannot establish that an identified bouton switched.

## Delivery and verification

- Add reusable helpers under `scripts/ep_lhb/` and synthetic tests under `tests/`. Expose a seed and replicate counts. Cache draws under `Results/ep_lhb/` with input and settings fingerprints. Save per-mouse and per-draw data, diagnostics and figures. Preserve existing H4b subtraction as fixed minus switching allowed.
- Test identical maps, a known opposite-sign shift, no-leakage splits, duplicate resample weights, infeasibility handling, null sign preservation, control exclusion and positive-control recovery. Confirm simulated true switching is exactly zero before adding observation noise under the null.
- Run the affected notebook sections in order and save outputs. Write the interpretations from computed results. Summarize changes, validation failures, runtime, limitations and links to figures. Keep H4 and H6 distinct so empirical robustness can be read independently of generator assumptions.
