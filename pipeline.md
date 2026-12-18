# Study pipeline: ALM–wM2 coordination during Hit and Miss trials

## Study question

The project asks whether coordination between the anterolateral motor cortex (ALM) and whisker secondary motor cortex (wM2) during the delay of a context-dependent whisker-detection task differs between successful Hit trials and unsuccessful Miss trials.

The same Go-tone and whisker-stimulation context is present in both outcomes. A Hit is a lick during the response window; a Miss is the absence of that lick. The comparison therefore tests whether inter-areal coupling is associated with outcome. It does not, by itself, establish that coupling causes success or failure.

## Data selection and preprocessing

1. Inspect the NWB session, trial table, behavior, and neuron metadata.
2. Select Go-tone trials with whisker stimulation and exclude trials marked as containing early licking. Separate the remaining trials into Hit and Miss conditions.
3. Extract spikes from the delay window, 0.2–1.0 s after trial onset (the final 800 ms before the whisker stimulus), and bin them into spike-count tensors with shape `(trials, neurons, time bins)`.
4. Preserve tensor-to-metadata alignment for trial IDs, neuron IDs, areas, and cortical layers. The main statistical analyses use 10 ms bins; exploratory notebooks compare 1, 5, and 10 ms bins.

No whisker- or jaw-quietness criterion was applied to the main preliminary analysis. This matters because movements can affect neural activity and are examined separately in the additional movement analysis.

## Coupling measure

Following the neuron-to-population approach of Bimbard et al., each neuron in a reference area is compared with the population activity of the other area. For each trial, the reference neuron's spike train is aligned to the other area's summed activity after subtracting each population neuron's trial mean. The stPR profile reports the normalized population activity around reference-neuron spikes at different time lags.

The primary coupling-strength measure is the stPR value at zero lag. A positive score means that the other area's population is above its trial-average activity when the reference neuron fires; a negative score means it is below its trial average. The analysis is run in both directions:

- ALM reference neuron → wM2 population
- wM2 reference neuron → ALM population

For each trial, valid neuron scores are summarized by their median. Condition-level coupling is summarized by the median of the trial scores. The median limits the influence of occasional large estimates. Scores are undefined when a reference neuron has no spikes or the reference population is silent; those observations are excluded from the relevant estimate.

Coupling delay can be estimated from the filtered stPR profile as a descriptive center-of-mass lag. Negative and positive values indicate opposite temporal offsets according to the reference-to-population convention. Delay is not the primary outcome in the Hit–Miss tests described below.

## Aim 1: Test coupling against a trial-pairing control

For each outcome separately, compare the observed coupling with a null distribution made by pairing activity from different trials of the same condition. This preserves each trial's within-area activity while breaking the simultaneous cross-area pairing. Recompute the condition-level statistic for many shuffled pairings and calculate a one-sided permutation p-value for coupling above the null.

This test asks whether the observed coupling exceeds the selected mismatched-trial control. It does not prove direct communication between areas; shared task-locked input or movement can also contribute to the observed relationship.

## Aim 2: Compare Hit and Miss coupling directly

Use the per-trial coupling scores from Aim 1 and shuffle their Hit/Miss labels. Each shuffle retains the original number of Hit and Miss labels, so the unequal condition sizes are represented in the null distribution. Compare the observed difference,

`median(Hit trial scores) − median(Miss trial scores)`,

with a two-sided label-shuffle null. Negative values indicate higher coupling in Miss trials; positive values indicate higher coupling in Hit trials.

Test the Hit–Miss difference directly. A significant result in one condition and a nonsignificant result in the other is not, on its own, evidence that the conditions differ. Apply Benjamini–Hochberg correction to the relevant families of tests and interpret adjusted q-values.

## Aim 3: Test reliably selected neurons on held-out trials

To reduce neuron-selection bias, use five-fold cross-validation separately within each session:

1. Build selection sets with balanced numbers of Hit and Miss trials. For each fold, use that fold's selection trials to estimate coupling and choose neurons.
2. Initially require sufficient activity/valid estimates. Explore ranking eligible neurons by median coupling and measure selection overlap across folds.
3. Use reliability criteria to identify candidate neurons: estimates available on at least 70% of selection trials, positive median coupling, and positive coupling on at least half of valid trials. Selection is performed separately by direction and fold.
4. Apply each fold's selected neuron set to its held-out testing trials. Do not use testing outcomes or scores to select neurons.
5. Repeat the trial-pairing and Hit–Miss label-shuffle tests on held-out data, correcting p-values across the specified test families.

The repository's selected-neuron statistical notebook applies this workflow to PG083, PG032, and PG085. 

## Additional and exploratory analyses

- **Whole-area and layer screens:** compare coupling for recorded area pairs and eligible ALM–wM2 layer pairs across sessions. Layer eligibility depends on the minimum neuron counts configured in the notebook.
- **Movement analysis:** compare delay-period movement between outcomes and test whether removing movement-predicted activity changes coupling. This is an additional control; the preliminary analysis is limited and should not be treated as definitive.
- **Go–Nogo context comparison:** compare coupling by cue context as a separate question from the Hit–Miss outcome comparison. Go/Nogo groups should be formed from original trial metadata, not by renaming Hit/Miss labels.

## Interpretation and limitations

The preliminary report found that ALM–wM2 coupling was often detectable relative to the mismatched-trial control, particularly in Hit trials, but coupling strength did not differ consistently between Hits and Misses across sessions. In the whole-area comparison, the sessions with significant outcome differences showed higher coupling before Misses. The selected-neuron analysis found stronger Miss coupling in most folds for PG083, but this pattern was not reproduced in PG032 or PG085. These results indicate variability across sessions and subjects and do not support a general conclusion that stronger coupling predicts successful behavior.

The number of Miss trials is lower than the number of Hits, limiting precision. The main analysis did not remove movement, and zero-lag population-average coupling may miss delayed or structured interactions. The preliminary movement adjustment in one session suggests movement may contribute to the Miss effect, but the model explained little single-neuron activity. Additional sessions, better movement controls, non-zero-lag analyses, and multivariate approaches are needed before drawing stronger conclusions.

## References

- Bimbard, C. et al. (2026). *Invariant activity sequences across the mouse brain*. bioRxiv. https://doi.org/10.64898/2025.12.20.695676
- Ghaderi, M. et al. (2026). *Contextual gating of whisker-evoked responses by frontal cortex supports flexible decision making*. *Nature Communications*. https://doi.org/10.1038/s41467-026-73622-y
