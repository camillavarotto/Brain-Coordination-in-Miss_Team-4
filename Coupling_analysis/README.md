# Coupling analysis


## What each folder contains

| Folder | Purpose | Main files |
|---|---|---|
| `01_PG084_pilot_layers` | Initial nine ALM → wM2 layer combinations in one PG084 session. Explains why the two candidate pairs were selected. | `pooled_coupling_summary.csv`, `pooled_coupling_balanced_summary.csv` |
| `02_ALM_wM2_layer_validation` | ALM L5 → wM2 L5 and ALM L5 → wM2 L6a, separating the pilot from the four other mice. | `par_souris.csv`, `par_session.csv`, `inventaire.csv` |
| `03_all_region_pairs` | Exploratory scan across available region pairs, pooling cortical layers. Includes ALM–wM2 and wS2–wS1 in both reference/target directions. | `par_souris.csv`, `par_session.csv`, `recurrence.csv`, `inventaire.csv`, `parametres.csv` |


## Which tables to use

- **`par_souris.csv`**: one row per mouse and pair; use for mouse-level inference.
- **`par_session.csv`**: one row per session and pair; use for session checks or a method that accounts for repeated sessions within mice.
- **`inventaire.csv`**: inclusion/exclusion information.
- **`parametres.csv`**: settings for the regional scan.
- **`recurrence.csv`**: descriptive summary of signs across mice, not independent observations or p-values.
- **Pilot pooled tables**: initial effects and sensitivity to matching trial counts within the one session.

## Important: the sign differs between exports

| Folder | Difference column | Meaning of a positive value |
|---|---|---|
| `01_PG084_pilot_layers` | `median_paired_Miss_minus_Hit`, `gap_full_Miss_minus_Hit`, `gap_median` | Higher coupling on Miss trials |
| `02_ALM_wM2_layer_validation` | `Miss_moins_Hit_corrige`, `Miss_moins_Hit_equilibre` | Higher coupling on Miss trials |
| `03_all_region_pairs` | `delta_corrected`, `delta_balanced` | Higher coupling on Hit trials |

Harmonise the sign before comparing folders. Use the exported difference columns:
a median of paired-neuron differences need not equal the difference between the
two condition medians.

The pilot pooled estimates and the later trial-mismatch-corrected estimates are
different stages of the analysis; do not treat them as interchangeable.

## Statistical analysis

1. Check trial counts, neuron counts and coverage for each pair. The mouse is the
   independent biological unit; repeated sessions and neurons are nested within it.
2. For the selected ALM layer pairs, analyse the verification mice separately from
   PG084. Keep the full-trial estimate primary and the balanced estimate as a
   sensitivity check. Choose the test and its assumptions explicitly.
3. Account for the comparisons performed and for exploratory pair selection when
   reporting significance. Report effect size and number of mice alongside p-values.
4. For a Hit/Miss label-permutation test, return to the trial-level data. Permute
   within comparable trials in each session, considering temporal/block structure;
   recompute condition-dependent scores and eligibility consistently. Aggregate
   sessions within mice before forming the group statistic.

Balancing draws reuse the same data. They are not independent replicates,
label permutations or confidence intervals. Subtracting a trial-mismatch reference
is a score correction, not a test of the Hit–Miss difference.


The scan window is 0.2–1.0 s after trial onset, with 1 ms bins and zero lag.
Early licking is excluded; other movements are not controlled in this analysis.


