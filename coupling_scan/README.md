# Coupling results

These are the exports from the two exploratory scans.

## Folders

- **regions/**: all available region pairs, pooling layers.
- **04_exploratory_ALM_wM2_all_layers/**: all observed ALM–wM2 layer combinations in both reference/target directions, including PG084.

## Files

| File | Contents |
|---|---|
| par_souris.csv | Scores summarised across sessions within each mouse, for each pair. |
| par_session.csv | Scores and trial/neuron counts for each session and pair. |
| recurrence.csv | Overview of how consistently the difference has the same sign across mice. |
| inventaire.csv | Sessions included or excluded, with reasons. |
| parametres.csv | Settings used for the scan. |
| neurones_par_couche.csv | Neuron counts per layer and session; available in the ALM–wM2 folder. |

For an initial look, par_souris.csv may be the easiest starting point.
par_session.csv provides the session-level detail.

## Reading the scores

- **delta_corrected**: corrected coupling difference, **Hit − Miss**, using all eligible trials.
- **delta_balanced**: difference after matching Hit/Miss trial counts through repeated subsampling.
- **Negative values mean higher coupling on Miss trials.**

The scans cover 0.2–1.0 s after trial onset, using 1 ms bins and zero lag.
The two folders contain overlapping recordings. 
