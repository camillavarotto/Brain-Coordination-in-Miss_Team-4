# BIO493 coupling analysis

## Start here

**Hi Guys !! Here are the exploratory analysis explained. The notebooks display the main results directly. There is no need to open all 11 exploratory CSVs.** 

1. `5_exploratory_candidates.ipynb` displays candidate region pairs and ALM–wM2 layer pairs separately( ie. the ones with the best Hit-Miss difference). Missing results are calculated from local NWB files automatically; complete matching results are reused. `FORCE_RECOMPUTE = True` requests a fresh calculation.
2. `6_per_neuron_all_sessions.ipynb` calculates the detailed table for the selected regions and layers across sessions. `None` means all layers; `SESSIONS = None` means all usable local sessions.

Per-neuron Results for ALM-wM2 (all sessions and all layers) are registered.
You can reuse these notebooks to run an analysis on any sessions, layers, or regions.

## Which exploratory CSVs matter?

The same filenames are used in both folders:

- `coupling_scan/exploratory_regions/`
- `coupling_scan/exploratory_layers_ALM_wM2/`

| File | What it contains | When it is useful |
|---|---|---|
| **`recurrence.csv`** | Main results : Differences between Hit and Miss, their direction, and consistency across mice. | **Main summary: start here to identify candidates.** |
| `per_session.csv` | One row per selected region/layer pair and session, including Hit/Miss scores and their difference. | Examine which sessions contribute to a candidate. |
| `per_mouse.csv` | Session results summarized within each mouse. | Examine consistency across mice. |
| `inventory.csv` | Included/excluded sessions, counts and error reasons. | Check missing sessions or errors. |
| `settings.csv` | Window, bin size, thresholds and other calculation settings. | Check how results were calculated. |
| `layer_counts.csv` | Neuron counts by session, region and original layer annotation. Layer screen only. | Check whether a layer is recorded and sufficiently sampled. |

`per_session` and `per_mouse` support the main summary. `inventory`, `settings` and `layer_counts` are supporting records, not candidate results. They can usually be left unopened during a first review.

The descriptive candidate rule normally requires at least 3 mice and 75% agreement in direction. Both Hit > Miss and Miss > Hit are considered. `ONLY_CANDIDATES = False` displays all screened pairs. These labels are exploratory, not significance tests.

## Detailed per-neuron results

Each selected pair gets a `coupling_scan/per_neuron_*` folder:

- **`per_neuron.csv`**: the main detailed result. One row is one reference neuron in one session, compared with the selected population. Hit and Miss scores refer to the same neuron and are pooled across trials of each outcome.
- `inventory.csv`: session inclusion, exclusion reasons and errors.

`delta_corrected = Hit_corrected - Miss_corrected`: positive means higher corrected coupling in Hit. Mouse/session/neuron identifiers, layers, spike counts and settings are retained. `eligible` marks neurons with at least 10 spikes in each outcome and finite scores. The CSV retains all rows; the session menu can display eligible rows only.

Changing a selected population layer requires recalculation. The session menu only changes the display. Rerunning the same selection replaces its CSVs.

## Setup and calculation

The module belongs in the existing project’s `src` folder, the notebooks in `notebooks`, and NWB files in `data`. The original reader files (`extract_data_functions.py`, `helper_functions.py`) remain necessary. Output folders are created automatically. After replacing the module, restart the notebook kernel before running all cells.

Defaults remain unchanged: 0.2–1.0 s, 1 ms bins, Go trials without early licking, at least 10 trials per outcome, 5 neurons per group and 5 eligible reference neurons. No movement exclusion is added.

The score is the existing corrected lag-zero pooled stPR. Balanced subsampling appears only in the exploratory screen; its percentiles/sign fractions are not confidence intervals or p-values. No statistical tests or figures are produced.

`load_pair` returns tensors and metadata; `analyze_pair` and `estimate_coupling` recompute scores. Trial-label permutations require tensors or NWB files; the CSV is already pooled by outcome.
