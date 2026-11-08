## Hi guys!

# Here is a quick coupling analysis guide

## Install

Copy `src/coupling_pipeline.py` into your project's `src` folder and the two notebooks into `notebooks`.

Use the Python environment that already runs the project. Dependencies: numpy, pandas,
scipy, matplotlib, pynwb, and IPython. `ipywidgets` enables the detailed-table menus;
without it the CSVs are still saved and a plain table is shown.

# Coupling analysis — Quick guide

## 1. Explore candidate pairs

Run `4_exploratory_screens.ipynb`.

Choose your sessions and settings:

```python
SESSIONS = None  # All local sessions, or a list of filenames
BIN_SIZE_MS = 5
POOLED = False
```

The notebook compares whole regions, ALM–wM2 layers, and wS2–wS1 layers.
ALM–wM2 remains the main project focus; other pairs are exploratory.

Outputs:
- `summary.csv`: start here — differences and consistency across mice.
- `per_mouse.csv`: results for each mouse and pair.
- `per_session.csv`: results for each session and pair.
- `inventory.csv`: processed/excluded sessions and errors.
- `settings.json`: parameters used.

Candidate flags identify descriptive trends, not statistical significance.

## 2. Analyze a selected pair

Run `2_detailed_selected_pair.ipynb`. For example:

```python
REFERENCE = "ALM"
POPULATION = "wM2"
REFERENCE_LAYER = None  # All layers, or "5", "6a", "2/3", "1"
POPULATION_LAYER = None
SESSIONS = None         # All sessions, or a list of filenames
BIN_SIZE_MS = 5
POOLED = False
DETAIL_LEVEL = "trial"
```

Run the cells in order. Use the menu to browse sessions without recalculating.

### Choose the export level

- `"session"`: saves `per_session.csv`.
- `"trial"`: also saves `per_trial
- `"neuron"`: also saves `coupling_details.csv`. ( Very detailed +100 000 rows, one row for each neuron, each trial)

`inventory.csv` and `settings.json` are always saved.

The export level does not change the coupling calculation.

### Which CSV should I use?

- **per_trial.csv**: start here. One row per trial, with Hit/Miss,

  median coupling across eligible neurons, and valid/total neuron counts.

  `eligible_trial` flags usable trial summaries.

- **coupling_details.csv**: one row per neuron and trial.

  These are the individual measurements behind the trial medians.

  `eligible` flags usable measurements.

- **per_session.csv**: one row per session, summarizing Hit, Miss

  and their difference. Check `comparison_status` for exclusions.

- **inventory.csv**: included/excluded sessions and errors.

- **settings.json**: parameters used.

Negative `delta_Hit_minus_Miss` means Miss > Hit.

Positive means Hit > Miss.

A finite score of −1 is not automatically excluded.

## 3. Share results with María

Send the selected pair's results folder.

María can start with `per_trial.csv`, using `eligible_trial = True`,

and consult `per_session.csv` for an overview. The neuron-level table

is available if she needs the individual measurements.

These notebooks prepare data; they do not run statistical tests.

Trials and neurons from the same mouse are repeated measurements,

not independent animals. Mention when pairs were selected using

the exploratory screen.

## Optional pooled mode

`POOLED = False` uses Camille's per-trial stPR calculation.

`POOLED = True` uses the earlier pooled adaptation with trial-mismatch

correction. The detailed table then contains one row per neuron,

with separate Hit/Miss scores.

In pooled mode, choose `"session"` or `"neuron"`:

there is no per-trial CSV.

Keep NWB files in `data`.

Each run creates a separate folder under `coupling_results`.

The notebook prints its exact location. Previous results are preserved.