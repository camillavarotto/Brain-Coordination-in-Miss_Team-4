# Inter-areal coordination between ALM and wM2

This repository contains the code and notebooks for the project conducted for the course Scientific project design in integrative neurosciences (BIO-493), EPFL Fall Semester 2026.

## Study question

Mice hear a Go or Nogo cue, then retain the task context through a delay before a whisker stimulus. The same Go-context trials can end in a Hit (lick) or a Miss (no lick). Previous work found delay-period activity related to context in both ALM and wM2. This project asks whether coordination between these areas also differs between Hits and Misses.

We quantified neuron-to-population coupling with the spike-triggered population rate (stPR). For each reference neuron, the other area's mean-centered population activity is aligned to that neuron's spikes. The primary coupling-strength measure is the stPR value at zero lag. Positive values indicate that the reference neuron's spikes coincide with above-average activity in the other area. Coupling was assessed in both ALM → wM2 and wM2 → ALM directions.

The project addressed three questions:

1. Is ALM–wM2 coupling detectable during the delay?
2. Does coupling strength differ between Hit and Miss trials?
3. Is the outcome difference concentrated in a subset of neurons?

## Main preliminary findings

Across the sessions eligible for the whole-area comparison, ALM and wM2 coupling was often detectable relative to the mismatched-trial control, especially in Hit trials. Coupling strength did not show a consistent Hit–Miss difference across sessions. Where differences were significant in the whole-area analysis, coupling was higher before Misses.

A reliability-based neuron selection and held-out testing analysis was then applied to PG083, PG032, and PG085. In PG083, coupling was generally above chance and the selected-neuron analysis found stronger coupling in Misses in most folds. That pattern was not reproduced in PG032 or PG085. These results are preliminary and variable across subjects; they do not establish that stronger coupling causes unsuccessful behavior. The report also describes a preliminary movement analysis in one session, which suggests that orofacial movement may contribute to the observed Miss coupling, but the movement model was weak and needs further validation.

See the project report for the full methods, figures, results, limitations, and proposed follow-up analyses.

## Authors

Group 4:

- Camilla Varotto - 416802
- María Morant Aranda - 416077
- Elena Schröter - 416557
- Timour Collignon - 380874

Professor: Carl Petersen. TA: Tâm Nguyen.

## Analysis workflow

The project pipeline is described in [`pipeline.md`](pipeline.md). In brief:

1. Inspect NWB session contents and identify trial, behavior, and neuron metadata.
2. Select Go-tone trials with whisker stimulation and exclude trials flagged for early licking.
3. Extract ALM and wM2 spike counts during the delay window, typically 0.2–1.0 s after trial onset. The exploratory notebooks compare 1, 5, and 10 ms bins; the later statistical analyses generally use 10 ms bins.
4. Compute stPR profiles and summarize coupling strength at zero lag, first for whole areas and then for cortical layers or selected neurons.
5. Test coupling against a control made by pairing activity from different trials of the same outcome. This preserves each trial's activity while breaking the simultaneous cross-area pairing.
6. Test Hit–Miss differences directly by shuffling outcome labels while keeping the coupling score of each trial fixed. Apply Benjamini–Hochberg correction where specified.
7. For neuron-subset analyses, select neurons on balanced selection trials within each fold and evaluate them on the held-out trials for that fold.

Coupling above a trial-pairing null and a Hit–Miss difference are distinct questions. A significant result in one condition and a nonsignificant result in the other is not, by itself, evidence of a significant difference between conditions.

## Notebook guide

| Notebook | Purpose |
| --- | --- |
| [`1_explore_data_format.ipynb`](notebooks/1_explore_data_format.ipynb) | Inspect NWB session structure, including trials, electrodes, and behavior tables. |
| [`2_inspect_session.ipynb`](notebooks/2_inspect_session.ipynb) | Inspect one recording and extract delay-period spikes for ALM and wM2. |
| [`3_trial_analysis.ipynb`](notebooks/3_trial_analysis.ipynb) | Explore trial preprocessing and the data-extraction workflow. |
| [`4a_exploratory_analysis_1ms.ipynb`](notebooks/4a_exploratory_analysis_1ms.ipynb) | Explore stPR coupling with 1 ms spike-count bins. |
| [`4b_exploratory_analysis_5ms.ipynb`](notebooks/4b_exploratory_analysis_5ms.ipynb) | Repeat the exploratory coupling analysis with 5 ms bins. |
| [`4c_exploratory_analysis_10ms.ipynb`](notebooks/4c_exploratory_analysis_10ms.ipynb) | Repeat the exploratory coupling analysis with 10 ms bins. |
| [`5_coupling_four_screens.ipynb`](notebooks/5_coupling_four_screens.ipynb) | Screen whole-region and ALM–wM2 layer pairs across sessions for within-condition coupling and Hit–Miss differences. |
| [`6_detailed_selected_pair.ipynb`](notebooks/6_detailed_selected_pair.ipynb) | Export per-trial scores and trial-pair-shuffle results for a selected region pair. |
| [`7_statistical_analysis.ipynb`](notebooks/7_statistical_analysis.ipynb) | Perform the direct Hit–Miss statistical comparison for a selected session/pair. |
| [`8_coupling_across_layers_wM2_ALM.ipynb`](notebooks/8_coupling_across_layers_wM2_ALM.ipynb) | Calculate coupling for ALM–wM2 cortical-layer combinations. |
| [`9a_statistical_analysis_by_layers_PG083.ipynb`](notebooks/9a_statistical_analysis_by_layers_PG083.ipynb) | Test layer-pair coupling and Hit–Miss differences for PG083. |
| [`9b_statistical_analysis_by_layers_PG032.ipynb`](notebooks/9b_statistical_analysis_by_layers_PG032.ipynb) | Repeat the layer-pair statistical analysis for PG032. |
| [`9c_statistical_analysis_by_layers_PG085.ipynb`](notebooks/9c_statistical_analysis_by_layers_PG085.ipynb) | Repeat the layer-pair statistical analysis for PG085. |
| [`10_neuron_selection.ipynb`](notebooks/10_neuron_selection.ipynb) | Explore activity and coupling reliability criteria for selecting ALM neurons, using five-fold selection splits. |
| [`11_statistical_analysis_selected_neurons.ipynb`](notebooks/11_statistical_analysis_selected_neurons.ipynb) | Test selected-neuron coupling on held-out trials for PG083, PG032, and PG085. |
| [`12_additional_analysis_motor_confound.ipynb`](notebooks/12_additional_analysis_motor_confound.ipynb) | Examine whether measured movement explains part of the coupling or Hit–Miss difference. |
| [`13_additional_analysis_go_nogo_coupling.ipynb`](notebooks/13_additional_analysis_go_nogo_coupling.ipynb) | Compare delay-period coupling across Go and Nogo contexts. |
| [`14_extra_figures_for_presentation.ipynb`](notebooks/14_extra_figures_for_presentation.ipynb) | Generate presentation-ready figures and supporting exports for a session. |


## Data and setup

NWB recordings are not distributed in this repository. Download the recordings from the [Ghaderi et al. dataset](https://sv-open.epfl.ch/lsens-public/BIO493/Ghaderi%20et%20al%202026/2026_Ghaderi_NCOMMS_Data_Code_Python/data_electrophysiology/) and place the required `.nwb` files in the repository's `data/` directory. The notebooks name the session used in each analysis. Large NWB files are excluded from version control.

The notebooks import analysis utilities from `src/`. From the repository root, install the Python dependencies listed in [`requirements.txt`](requirements.txt), then launch Jupyter with the notebook directory as the working directory so the relative `data/` and `src/` paths resolve as expected:

```bash
python -m pip install -r requirements.txt
cd notebooks
jupyter lab
```

Check each notebook's settings cell for the required session filename, bin size, trial selection, and shuffle counts before running it. 

## Core references

- Bimbard, C. et al. (2026). *Invariant activity sequences across the mouse brain*. bioRxiv. [https://doi.org/10.64898/2025.12.20.695676](https://doi.org/10.64898/2025.12.20.695676)
- Ghaderi, M. et al. (2026). *Contextual gating of whisker-evoked responses by frontal cortex supports flexible decision making*. *Nature Communications*. [https://doi.org/10.1038/s41467-026-73622-y](https://doi.org/10.1038/s41467-026-73622-y)

Bimbard et al. motivate the neuron-to-population coupling measure; Ghaderi et al. describe the context-dependent whisker task and delay-period activity in ALM and wM2. Additional methods references are listed in the project report and [`pipeline.md`](pipeline.md).
