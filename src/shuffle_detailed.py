"""Export per-trial coupling with original and once-permuted Hit/Miss labels."""
from pathlib import Path
import numpy as np
import pandas as pd
import coupling_pipeline as cp


def export_per_trial(project_dir, session, *, reference="wM2", population="ALM",
                     reference_layer=None, population_layer=None, bin_size_ms=10,
                     window_start=0.2, window_end=1.0, min_trials=10,
                     min_neurons=15, min_spikes_per_trial=1,
                     min_valid_neurons_per_trial=1, seed=493):
    """One selected session/pair; only two CSV files.

    The stPR is the existing Camille per-trial metric. Each eligible trial
    retains its coupling score; labels are permuted among eligible trials
    while preserving Hit/Miss counts. Ineligible trials retain their labels.
    This is a one-shuffle control, NOT a significance test.
    """
    cp._validate(pooled=False, bin_size_ms=bin_size_ms,
                 window_start=window_start, window_end=window_end,
                 min_trials=min_trials, min_neurons=min_neurons,
                 min_spikes_pooled=10, min_spikes_per_trial=min_spikes_per_trial,
                 min_valid_neurons_per_trial=min_valid_neurons_per_trial)
    pair = cp.load_pair(project_dir, session, reference=reference,
                        population=population, reference_layer=reference_layer,
                        population_layer=population_layer, bin_size_ms=bin_size_ms,
                        window_start=window_start, window_end=window_end)
    details, comparison = cp._evaluate(
        pair, pooled=False, min_trials=min_trials, min_neurons=min_neurons,
        min_spikes_pooled=10, min_spikes_per_trial=min_spikes_per_trial,
        min_valid_neurons_per_trial=min_valid_neurons_per_trial)
    if comparison["comparison_status"] != "included":
        raise ValueError(comparison["reason"])
    real = cp._trial_summary(details, min_valid_neurons_per_trial)
    if real.empty or real.duplicated(["session", "trial_id"]).any():
        raise ValueError("Missing or duplicate trial scores")
    real = real.rename(columns={"score": "median_coupling"})
    real["reference"], real["population"] = reference, population
    real["reference_layer"] = reference_layer or "all"
    real["population_layer"] = population_layer or "all"
    real["bin_size_ms"] = bin_size_ms
    shuffled = real.copy()
    eligible = real["eligible_trial"]
    labels = real.loc[eligible, "condition"].to_numpy()
    shuffled.loc[eligible, "condition"] = np.random.default_rng(seed).permutation(labels)
    if (shuffled.loc[eligible, "condition"].value_counts().sort_index().to_dict()
            != real.loc[eligible, "condition"].value_counts().sort_index().to_dict()):
        raise AssertionError("Label counts changed during permutation")
    name = Path(str(session)).name.removesuffix(".nwb")
    tag = lambda x: str(x).replace("/", "-").replace(" ", "_")
    output = Path(project_dir).expanduser().resolve() / "coupling_results" / "per_trial_minimal" / (
        f"{tag(name)}__{tag(reference)}-{tag(reference_layer or 'all')}"
        f"__{tag(population)}-{tag(population_layer or 'all')}__{bin_size_ms}ms")
    output.mkdir(parents=True, exist_ok=True)
    real.to_csv(output / "per_trial.csv", index=False)
    shuffled.to_csv(output / "per_trial_shuffled.csv", index=False)
    print("Saved:", output)
    return real, shuffled
