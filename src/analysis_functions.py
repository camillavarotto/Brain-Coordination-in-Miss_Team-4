"""
Spike-triggered population-rate (stPR) coupling analysis.

Tensors must have shape:
    (n_trials, n_neurons, n_time_bins)

The rows of neuron_metadata_A must be in exactly the same order as
the neuron axis of tensor_A.
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import KFold



def stratified_hit_miss_folds(
    hit_trials,
    miss_trials,
    n_splits=5,
    seed=493,
    condition_col="condition",
):
    """Create balanced selection sets and held-out trial folds.

    The smaller condition determines how many trials from each condition
    enter the selection pool. That pool is split into approximately equal
    folds; each fold's selection set contains equal numbers of Hit and Miss
    trials. Its testing set contains every trial not in that fold's selection
    set, including trials assigned to selection in another fold.

    Parameters
    ----------
    hit_trials, miss_trials : pandas.DataFrame
        Trial metadata for the corresponding condition. Each table must have
        `condition_col` and contain only its named condition.
    n_splits : int, default=5
        Number of folds. Each condition must contain at least this many rows.
    seed : int, default=493
        Seed for independently shuffling trial positions within each condition.
    condition_col : str, default="condition"
        Column used to validate the condition labels.

    Returns
    -------
    folds : list of dict
        One dictionary per fold with `fold` (one-based fold number),
        `selection_trials`, and `testing_trials`. Trial DataFrames retain
        their original columns and are concatenated with reset indices.

    Raises
    ------
    TypeError
        If either input is not a DataFrame.
    ValueError
        If a condition column is missing, labels do not match, or a condition
        has fewer than `n_splits` trials.
    """

    groups = {
        "Hit": hit_trials,
        "Miss": miss_trials,
    }

    for condition, trials in groups.items():

        if not isinstance(trials, pd.DataFrame):
            raise TypeError(f"{condition} trials must be a DataFrame.")

        if condition_col not in trials.columns:
            raise ValueError(f"Missing '{condition_col}'.")

        if not (trials[condition_col] == condition).all():
            raise ValueError(f"Expected only {condition} trials.")

        if len(trials) < n_splits:
            raise ValueError(
                f"At least {n_splits} {condition} trials are required."
            )

    rng = np.random.default_rng(seed)

    n_per_condition = min(len(hit_trials), len(miss_trials))

    shuffled_indices = {
        condition: rng.permutation(len(trials))
        for condition, trials in groups.items()
    }

    selected_indices = {
        condition: shuffled_indices[condition][:n_per_condition]
        for condition in groups
    }

    condition_folds = {
        condition: np.array_split(indices, n_splits)
        for condition, indices in selected_indices.items()
    }

    folds = []

    for fold_idx in range(n_splits):

        selection_parts = []
        testing_parts = []

        for condition, trials in groups.items():

            selection_idx = condition_folds[condition][fold_idx]

            testing_idx = np.setdiff1d(
                np.arange(len(trials)),
                selection_idx
            )

            selection_parts.append(trials.iloc[selection_idx])
            testing_parts.append(trials.iloc[testing_idx])

        folds.append({
            "fold": fold_idx + 1,
            "selection_trials": pd.concat(
                selection_parts, ignore_index=True
            ),
            "testing_trials": pd.concat(
                testing_parts, ignore_index=True
            ),
        })

    return folds


def calculate_fold_trial_coupling(
    folds,
    hit_tensor_A,
    hit_tensor_B,
    miss_tensor_A,
    miss_tensor_B,
    neuron_metadata_A,
    subpopulation_A="ALM",
    subpopulation_B="wM2",
    max_lag_ms=100,
    bin_size_ms=10,
    plot_stpr=False,
    plot_activity=False,
    trial_id_col="trial_number",
    condition_col="condition",
    fold_id_col="fold",
    selection_trials_key="selection_trials",
    tensor_trial_idx_col="tensor_trial_idx",
    tensor_neuron_idx_col="tensor_neuron_idx",
    neuron_id_col="neuron_id",
):
    """Calculate zero-lag coupling for each selected neuron and trial.

    For each selection trial, computes the stPR profile for every neuron in
    population A against the population B activity, then stores the stPR value
    at zero lag. The input tensors must use the same trial and neuron ordering
    as their metadata.

    Parameters
    ----------
    folds : list of dict
        Fold records containing selection-trial metadata. The key names can
        be configured with `fold_id_col` and `selection_trials_key`.
    hit_tensor_A, miss_tensor_A : array-like, shape (n_trials, n_neurons_A, n_time_bins)
        Binned activity for the target/source population in each condition.
    hit_tensor_B, miss_tensor_B : array-like, shape (n_trials, n_neurons_B, n_time_bins)
        Binned activity for the reference/target population in each condition.
    neuron_metadata_A : pandas.DataFrame
        One row per A neuron, aligned to the tensor neuron axis. Must contain
        the configured neuron ID and tensor-index columns.
    subpopulation_A, subpopulation_B : str, default="ALM", "wM2"
        Population labels passed to `compute_stpr` for plot labels.
    max_lag_ms : float, default=100
        Maximum absolute lag passed to `compute_stpr`, in milliseconds.
    bin_size_ms : float, default=10
        Time-bin width passed to `compute_stpr`, in milliseconds.
    plot_stpr, plot_activity : bool, default=False
        Whether to display the stPR and/or activity plot for each estimate.
    trial_id_col, condition_col, fold_id_col : str
        Metadata column names for original trial IDs and condition labels,
        and the fold dictionary key for the fold ID.
    selection_trials_key : str, default="selection_trials"
        Fold dictionary key containing selection-trial metadata.
    tensor_trial_idx_col : str, default="tensor_trial_idx"
        Metadata column giving the row index into the condition tensors.
    tensor_neuron_idx_col : str, default="tensor_neuron_idx"
        Metadata column giving the neuron index into tensor A.
    neuron_id_col : str, default="neuron_id"
        Metadata column containing original neuron IDs.

    Returns
    -------
    coupling_results : defaultdict
        Nested mapping `fold_id -> neuron_id -> trial_id -> score`. Silent
        neurons are stored with NaN. A trial with zero population B activity
        is skipped, so it has no entry for any neuron.
    """
    from collections import defaultdict

    tensors_by_condition = {
        "Hit": (hit_tensor_A, hit_tensor_B),
        "Miss": (miss_tensor_A, miss_tensor_B),
    }
    coupling_results = defaultdict(lambda: defaultdict(dict))

    for fold in folds:
        fold_id = fold[fold_id_col]
        for _, trial in fold[selection_trials_key].iterrows():
            condition = trial[condition_col]
            if condition not in tensors_by_condition:
                raise ValueError(f"Unsupported trial condition: {condition!r}")

            tensor_A, tensor_B = tensors_by_condition[condition]
            trial_idx = trial[tensor_trial_idx_col]
            activity_A = tensor_A[trial_idx]
            activity_B = tensor_B[trial_idx]
            trial_id = trial[trial_id_col]

            if np.isclose(activity_B.mean(axis=1).sum(), 0):
                continue

            for _, neuron in neuron_metadata_A.iterrows():
                neuron_idx = neuron[tensor_neuron_idx_col]
                neuron_id = neuron[neuron_id_col]
                target_activity = activity_A[neuron_idx]

                if np.sum(target_activity) == 0:
                    coupling_results[fold_id][neuron_id][trial_id] = np.nan
                    continue

                lags_ms, stpr = compute_stpr(
                    target_activity,
                    activity_B,
                    max_lag_ms=max_lag_ms,
                    bin_size_ms=bin_size_ms,
                    plot_stpr=plot_stpr,
                    plot_activity=plot_activity,
                    trial_id=trial_id,
                    neuron_id=neuron_id,
                    subpopulation_A=subpopulation_A,
                    subpopulation_B=subpopulation_B,
                    condition=condition,
                )
                coupling_results[fold_id][neuron_id][trial_id] = (
                    extract_coupling_strength(lags_ms, stpr)
                )

    return coupling_results


def calculate_bidirectional_fold_coupling(
    folds,
    data,
    directions=(("ALM", "wM2"), ("wM2", "ALM")),
    **coupling_kwargs,
):
    """Calculate selection-trial coupling in one or more directions.

    This convenience wrapper reads condition tensors and neuron metadata from
    the structure returned by `preprocess_data`, then calls
    `calculate_fold_trial_coupling` for each direction.

    Parameters
    ----------
    folds : list of dict
        Cross-validation folds with selection-trial metadata.
    data : dict
        Preprocessed data containing `tensors[condition][area]` and
        `neuron_metadata[area]` entries for each requested direction.
    directions : iterable of (str, str), default=(("ALM", "wM2"), ("wM2", "ALM"))
        Ordered source/target area pairs. The source population is analysed
        neuron by neuron; target activity is the reference signal.
    **coupling_kwargs
        Additional keyword arguments forwarded to
        `calculate_fold_trial_coupling`.

    Returns
    -------
    results : dict
        Direction-keyed nested mapping:
        `source_to_target -> fold_id -> neuron_id -> trial_id -> score`.
    """
    results = {}
    for source, target in directions:
        direction = f"{source}_to_{target}"
        results[direction] = calculate_fold_trial_coupling(
            folds=folds,
            hit_tensor_A=data["tensors"]["Hit"][source],
            hit_tensor_B=data["tensors"]["Hit"][target],
            miss_tensor_A=data["tensors"]["Miss"][source],
            miss_tensor_B=data["tensors"]["Miss"][target],
            neuron_metadata_A=data["neuron_metadata"][source],
            subpopulation_A=source,
            subpopulation_B=target,
            **coupling_kwargs,
        )
    return results


def summarize_fold_coupling(
    coupling_results,
    folds,
    neuron_subsets=None,
    min_valid_fraction=0.5,
    min_median_coupling=0,
    min_positive_fraction=0.5,
    trial_id_col="trial_number",
    fold_id_col="fold",
    selection_trials_key="selection_trials",
):
    """Summarize selection-trial coupling and select reliable neurons.

    Reliability uses three criteria: valid estimates on a fraction of trials
    strictly greater than `min_valid_fraction`, median coupling strictly
    greater than `min_median_coupling`, and positive estimates on at least
    `min_positive_fraction` of valid trials.

    Parameters
    ----------
    coupling_results : dict
        Output of `calculate_bidirectional_fold_coupling`, keyed by direction,
        fold, neuron, and trial.
    folds : list of dict
        Fold records used to preserve the selection-trial column order.
    neuron_subsets : dict or None, default=None
        Optional direction/fold mapping of eligible IDs under the
        `included` key. If supplied, all other neurons are excluded before
        reliability criteria are applied.
    min_valid_fraction : float, default=0.5
        Minimum valid-trial fraction. The comparison is strict (`>`).
    min_median_coupling : float, default=0
        Minimum median coupling. The comparison is strict (`>`).
    min_positive_fraction : float, default=0.5
        Minimum fraction of valid trial estimates that must be positive;
        this comparison is inclusive (`>=`).
    trial_id_col, fold_id_col, selection_trials_key : str
        Column/key names used to read trial IDs and fold information.

    Returns
    -------
    tables_by_direction : dict
        Per-direction, per-fold DataFrames with neurons as rows and selection
        trials as columns. Missing estimates are NaN.
    metrics_by_direction : dict
        Per-neuron tables containing valid-trial count, median coupling,
        positive-estimate fraction, and valid-trial fraction.
    reliable_by_direction : dict
        Per-direction, per-fold lists of neuron IDs passing all criteria.
    """
    tables_by_direction = {}
    metrics_by_direction = {}
    reliable_by_direction = {}

    for direction, fold_results in coupling_results.items():
        tables_by_direction[direction] = {}
        metrics_by_direction[direction] = {}
        reliable_by_direction[direction] = {}

        for fold in folds:
            fold_id = fold[fold_id_col]
            trial_ids = fold[selection_trials_key][trial_id_col].tolist()
            neuron_scores = fold_results[fold_id]
            table = pd.DataFrame(
                {
                    neuron_id: [scores.get(trial_id, np.nan) for trial_id in trial_ids]
                    for neuron_id, scores in neuron_scores.items()
                },
                index=trial_ids,
            ).T
            tables_by_direction[direction][fold_id] = table

            n_valid = table.notna().sum(axis=1)
            metrics = pd.DataFrame(index=table.index)
            metrics["n_valid_trials"] = n_valid
            metrics["median_coupling"] = table.median(axis=1)
            metrics["positive_fraction"] = (
                table.gt(0).sum(axis=1) / n_valid.replace(0, np.nan)
            )
            metrics["valid_fraction"] = n_valid / table.shape[1]

            if neuron_subsets is not None:
                included = neuron_subsets[direction][fold_id]["included"]
                metrics = metrics.loc[metrics.index.intersection(included)]

            metrics_by_direction[direction][fold_id] = metrics
            selected = metrics[
                (metrics["valid_fraction"] > min_valid_fraction)
                & (metrics["median_coupling"] > min_median_coupling)
                & (metrics["positive_fraction"] >= min_positive_fraction)
            ]
            reliable_by_direction[direction][fold_id] = selected.index.tolist()

    return tables_by_direction, metrics_by_direction, reliable_by_direction


def extract_reliable_testing_tensors(
    folds,
    data,
    reliable_neurons,
    directions=(("ALM", "wM2"), ("wM2", "ALM")),
    trial_id_col="trial_number",
    condition_col="condition",
    fold_id_col="fold",
    testing_trials_key="testing_trials",
    tensor_trial_idx_col="tensor_trial_idx",
    neuron_id_col="neuron_id",
    tensor_neuron_idx_col="tensor_neuron_idx",
):
    """Extract held-out tensors for neurons selected within each fold.

    Only the source population's neuron axis is restricted to reliable IDs;
    the target population remains intact as the reference signal. Testing
    trials are separated into Hit and Miss for every fold.

    Parameters
    ----------
    folds : list of dict
        Fold records containing testing-trial metadata.
    data : dict
        Output structure from `preprocess_data`, with condition/area tensors
        and area-specific neuron metadata.
    reliable_neurons : dict
        Direction- and fold-keyed lists of source neuron IDs, usually from
        `summarize_fold_coupling`.
    directions : iterable of (str, str), default=(("ALM", "wM2"), ("wM2", "ALM"))
        Source/target population pairs to extract.
    trial_id_col, condition_col, fold_id_col : str
        Metadata column and fold key names. `trial_id_col` is accepted for
        interface consistency; trial metadata is returned unchanged.
    testing_trials_key : str, default="testing_trials"
        Fold dictionary key containing held-out trial metadata.
    tensor_trial_idx_col : str, default="tensor_trial_idx"
        Column containing row indices into each condition tensor.
    neuron_id_col, tensor_neuron_idx_col : str
        Source neuron metadata columns for original IDs and tensor indices.

    Returns
    -------
    output : dict
        Nested mapping `direction -> fold_id -> condition`. Each condition
        entry contains the source tensor restricted to selected neurons, the
        full target tensor, reset-index trial metadata, and selected source
        neuron metadata.
    """
    output = {}
    for source, target in directions:
        direction = f"{source}_to_{target}"
        output[direction] = {}
        source_metadata = data["neuron_metadata"][source]

        for fold in folds:
            fold_id = fold[fold_id_col]
            reliable_ids = reliable_neurons[direction][fold_id]
            selected_metadata = (
                source_metadata[source_metadata[neuron_id_col].isin(reliable_ids)]
                .set_index(neuron_id_col)
                .loc[reliable_ids]
            )
            neuron_indices = selected_metadata[tensor_neuron_idx_col].to_numpy()
            output[direction][fold_id] = {}

            for condition in ("Hit", "Miss"):
                condition_trials = fold[testing_trials_key]
                condition_trials = condition_trials[
                    condition_trials[condition_col] == condition
                ]
                trial_indices = condition_trials[tensor_trial_idx_col].to_numpy()
                source_tensor = data["tensors"][condition][source]
                target_tensor = data["tensors"][condition][target]
                output[direction][fold_id][condition] = {
                    source: source_tensor[trial_indices][:, neuron_indices, :],
                    target: target_tensor[trial_indices],
                    "trial_metadata": condition_trials.reset_index(drop=True),
                    "neuron_metadata": selected_metadata.reset_index(),
                }

    return output


def run_reliable_fold_statistics(
    reliable_testing_tensors,
    directions=(("ALM", "wM2"), ("wM2", "ALM")),
    n_shuffles_pairing=1000,
    n_shuffles_labels=10000,
    min_spikes_per_trial=1,
    min_valid_neurons_per_trial=1,
    seed=493,
):
    """Run permutation tests on held-out folds and selected neurons.

    For each direction and fold, this tests coupling above chance separately
    in Hit and Miss using a derangement of the target-population trial pairing,
    then tests the Hit-minus-Miss difference by shuffling condition labels.
    The reference tensors must already contain only neurons selected from the
    corresponding fold's selection set (as returned by
    :func:`extract_reliable_testing_tensors`). Benjamini-Hochberg q-values are
    calculated across all direction/fold results for each test family.

    Parameters
    ----------
    reliable_testing_tensors : dict
        Output of `extract_reliable_testing_tensors`. Each direction/fold/
        condition entry must include aligned source and target tensors plus
        trial metadata and selected neuron metadata.
    directions : iterable of (str, str), default=(("ALM", "wM2"), ("wM2", "ALM"))
        Source/target directions to test.
    n_shuffles_pairing : int, default=1000
        Number of target-trial pairing shuffles for each condition's
        above-chance test.
    n_shuffles_labels : int, default=10000
        Number of Hit/Miss label shuffles for the between-condition test.
    min_spikes_per_trial : int, default=1
        Minimum source spikes required for a trial to be eligible.
    min_valid_neurons_per_trial : int, default=1
        Minimum number of valid source neurons required for a trial score.
    seed : int, default=493
        Base random seed. Fold and condition offsets are applied to derive
        individual test seeds.

    Returns
    -------
    summary : pandas.DataFrame
        One row per direction and fold, with observed statistics, p-values,
        and Benjamini-Hochberg q-values for each test family.
    details : dict
        Detailed observed values and null distributions keyed by
        `(direction, fold_id)`, including condition tests and Hit-minus-Miss.
    per_trial : pandas.DataFrame
        Held-out per-trial median coupling and valid-neuron counts, with
        direction, fold, condition, and trial identifiers.

    Notes
    -----
    If a test cannot be run because its inputs are invalid, the error is
    printed and that result is left unavailable; other tests continue.
    """
    from layer_statistics import pair_score_matrix, coupling_vs_chance
    from layer_statistics import benjamini_hochberg
    from hit_miss_functions import hit_miss_label_shuffle_test

    rows = []
    details = {}
    trial_rows = []

    for source, target in directions:
        direction = f"{source}_to_{target}"
        for fold_id, condition_data in reliable_testing_tensors[direction].items():
            key = (direction, fold_id)
            row = {
                "direction": direction,
                "fold": fold_id,
                "n_selected_neurons": len(
                    condition_data["Hit"]["neuron_metadata"]
                ),
                "n_population_neurons": condition_data["Hit"][target].shape[1],
            }
            details[key] = {}

            for condition in ("Hit", "Miss"):
                condition_entry = condition_data[condition]
                A = condition_entry[source]
                B = condition_entry[target]
                S, eligible_idx, n_valid = pair_score_matrix(
                    A,
                    B,
                    min_spikes_per_trial=min_spikes_per_trial,
                    min_valid_neurons_per_trial=min_valid_neurons_per_trial,
                )
                condition_seed = seed + int(fold_id) * 100 + (0 if condition == "Hit" else 1)
                try:
                    result = coupling_vs_chance(
                        S, n_shuffles=n_shuffles_pairing, seed=condition_seed
                    )
                except ValueError as error:
                    print(f"{direction}, fold {fold_id}, {condition}: {error}")
                    result = None
                details[key][condition] = result

                row[f"n_{condition.lower()}_eligible"] = len(eligible_idx)
                row[f"n_{condition.lower()}_excluded"] = len(A) - len(eligible_idx)
                if result is not None:
                    row[f"{condition}_observed"] = result["observed"]
                    row[f"{condition}_null_mean"] = float(result["null"].mean())
                    row[f"{condition}_p_vs_chance"] = result["p_value"]
                    metadata = condition_entry["trial_metadata"]
                    trial_ids = metadata["trial_number"].to_numpy()[eligible_idx]
                    trial_rows.append(pd.DataFrame({
                        "direction": direction,
                        "fold": fold_id,
                        "condition": condition,
                        "trial_number": trial_ids,
                        "median_coupling": result["per_trial"],
                        "n_valid_neurons": n_valid,
                    }))

            hit_result = details[key].get("Hit")
            miss_result = details[key].get("Miss")
            if hit_result is not None and miss_result is not None:
                try:
                    hm = hit_miss_label_shuffle_test(
                        hit_result["per_trial"],
                        miss_result["per_trial"],
                        n_shuffles=n_shuffles_labels,
                        statistic="median",
                        alternative="two-sided",
                        seed=seed + int(fold_id) * 100 + 2,
                    )
                    details[key]["hit_minus_miss"] = hm
                    row["hit_minus_miss"] = hm["observed_diff"]
                    row["p_hit_vs_miss"] = hm["p_value"]
                except ValueError as error:
                    print(f"{direction}, fold {fold_id}, Hit vs Miss: {error}")

            rows.append(row)

    summary = pd.DataFrame(rows)
    if not summary.empty:
        for p_col, q_col in (
            ("Hit_p_vs_chance", "Hit_q_vs_chance"),
            ("Miss_p_vs_chance", "Miss_q_vs_chance"),
            ("p_hit_vs_miss", "q_hit_vs_miss"),
        ):
            if p_col in summary:
                summary[q_col] = benjamini_hochberg(summary[p_col].to_numpy())

        for _, row in summary.iterrows():
            result_set = details[(row["direction"], row["fold"])]
            for condition in ("Hit", "Miss"):
                if result_set.get(condition) is not None:
                    result_set[condition]["q_value"] = row.get(
                        f"{condition}_q_vs_chance", np.nan
                    )
            if result_set.get("hit_minus_miss") is not None:
                result_set["hit_minus_miss"]["q_value"] = row.get(
                    "q_hit_vs_miss", np.nan
                )

    per_trial = pd.concat(trial_rows, ignore_index=True) if trial_rows else pd.DataFrame()
    return summary, details, per_trial


def plot_reliable_fold_statistics(details, step1_bins=35, step2_cols=3,
                                  step2_bins=40):
    """Plot overview and null distributions for held-out fold tests.

    Parameters
    ----------
    details : dict
        Second return value from `run_reliable_fold_statistics`, keyed by
        direction and fold and containing condition and label-shuffle results.
    step1_bins : int, default=35
        Histogram bin count for the condition-specific null distributions.
    step2_cols : int, default=3
        Number of columns in the Hit-minus-Miss null-distribution grid.
    step2_bins : int, default=40
        Histogram bin count for the Hit-minus-Miss null distributions.

    Returns
    -------
    figures : dict
        Matplotlib figures keyed by `step1_overview`, `step1_nulls`,
        `step2_overview`, and `step2_nulls`. The two step2 figures are None
        when no Hit-minus-Miss results are present. Call `plt.show()` to
        display the figures.
    """
    from layer_statistics import (
        plot_step1_overview,
        plot_step1_grid,
        plot_step2_overview,
        plot_step2_grid,
    )

    plot_details = {
        f"{direction}, fold {fold_id}": result
        for (direction, fold_id), result in details.items()
    }
    has_hit_miss = any(
        "hit_minus_miss" in result for result in plot_details.values()
    )
    return {
        "step1_overview": plot_step1_overview(plot_details),
        "step1_nulls": plot_step1_grid(plot_details, bins=step1_bins),
        "step2_overview": plot_step2_overview(plot_details) if has_hit_miss else None,
        "step2_nulls": (
            plot_step2_grid(plot_details, n_cols=step2_cols, bins=step2_bins)
            if has_hit_miss else None
        ),
    }



# ============================================================
# SINGLE-TRIAL ANALYSIS
# ============================================================

def analyze_trial_coupling(
    trial_id,
    trial_metadata,
    tensor_A,
    tensor_B,
    neuron_metadata_A,
    subpopulation_A,
    subpopulation_B,
    condition,
    bin_size_ms=1,
    max_lag_ms=100,
    plot_strengths=True,
    plot_median_stpr=True,
    plot_each_neuron=False,
    plot_delays=False,
    trial_id_col="trial_number",
    tensor_trial_idx_col="tensor_trial_idx",
    neuron_id_col="neuron_id",
    tensor_neuron_idx_col="tensor_neuron_idx"
):
    """
    Analyse coupling between each neuron in population A and population B
    for one trial.

    The function first maps the original trial identifier to its row in the
    activity tensors. It then extracts the activity of both populations for
    that trial and processes each neuron in A separately. Neurons whose
    activity sums to zero are skipped. For every remaining neuron, the
    function computes an stPR profile against the B population, extracts
    the stPR value at zero lag as coupling strength, and estimates a
    descriptive coupling delay from the filtered stPR profile.

    The function also calculates the median coupling strength and median
    coupling delay across the analysed neurons. These are medians of the
    finite values; invalid values are ignored by `summarize_coupling`.

    Parameters
    ----------
    trial_id : int, str, or other scalar identifier
        Original trial identifier. It is matched against the column named
        by `trial_id_col`. This is not the tensor row index.

    trial_metadata : pandas.DataFrame
        Table linking original trial identifiers to tensor row indices.
        It must contain the columns named by `trial_id_col` and
        `tensor_trial_idx_col`. The selected original trial ID must occur
        exactly once.

    tensor_A : array-like, shape (n_trials, n_neurons_A, n_time_bins)
        Binned activity for population A. The second axis defines the
        neuron order used to align `neuron_metadata_A`.

    tensor_B : array-like, shape (n_trials, n_neurons_B, n_time_bins)
        Binned activity for population B. Its trial and time axes must
        correspond to those of `tensor_A`.

    neuron_metadata_A : pandas.DataFrame or None
        Metadata for population A. When provided, it must have exactly
        one row per neuron in `tensor_A`, in the same order as the tensor's
        neuron axis. It must contain the column named by `neuron_id_col`.
        If the column named by `tensor_neuron_idx_col` is present, its value
        is returned as the tensor index; otherwise the row position is
        used. If metadata are None, the local neuron position is used for
        both the reported neuron ID and tensor index.

    subpopulation_A : str
        Label for the population whose neurons are analysed individually.
        It is stored in the result dictionary and used in validation
        messages.

    subpopulation_B : str
        Label for the population whose activity is used as the reference
        population signal. It is stored in the result dictionary and used
        in validation messages.

    condition : str
        Behavioural condition label included in result metadata and plot
        titles.

    bin_size_ms : float, default=1
        Width of one time bin, in milliseconds. It converts lag-bin
        positions to milliseconds and is passed to both the stPR and delay
        calculations. Must be greater than zero.

    max_lag_ms : float, default=100
        Maximum absolute lag included in the stPR profile, in milliseconds.
        The number of bins is calculated as
        `round(max_lag_ms / bin_size_ms)`. The lag vector includes negative
        and positive lags and zero.

    plot_strengths : bool, default=True
        If True, plot a histogram of the finite zero-lag coupling strengths
        for this trial. The title contains the original trial ID. No plot
        is generated if there are no finite strengths.

    plot_median_stpr : bool, default=True
        If True, plot the median stPR profile across analysed neurons for
        this trial when at least one profile is available.

    plot_each_neuron : bool, default=False
        If True, `compute_stpr` generates two plots for every analysed
        neuron: the stPR-versus-lag profile and the target spikes together
        with the baseline-centred B population activity. The plot titles
        include the original trial ID and neuron ID. This can generate
        many figures for a large population.

    plot_delays : bool, default=False
        If True, plot a histogram of the finite delay estimates for this
        trial. The title contains the original trial ID.

    trial_id_col : str, default="trial_number"
        Name of the column in `trial_metadata` that contains the original
        trial identifiers.

    tensor_trial_idx_col : str, default="tensor_trial_idx"
        Name of the column in `trial_metadata` that contains the row index
        used to select the trial from both tensors.

    neuron_id_col : str, default="neuron_id"
        Name of the column in `neuron_metadata_A` containing the original
        neuron identifiers.

    tensor_neuron_idx_col : str, default="tensor_neuron_idx"
        Optional name of the column in `neuron_metadata_A` containing the
        tensor neuron index. If this column is absent, the metadata row
        position is returned as the tensor index.

    Returns
    -------
    results : dict
        Result dictionary with these entries:

        trial_id : scalar
            Original trial identifier supplied to the function.

        trial_idx : int
            Row index selected from `tensor_A` and `tensor_B`.

        subpopulation_A, subpopulation_B : str
            Population labels supplied to the function.

        neuron_results : list of dict
            One dictionary per neuron in A that was analysed. Each entry
            contains `neuron_id`, `tensor_neuron_idx`, `coupling_strength`,
            `coupling_delay_ms`, `lags_ms`, `stpr`, and `filtered_stpr`.
            The `stpr` and `filtered_stpr` entries are arrays aligned to
            `lags_ms`.

        coupling_strengths : numpy.ndarray, shape (n_analyzed_neurons,)
            Zero-lag stPR value for each analysed neuron. Values are not
            converted to absolute values; negative values are retained.

        median_coupling_strength : float
            Median of the finite values in `coupling_strengths`. NaN is
            returned if there are no finite values.

        coupling_delays_ms : numpy.ndarray, shape (n_analyzed_neurons,)
            Delay estimate for each analysed neuron, in milliseconds.

        median_coupling_delay_ms : float
            Median of the finite values in `coupling_delays_ms`. NaN is
            returned if there are no finite values. This field is also used
            by `analyze_all_trials_coupling`.

        n_analyzed_neurons : int
            Number of neurons for which the function computed an stPR
            profile (neurons with activity sum equal to zero are excluded).

        n_skipped_neurons : int
            Number of neurons skipped because their activity sum was zero.
    """

    # 1. Map the original trial ID to its tensor row
    selected_trial = trial_metadata.loc[
        trial_metadata[trial_id_col] == trial_id
    ]

    if selected_trial.empty:
        raise ValueError(f"Trial {trial_id} was not found.")
    if len(selected_trial) > 1:
        raise ValueError(f"Trial ID {trial_id} is not unique.")

    trial_idx = int(selected_trial[tensor_trial_idx_col].iloc[0])

    # 2. Validate tensors
    tensor_A = np.asarray(tensor_A)
    tensor_B = np.asarray(tensor_B)

    if tensor_A.ndim != 3 or tensor_B.ndim != 3:
        raise ValueError("Both tensors must have three dimensions.")
    if tensor_A.shape[0] != tensor_B.shape[0]:
        raise ValueError("Tensors must contain the same number of trials.")
    if tensor_A.shape[2] != tensor_B.shape[2]:
        raise ValueError("Tensors must share the same time axis.")
    if not 0 <= trial_idx < tensor_A.shape[0]:
        raise IndexError("tensor_trial_idx is outside the available trial range.")
    if tensor_A.shape[1] == 0:
        raise ValueError(f"No neurons found in {subpopulation_A}.")
    if tensor_B.shape[1] == 0:
        raise ValueError(f"No neurons found in {subpopulation_B}.")
    if bin_size_ms <= 0:
        raise ValueError("bin_size_ms must be positive.")
    if max_lag_ms < 0:
        raise ValueError("max_lag_ms must be non-negative.")

    if neuron_metadata_A is not None:
        if len(neuron_metadata_A) != tensor_A.shape[1]:
            raise ValueError(
                "neuron_metadata_A must contain one row per neuron "
                "in tensor_A, in tensor order."
            )
        if neuron_id_col not in neuron_metadata_A.columns:
            raise ValueError(
                f"'{neuron_id_col}' is missing from neuron_metadata_A."
            )

    # 3. Extract the selected trial: (neurons, time bins)
    activity_A = tensor_A[trial_idx]
    activity_B = tensor_B[trial_idx]

    neuron_results = []
    n_skipped_neurons = 0
    stpr_profiles = []

    # Check whether population B has any activity in this trial
    population_mean_activity = activity_B.mean(axis=1).sum()

    if np.isclose(population_mean_activity, 0):

        print(
            f"Skipping trial {trial_id}: "
            f"Population B ({subpopulation_B}) has zero activity."
        )

        max_lag_bins = int(round(max_lag_ms / bin_size_ms))
        lags_ms = np.arange(-max_lag_bins, max_lag_bins + 1) * bin_size_ms

        return {
            "trial_id": trial_id,
            "trial_idx": trial_idx,
            "subpopulation_A": subpopulation_A,
            "subpopulation_B": subpopulation_B,
            "neuron_results": [],
            "coupling_strengths": np.array([]),
            "median_coupling_strength": np.nan,
            "median_stpr_profile": np.full(len(lags_ms), np.nan),
            "coupling_delays_ms": np.array([]),
            "median_coupling_delay_ms": np.nan,
            "n_analyzed_neurons": 0,
            "n_skipped_neurons": len(activity_A),
            "status": "skipped_zero_population_activity"
        }

    # 4. Analyze each neuron in A
    for neuron_idx, target_activity in enumerate(activity_A):

        if np.sum(target_activity) == 0:
            n_skipped_neurons += 1
            continue

        if neuron_metadata_A is not None:
            neuron_info = neuron_metadata_A.iloc[neuron_idx]
            neuron_id = neuron_info[neuron_id_col]
            if tensor_neuron_idx_col in neuron_metadata_A.columns:
                tensor_neuron_idx = neuron_info[tensor_neuron_idx_col]
            else:
                tensor_neuron_idx = neuron_idx
        else:
            neuron_id = neuron_idx
            tensor_neuron_idx = neuron_idx

        # Compute stPR and optionally plot this neuron's profiles
        lags_ms, stpr = compute_stpr(
            target_activity,
            activity_B,
            max_lag_ms=max_lag_ms,
            bin_size_ms=bin_size_ms,
            plot_stpr=plot_each_neuron,
            plot_activity=plot_each_neuron,
            trial_id=trial_id,
            neuron_id=neuron_id,
            subpopulation_A=subpopulation_A,
            subpopulation_B=subpopulation_B,
            condition=condition  
        )

        # Coupling strength is the stPR value at zero lag
        strength = extract_coupling_strength(lags_ms, stpr)

        # Estimate coupling delay from the filtered stPR profile
        try:
            delay_ms, filtered_stpr = compute_coupling_delay(
                lags_ms,
                stpr,
                cutoff_hz=20,
                bin_size_ms=bin_size_ms,
            )

        except (ValueError, TypeError):
            # Keep the strength result even if a delay cannot be estimated
            delay_ms = np.nan
            filtered_stpr = np.full_like(stpr, np.nan, dtype=float)

        neuron_results.append({
            "neuron_id": neuron_id,
            "tensor_neuron_idx": tensor_neuron_idx,
            "coupling_strength": strength,
            "coupling_delay_ms": delay_ms,
            "lags_ms": lags_ms,
            "stpr": stpr,
            "filtered_stpr": filtered_stpr,
        })

        stpr_profiles.append(stpr)

    # 5. Summarize zero-lag coupling strengths
    all_strengths = np.asarray(
        [result["coupling_strength"] for result in neuron_results],
        dtype=float,
    )
    median_strength = summarize_coupling(all_strengths)

    if plot_strengths and np.isfinite(all_strengths).any():
        plot_coupling_strength_histogram(
            all_strengths,
            median_strength,
            trial_id=trial_id,
            subpopulation_A=subpopulation_A,
            subpopulation_B=subpopulation_B,
            num_neurons_A=len(neuron_results),
            num_neurons_B=len(activity_B),
            condition=condition
        )

    median_stpr_profile = np.nanmedian(np.asarray(stpr_profiles), axis=0)

    if plot_median_stpr:

        title_prefix = f"Trial {trial_id} - {condition} | Population A: {subpopulation_A} (n= {len(neuron_results)}) - Population B: {subpopulation_B} (n = {len(activity_B)})"

        plt.figure(figsize=(8, 4))
        plt.plot(lags_ms, median_stpr_profile)
        plt.axvline(0, linestyle="--", color="black", label="Zero lag")
        plt.xlabel("Time lag (ms)")
        plt.ylabel("stPR")
        plt.title(f"Median stPR profile | {title_prefix}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 6. Collect and summarize coupling delays
    all_delays = np.asarray(
        [result["coupling_delay_ms"] for result in neuron_results],
        dtype=float,
    )
    median_delay = summarize_coupling(all_delays)

    if plot_delays and np.isfinite(all_delays).any():
        plot_coupling_delay_histogram(all_delays, trial_id=trial_id)

    return {
        "trial_id": trial_id,
        "trial_idx": trial_idx,
        "subpopulation_A": subpopulation_A,
        "subpopulation_B": subpopulation_B,
        "neuron_results": neuron_results,
        "coupling_strengths": all_strengths,
        "median_coupling_strength": median_strength,
        "median_stpr_profile": median_stpr_profile,
        "coupling_delays_ms": all_delays,
        "median_coupling_delay_ms": median_delay,
        "n_analyzed_neurons": len(neuron_results),
        "n_skipped_neurons": n_skipped_neurons,
        "status": "analyzed"
    }


# ============================================================
# STPR COMPUTATION
# ============================================================

def compute_stpr(
    target_activity,
    population_activity,
    max_lag_ms=100,
    bin_size_ms=1,
    plot_stpr=False,
    plot_activity=False,
    trial_id=None,
    neuron_id=None,
    subpopulation_A=None,
    subpopulation_B=None,
    condition=None
):
    """
    Compute the spike-triggered population-rate (stPR) profile for one
    neuron in population A relative to a population of neurons in B.

    The function converts the B activity into a single baseline-centred
    population signal and evaluates that signal at a set of time lags
    around the target neuron's spikes.

    Parameters
    ----------
    target_activity : array-like, shape (n_time_bins,)
        Binned spike counts of one target neuron in population A. Bins
        with values greater than zero are treated as spike-containing
        bins. The spike count in each such bin is used as a weight in the
        average.

    population_activity : array-like, shape (n_neurons_B, n_time_bins)
        Binned spike counts for all neurons in population B during the
        same trial and time bins as `target_activity`.

    max_lag_ms : float, default=100
        Maximum absolute lag to calculate, in milliseconds. It is
        converted to bins using `round(max_lag_ms / bin_size_ms)`. Both
        endpoints and zero are included in the lag vector.

    bin_size_ms : float, default=1
        Duration of each time bin in milliseconds. Must be positive.

    plot_stpr : bool, default=False
        If True, plot the calculated stPR values against lag in
        milliseconds. A vertical dashed line marks zero lag. The title
        includes `trial_id` and `neuron_id`.

    subpopulation_A, subpopulation_B : str or None, default=None
        Optional population labels included in figure titles.

    condition : str or None, default=None
        Optional behavioural condition label included in figure titles.

    plot_activity : bool, default=False
        If True, plot two panels sharing a time axis. The upper panel marks
        target-neuron spike-containing bins. The lower panel shows the
        summed B activity after subtracting each B neuron's mean. A dashed
        horizontal line marks zero baseline in the lower panel.

    trial_id : scalar or None, default=None
        Optional original trial identifier used only in plot titles. It
        does not affect the calculation.

    neuron_id : scalar or None, default=None
        Optional original neuron identifier used only in plot titles. It
        does not affect the calculation.

    Returns
    -------
    lags_ms : numpy.ndarray, shape (2 * max_lag_bins + 1,)
        Lag positions in milliseconds, increasing from the most negative
        lag to the most positive lag and including zero.

    stpr : numpy.ndarray, same shape as `lags_ms`
        Normalized stPR value at each lag. Positive values indicate that
        the sampled summed B activity is above its trial-wide baseline at
        the relevant time relative to target spikes; negative values
        indicate that it is below baseline. A lag remains NaN if it has
        no valid target-spike samples.
    """

    target_activity = np.asarray(target_activity, dtype=float)
    population_activity = np.asarray(population_activity, dtype=float)

    if target_activity.ndim != 1:
        raise ValueError("target_activity must be a 1D array.")
    if population_activity.ndim != 2:
        raise ValueError("population_activity must be a 2D array.")
    if population_activity.shape[1] != len(target_activity):
        raise ValueError("Target and population must share a time axis.")
    if population_activity.shape[0] == 0:
        raise ValueError("population_activity contains no neurons.")
    if bin_size_ms <= 0:
        raise ValueError("bin_size_ms must be positive.")

    # Mean activity of each B neuron across time
    mean_rates = population_activity.mean(axis=1)

    # Sum of baseline-centred activity across B neurons
    centered_population = (
        population_activity - mean_rates[:, None]
    ).sum(axis=0)

    # Normalization denominator: mean total population activity
    denominator = mean_rates.sum()
    n_spikes = target_activity.sum()

    if n_spikes == 0:
        raise ValueError("Target neuron has no spikes.")
    if np.isclose(denominator, 0):
        raise ValueError("Population mean activity is zero.")

    max_lag_bins = int(round(max_lag_ms / bin_size_ms))
    lags_bins = np.arange(-max_lag_bins, max_lag_bins + 1)
    lags_ms = lags_bins * bin_size_ms
    stpr = np.full(len(lags_bins), np.nan, dtype=float)

    # Bins containing target-neuron spikes
    spike_bins = np.flatnonzero(target_activity > 0)

    for k, lag in enumerate(lags_bins):
        population_bins = spike_bins - lag

        # Discard samples outside the trial
        valid = (
            (population_bins >= 0)
            & (population_bins < len(centered_population))
        )
        if not np.any(valid):
            continue

        # Preserve spike counts if a bin contains multiple spikes
        spike_weights = target_activity[spike_bins[valid]]
        population_values = centered_population[population_bins[valid]]

        stpr[k] = np.sum(
            spike_weights * population_values
        ) / (spike_weights.sum() * denominator)

    title_prefix = f"Trial {trial_id} ({condition})| Neuron {neuron_id} from Population A: {subpopulation_A} | Population B: {subpopulation_B} (n = {len(population_activity)})"

    if plot_stpr:
        plt.figure(figsize=(8, 4))
        plt.plot(lags_ms, stpr)
        plt.axvline(0, linestyle="--", color="black", label="Zero lag")
        plt.xlabel("Time lag (ms)")
        plt.ylabel("stPR")
        plt.title(f"stPR profile | {title_prefix}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    if plot_activity:
        time_ms = np.arange(len(target_activity)) * bin_size_ms
        fig, axes = plt.subplots(
            2, 1, figsize=(12, 5), sharex=True,
            gridspec_kw={"height_ratios": [1, 2]},
        )

        for bin_idx in spike_bins:
            spike_count = int(target_activity[bin_idx])
            axes[0].vlines(time_ms[bin_idx], 0, spike_count)

        axes[0].set_ylabel("Target neuron")
        axes[0].set_yticks([])
        axes[0].set_title(f"Target spikes | {title_prefix}")

        axes[1].plot(time_ms, centered_population)
        axes[1].axhline(0, linestyle="--", color="red")
        axes[1].set_xlabel("Time (ms)")
        axes[1].set_ylabel("Population activity\n(relative to baseline)")

        plt.tight_layout()
        plt.show()

    return lags_ms, stpr


# ============================================================
# COUPLING STRENGTH
# ============================================================

def extract_coupling_strength(lags_ms, stpr):
    """
    Extract coupling strength as the stPR value at zero milliseconds.

    In this analysis, coupling strength is defined specifically as the
    stPR value at zero lag. This function does not find the maximum of the
    stPR profile or take its absolute value.

    Parameters
    ----------
    lags_ms : array-like, shape (n_lags,)
        Lag coordinates in milliseconds, normally returned by
        `compute_stpr`. The array must contain a value numerically close
        to zero.

    stpr : array-like, shape (n_lags,)
        stPR value corresponding to each entry in `lags_ms`. The two
        arrays are expected to have matching lengths.

    Returns
    -------
    coupling_strength : scalar
        The stPR value at the first lag position for which
        `np.isclose(lags_ms, 0)` is True. The value may be positive,
        negative, or NaN.
    """

    lags_ms = np.asarray(lags_ms)
    stpr = np.asarray(stpr)

    zero_idx = np.flatnonzero(np.isclose(lags_ms, 0))
    if len(zero_idx) == 0:
        raise ValueError("Zero lag is not present in lags_ms.")

    return stpr[zero_idx[0]]


def summarize_coupling(coupling_values):
    """
    Return the median of the finite values in a collection of measurements.

    The helper is used for both zero-lag coupling strengths and coupling
    delay estimates. It removes NaN and positive or negative infinity
    before calculating the median. Negative finite values are retained.

    Parameters
    ----------
    coupling_values : array-like
        Numeric values to summarize. In this script, the input is usually
        a one-dimensional array containing one measurement per neuron or
        one measurement per trial.

    Returns
    -------
    median_value : float
        Median of all finite input values. Returns `np.nan` if the input
        is empty or contains no finite values.
    """

    values = np.asarray(coupling_values, dtype=float)
    finite_values = values[np.isfinite(values)]

    if len(finite_values) == 0:
        return np.nan

    return np.median(finite_values)


# ============================================================
# COUPLING DELAY
# ============================================================

def compute_coupling_delay(
    lags_ms,
    stpr,
    cutoff_hz=20,
    bin_size_ms=1,
):
    """
    Estimate a descriptive delay from the shape of an stPR profile.

    The function low-pass filters the stPR profile and calculates the
    centre of mass of the filtered curve after min-max normalization. The
    normalization maps the profile to non-negative weights between zero
    and one; the lag values are then averaged using those weights.

    Parameters
    ----------
    lags_ms : array-like, shape (n_lags,)
        Lag coordinates in milliseconds corresponding to the stPR samples.
        They are expected to be ordered and equally spaced according to
        `bin_size_ms`; this spacing is not explicitly checked.

    stpr : array-like, shape (n_lags,)
        stPR profile to filter. It must have the same length as
        `lags_ms`. At least two finite values are required. Non-finite
        values are interpolated before filtering.

    cutoff_hz : float, default=20
        Low-pass filter cutoff frequency in hertz. It must be greater
        than zero and below the Nyquist frequency.

    bin_size_ms : float, default=1
        Time between adjacent samples, in milliseconds. The sampling rate
        passed to SciPy is calculated as `1000 / bin_size_ms` hertz.

    Returns
    -------
    delay_ms : float
        Centre-of-mass lag in milliseconds. Returns NaN if the filtered
        profile is effectively constant or if the normalized weights sum
        to approximately zero.

    filtered_stpr : numpy.ndarray, shape (n_lags,)
        Low-pass-filtered stPR values before min-max normalization. This
        is the profile used to calculate the delay.
    """

    lags_ms = np.asarray(lags_ms, dtype=float)
    stpr = np.asarray(stpr, dtype=float)

    if lags_ms.ndim != 1 or stpr.ndim != 1:
        raise ValueError("lags_ms and stpr must be 1D arrays.")
    if len(lags_ms) != len(stpr):
        raise ValueError("lags_ms and stpr must have the same length.")
    if len(stpr) < 2:
        raise ValueError("At least two stPR values are required.")
    if bin_size_ms <= 0:
        raise ValueError("bin_size_ms must be positive.")

    finite_mask = np.isfinite(stpr)
    if finite_mask.sum() < 2:
        raise ValueError("Not enough valid stPR values to calculate delay.")

    if not np.all(finite_mask):
        stpr = np.interp(
            lags_ms,
            lags_ms[finite_mask],
            stpr[finite_mask],
        )

    sampling_rate = 1000 / bin_size_ms
    if not 0 < cutoff_hz < sampling_rate / 2:
        raise ValueError("Cutoff must be below the Nyquist frequency.")

    sos = butter(
        4,
        cutoff_hz,
        btype="lowpass",
        fs=sampling_rate,
        output="sos",
    )

    filtered_stpr = sosfiltfilt(sos, stpr)

    profile_min = filtered_stpr.min()
    profile_max = filtered_stpr.max()

    if np.isclose(profile_max, profile_min):
        return np.nan, filtered_stpr

    normalized_profile = (
        (filtered_stpr - profile_min) / (profile_max - profile_min)
    )

    total_weight = normalized_profile.sum()
    if np.isclose(total_weight, 0):
        delay_ms = np.nan
    else:
        delay_ms = np.sum(normalized_profile * lags_ms) / total_weight

    return delay_ms, filtered_stpr


# ============================================================
# PLOTTING HELPERS
# ============================================================

def plot_coupling_strength_histogram(
    all_strengths,
    median,
    trial_id=None,
    bins=30,
    subpopulation_A=None,
    subpopulation_B=None,
    num_neurons_A=None,
    num_neurons_B=None,
    condition=None
):
    """
    Plot a histogram of zero-lag coupling strengths across neurons.

    Non-finite values are removed before plotting. A vertical dashed line
    marks the median value passed to the function. The figure title
    includes the trial identifier so that plots from different trials
    can be distinguished.

    Parameters
    ----------
    all_strengths : array-like
        Coupling-strength measurements, normally one zero-lag stPR value
        per analysed neuron in a trial.

    median : float
        Median coupling strength to show as a vertical reference line.
        Normally this is the finite median calculated by
        `summarize_coupling` from `all_strengths`.

    trial_id : scalar or None, default=None
        Original trial identifier displayed in the figure title.

    subpopulation_A, subpopulation_B : str or None, default=None
        Population labels displayed in the figure title.

    num_neurons_A, num_neurons_B : int or None, default=None
        Population sizes displayed in the figure title; they do not affect
        the histogram.

    condition : str or None, default=None
        Behavioural condition displayed in the figure title.

    bins : int or array-like, default=30
        Histogram bin specification passed directly to
        `matplotlib.pyplot.hist`. An integer gives the number of bins; an
        array-like value can specify bin edges.

    Returns
    -------
    None
        Displays a Matplotlib figure. If no finite strengths are supplied,
        prints a message and returns without displaying a histogram.
    """

    values = np.asarray(all_strengths, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        print(f"No valid coupling strengths to plot for trial {trial_id}.")
        return

    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins, color="pink", edgecolor="black")
    plt.axvline(
        median,
        linestyle="--",
        label=f"Median = {median:.4g}",
    )
    plt.xlabel("Coupling strength (stPR at zero lag)")
    plt.ylabel("Number of neurons")
    plt.title(f"Coupling strength distribution | Trial {trial_id} ({condition}) | Population A: {subpopulation_A} (n = {num_neurons_A}) | Population B: {subpopulation_B} (n = {num_neurons_B})")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_coupling_delay_histogram(delays_ms, trial_id=None, bins=30):
    """
    Plot a histogram of coupling-delay estimates across neurons.

    Non-finite delay estimates are removed before plotting. The figure
    contains a dashed vertical line at zero milliseconds and a dotted
    vertical line at the median of the finite delay estimates. The title
    includes the original trial identifier.

    Parameters
    ----------
    delays_ms : array-like
        Per-neuron coupling-delay estimates in milliseconds, normally
        returned as `coupling_delays_ms` by `analyze_trial_coupling`.

    trial_id : scalar or None, default=None
        Original trial identifier displayed in the figure title.

    bins : int or array-like, default=30
        Histogram bin specification passed directly to
        `matplotlib.pyplot.hist`.

    Returns
    -------
    None
        Displays a Matplotlib figure. If no finite delays are supplied,
        prints a message and returns without displaying a histogram.
    """

    delays = np.asarray(delays_ms, dtype=float)
    delays = delays[np.isfinite(delays)]

    if len(delays) == 0:
        print(f"No valid coupling delays to plot for trial {trial_id}.")
        return

    plt.figure(figsize=(8, 5))
    plt.hist(delays, bins=bins, edgecolor="black")
    plt.axvline(0, linestyle="--", label="Zero delay")
    plt.axvline(
        np.median(delays),
        linestyle=":",
        label=f"Median = {np.median(delays):.3g} ms",
    )
    plt.xlabel("Coupling delay (ms)")
    plt.ylabel("Number of neurons")
    plt.title(f"Coupling delay distribution | Trial {trial_id}")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# BATCH ANALYSIS: ALL TRIALS
# ============================================================

def analyze_all_trials_coupling(
    trial_metadata,
    tensor_A,
    tensor_B,
    neuron_metadata_A,
    subpopulation_A,
    subpopulation_B,
    condition,
    session_id,
    bin_size_ms=1,
    max_lag_ms=100,
    plot_strengths_session=True,
    plot_median_stpr_session=True,
    plot_strengths=False,
    plot_median_stpr=False,
    plot_each_neuron=False,
    plot_delays=False,
    trial_id_col="trial_number",
    tensor_trial_idx_col="tensor_trial_idx",
    neuron_id_col="neuron_id",
    tensor_neuron_idx_col="tensor_neuron_idx",
):
    """
    Run the single-trial coupling analysis for every trial in the metadata.

    This function sorts the trial metadata by tensor row index and calls
    `analyze_trial_coupling` once for each original trial identifier. All
    per-neuron stPR profiles, coupling strengths, and delay estimates are
    computed in the single-trial function. The batch function collects
    those outputs and calculates summaries across trials; it does not
    recompute the stPR profiles or delay estimates itself.

    Parameters
    ----------
    trial_metadata : pandas.DataFrame
        Trial mapping table. It must contain the columns named by
        `trial_id_col` and `tensor_trial_idx_col`. Rows are processed in
        ascending order of the tensor index.

    tensor_A : array-like, shape (n_trials, n_neurons_A, n_time_bins)
        Binned activity tensor for population A.

    tensor_B : array-like, shape (n_trials, n_neurons_B, n_time_bins)
        Binned activity tensor for population B. Its trial and time axes
        must correspond to those of `tensor_A`.

    neuron_metadata_A : pandas.DataFrame or None
        Metadata for population A, aligned row-by-row with the neuron axis
        of `tensor_A`. See `analyze_trial_coupling` for the required
        `neuron_id_col` and optional tensor-index column.

    subpopulation_A : str
        Label for the target population whose neurons are analysed
        individually.

    subpopulation_B : str
        Label for the population used to construct the reference activity.

    condition : str
        Behavioural condition label included in the result and plot titles.

    session_id : str
        Session identifier used in session-level plot titles.

    bin_size_ms : float, default=1
        Width of one time bin in milliseconds. Passed to every
        single-trial analysis.

    max_lag_ms : float, default=100
        Maximum absolute stPR lag in milliseconds. Passed to every
        single-trial analysis.

    plot_strengths : bool, default=False
        If True, plot a zero-lag coupling-strength histogram for each
        trial. This is passed to `analyze_trial_coupling`.

    plot_median_stpr : bool, default=False
        If True, plot the median stPR profile for each trial.

    plot_each_neuron : bool, default=False
        If True, create the stPR and activity plots for every analysed
        neuron in every trial. This can create a large number of figures.

    plot_delays : bool, default=False
        If True, plot a delay histogram for each trial.

    plot_strengths_session : bool, default=True
        If True, plot a histogram of pooled coupling strengths across the
        session after all trials are processed.

    plot_median_stpr_session : bool, default=True
        If True, plot the session-level median stPR profile when profiles
        are available.

    trial_id_col : str, default="trial_number"
        Column in `trial_metadata` containing the original trial IDs.

    tensor_trial_idx_col : str, default="tensor_trial_idx"
        Column in `trial_metadata` containing the tensor row indices.

    neuron_id_col : str, default="neuron_id"
        Column in `neuron_metadata_A` containing original neuron IDs.

    tensor_neuron_idx_col : str, default="tensor_neuron_idx"
        Optional column in `neuron_metadata_A` containing tensor neuron
        indices. If absent, the metadata row position is used.

    Returns
    -------
    batch_results : dict
        Dictionary containing the per-trial results and across-trial
        summaries:

        trial_results : list of dict
            Complete result dictionary from `analyze_trial_coupling` for
            each processed trial, in ascending tensor-index order.

        trial_ids : numpy.ndarray, shape (n_trials_processed,)
            Original trial IDs in processing order.

        median_coupling_strengths : numpy.ndarray, shape (n_trials_processed,)
            Median finite neuron-level coupling strength for each trial.
            A value is NaN when that trial has no finite strengths.

        median_coupling_delays_ms : numpy.ndarray, shape (n_trials_processed,)
            Median finite neuron-level delay for each trial, in ms. A value
            is NaN when that trial has no finite delay estimates.

        mean_trial_median_strength : float
            Arithmetic mean of the finite per-trial median strengths. Each
            trial contributes one median, so trials are equally weighted.

        median_trial_median_strength : float
            Median across the finite per-trial median strengths.

        pooled_median_coupling_strength : float
            Median of all finite individual-neuron strengths pooled across
            trials. Unlike the trial-median summaries, trials with more
            analysed neurons contribute more measurements to this pool.

        mean_trial_median_delay_ms : float
            Arithmetic mean of the finite per-trial median delays.

        median_trial_median_delay_ms : float
            Median across finite per-trial median delays.

        pooled_median_coupling_delay_ms : float
            Median of all finite individual-neuron delay estimates pooled
            across trials.

        all_coupling_strengths : numpy.ndarray
            Concatenated individual-neuron strengths from all trials.
            Non-finite values, if present, are retained in this array.

        all_coupling_delays_ms : numpy.ndarray
            Concatenated individual-neuron delay estimates from all trials.
            Non-finite values, if present, are retained in this array.

        n_analyzed_trials : int
            Number of trial rows processed successfully.

        n_valid_strength_measurements : int
            Number of finite individual-neuron strength measurements across
            all processed trials.

        n_valid_delay_measurements : int
            Number of finite individual-neuron delay measurements across
            all processed trials.

    Notes
    -----
    The function provides two distinct ways to summarize across trials:

    1. Trial-level summaries (mean or median of trial medians): each trial
       contributes one value, regardless of how many neurons were analysed
       in that trial.
    2. Pooled summaries: all individual-neuron measurements are combined
       first, so trials with more analysed neurons contribute more values.

    These quantities answer different questions and should not be treated
    as interchangeable. Delay summaries inherit the interpretation limits
    of `compute_coupling_delay`.
    """

    required_cols = [trial_id_col, tensor_trial_idx_col]
    missing_cols = [
        col for col in required_cols if col not in trial_metadata.columns
    ]
    if missing_cols:
        raise ValueError(f"Missing trial metadata columns: {missing_cols}")

    # Sort by tensor row to preserve the tensor's trial order
    trials_to_analyze = trial_metadata.sort_values(
        tensor_trial_idx_col
    )

    trial_results = []
    trial_ids = []
    median_coupling_strengths = []
    median_coupling_delays_ms = []
    all_coupling_strengths = []
    all_coupling_delays_ms = []
    median_stpr_profiles = []
    skipped_trial_ids = []

    for trial_id in trials_to_analyze[trial_id_col]:
        result = analyze_trial_coupling(
            trial_id=trial_id,
            trial_metadata=trial_metadata,
            tensor_A=tensor_A,
            tensor_B=tensor_B,
            neuron_metadata_A=neuron_metadata_A,
            subpopulation_A=subpopulation_A,
            subpopulation_B=subpopulation_B,
            condition=condition,
            bin_size_ms=bin_size_ms,
            max_lag_ms=max_lag_ms,
            plot_strengths=plot_strengths,
            plot_median_stpr=plot_median_stpr,
            plot_each_neuron=plot_each_neuron,
            plot_delays=plot_delays,
            trial_id_col=trial_id_col,
            tensor_trial_idx_col=tensor_trial_idx_col,
            neuron_id_col=neuron_id_col,
            tensor_neuron_idx_col=tensor_neuron_idx_col,
        )

        trial_results.append(result)

        if result["status"] != "analyzed":
            skipped_trial_ids.append(trial_id)

        trial_ids.append(trial_id)
        median_coupling_strengths.append(
            result["median_coupling_strength"]
        )
        median_coupling_delays_ms.append(
            result["median_coupling_delay_ms"]
        )

        if result["n_analyzed_neurons"] > 0:
            median_stpr_profiles.append(
                result["median_stpr_profile"]
            )
            
        all_coupling_strengths.extend(
            result["coupling_strengths"].tolist()
        )
        all_coupling_delays_ms.extend(
            result["coupling_delays_ms"].tolist()
        )

    median_coupling_strengths = np.asarray(
        median_coupling_strengths, dtype=float
    )
    median_coupling_delays_ms = np.asarray(
        median_coupling_delays_ms, dtype=float
    )
    median_stpr_profiles = np.asarray(
            median_stpr_profiles, dtype=float
    )
    all_coupling_strengths = np.asarray(
        all_coupling_strengths, dtype=float
    )
    all_coupling_delays_ms = np.asarray(
        all_coupling_delays_ms, dtype=float
    )

    valid_trial_strengths = median_coupling_strengths[
        np.isfinite(median_coupling_strengths)
    ]
    valid_trial_delays = median_coupling_delays_ms[
        np.isfinite(median_coupling_delays_ms)
    ]

    median_trial_median_strength = (
        np.median(valid_trial_strengths)
        if len(valid_trial_strengths) else np.nan
    )

    # Check whether each neuron fired at least once across all trials and time bins
    neuron_fired_A = np.any(tensor_A > 0, axis=(0, 2))
    n_firing_A = np.sum(neuron_fired_A)

    if plot_strengths_session:

        values = valid_trial_strengths

        if len(values) > 0:

            plt.figure(figsize=(8, 5))
            plt.hist(values, bins=30, color="pink", edgecolor="black")

            plt.axvline(
                median_trial_median_strength,
                linestyle="--",
                label=f"Median = {median_trial_median_strength:.4g}",
            )

            plt.xlabel("Trial median coupling strength (stPR at zero lag)")
            plt.ylabel("Number of trials")

            plt.title(
                f"Coupling strength across session {session_id} | "
                f"{condition} | "
                f"Population A: {subpopulation_A} "
                f"(n = {n_firing_A}) | "
                f"Population B: {subpopulation_B} "
                f"(n = {tensor_B.shape[1]})"
            )

            plt.legend()
            plt.tight_layout()
            plt.show()
        
    max_lag_bins = int(round(max_lag_ms / bin_size_ms))
    lags_ms = np.arange(-max_lag_bins, max_lag_bins + 1) * bin_size_ms

    if len(median_stpr_profiles) > 0:

        median_stpr_profiles = np.asarray(median_stpr_profiles, dtype=float)
        median_stpr_session = np.nanmedian(median_stpr_profiles, axis=0)

    else:

        median_stpr_profiles = np.empty((0, len(lags_ms)))
        median_stpr_session = np.full(len(lags_ms), np.nan)

    if plot_median_stpr_session:
        
        title_prefix = f"{condition} Trials | Population A: {subpopulation_A} (n= {n_firing_A}) - Population B: {subpopulation_B} (n = {tensor_B.shape[1]})"

        plt.figure(figsize=(8, 4))
        plt.plot(lags_ms, median_stpr_session)
        plt.axvline(0, linestyle="--", color="black", label="Zero lag")
        plt.xlabel("Time lag (ms)")
        plt.ylabel("stPR")
        plt.title(f"Median stPR profile across session {session_id}| {title_prefix}")
        plt.legend()
        plt.tight_layout()
        plt.show()
        #plot median_stpr_session

    return {
        "trial_results": trial_results,
        "trial_ids": np.asarray(trial_ids),
        "n_analyzed_trials": sum(
            r["status"] == "analyzed" for r in trial_results
        ),
        "n_skipped_trials": len(skipped_trial_ids),
        "skipped_trial_ids": np.asarray(skipped_trial_ids),
        "median_coupling_strengths": median_coupling_strengths,
        "median_coupling_delays_ms": median_coupling_delays_ms,
        "median_stpr_profiles": median_stpr_profiles,
        "median_stpr_session": median_stpr_session,
        "mean_trial_median_strength": (
            np.mean(valid_trial_strengths)
            if len(valid_trial_strengths) else np.nan
        ),
        "median_trial_median_strength": median_trial_median_strength,
        "pooled_median_coupling_strength": summarize_coupling(
            all_coupling_strengths
        ),
        "mean_trial_median_delay_ms": (
            np.mean(valid_trial_delays)
            if len(valid_trial_delays) else np.nan
        ),
        "median_trial_median_delay_ms": (
            np.median(valid_trial_delays)
            if len(valid_trial_delays) else np.nan
        ),
        "pooled_median_coupling_delay_ms": summarize_coupling(
            all_coupling_delays_ms
        ),
        "all_coupling_strengths": all_coupling_strengths,
        "all_coupling_delays_ms": all_coupling_delays_ms,
        "n_valid_strength_measurements": int(
            np.isfinite(all_coupling_strengths).sum()
        ),
        "n_valid_delay_measurements": int(
            np.isfinite(all_coupling_delays_ms).sum()
        ),
    }
