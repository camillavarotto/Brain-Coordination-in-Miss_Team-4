"""
Spike-triggered population-rate (stPR) coupling analysis.

Tensors must have shape:
    (n_trials, n_neurons, n_time_bins)

The rows of neuron_metadata_A must be in exactly the same order as
the neuron axis of tensor_A.

# TODO insert subpopulation names in the plot and numbers of neurons
# and trials analyzed, also plot a median of the whole stpr profile
# across neurons in analyze_trial_coupling

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt


# ============================================================
# TITLE HELPERS (presentation only)
# ============================================================

def _trial_label(trial_id, condition=None):
    """'Trial 1 (Hit)' or 'Trial 1' if no condition is given."""
    label = f"Trial {trial_id}"
    if condition is not None:
        label += f" ({condition})"
    return label


def _population_label(subpopulation_A=None, n_A=None,
                      subpopulation_B=None, n_B=None):
    """'Population A: ALM (n = 75) | Population B: wM2 (n = 80)'."""
    parts = []
    if subpopulation_A is not None:
        text = f"Population A: {subpopulation_A}"
        if n_A is not None:
            text += f" (n = {n_A})"
        parts.append(text)
    if subpopulation_B is not None:
        text = f"Population B: {subpopulation_B}"
        if n_B is not None:
            text += f" (n = {n_B})"
        parts.append(text)
    return " | ".join(parts)


def _join_title(*parts):
    return " | ".join(p for p in parts if p)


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
    plot_median_stpr=False,
    condition=None,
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
    trial_id : scalar
        Original trial identifier, matched against `trial_id_col`.
        This is not the tensor row index.
    trial_metadata : pandas.DataFrame
        Table linking original trial identifiers to tensor row indices.
    tensor_A : array-like, shape (n_trials, n_neurons_A, n_time_bins)
        Binned activity for population A.
    tensor_B : array-like, shape (n_trials, n_neurons_B, n_time_bins)
        Binned activity for population B (same trials and time axis as A).
    neuron_metadata_A : pandas.DataFrame or None
        One row per neuron in `tensor_A`, in tensor order.
    subpopulation_A, subpopulation_B : str
        Labels of the two populations (used in results and plot titles).
    bin_size_ms : float, default=1
        Width of one time bin in milliseconds.
    max_lag_ms : float, default=100
        Maximum absolute lag in the stPR profile, in milliseconds.
    plot_strengths : bool, default=True
        Plot a histogram of the zero-lag coupling strengths of this trial.
    plot_each_neuron : bool, default=False
        Plot the stPR profile and activity of every analysed neuron.
    plot_delays : bool, default=False
        Plot a histogram of the delay estimates of this trial.
    plot_median_stpr : bool, default=False
        Plot the median stPR profile across analysed neurons (per lag,
        ignoring NaN). Presentation only.
    condition : str or None, default=None
        Behavioural condition (e.g. "Hit" or "Miss"). Only used in plot
        titles and stored in the results.
    trial_id_col, tensor_trial_idx_col, neuron_id_col, tensor_neuron_idx_col : str
        Column names in the metadata tables.

    Returns
    -------
    results : dict
        trial_id, trial_idx, condition, subpopulation_A, subpopulation_B,
        neuron_results, coupling_strengths, median_coupling_strength,
        coupling_delays_ms, median_coupling_delay_ms, lags_ms,
        median_stpr, n_analyzed_neurons, n_skipped_neurons.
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
    n_B = activity_B.shape[0]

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
        plot_coupling_delay_histogram(
            all_delays, trial_id=trial_id, condition=condition,
            population_text=population_text,
        )

    return {
        "trial_id": trial_id,
        "trial_idx": trial_idx,
        "condition": condition,
        "subpopulation_A": subpopulation_A,
        "subpopulation_B": subpopulation_B,
        "neuron_results": neuron_results,
        "coupling_strengths": all_strengths,
        "median_coupling_strength": median_strength,
        "median_stpr_profile": median_stpr_profile,
        "coupling_delays_ms": all_delays,
        "median_coupling_delay_ms": median_delay,
        "lags_ms": lags_ms,
        "median_stpr": median_stpr,
        "n_analyzed_neurons": n_analyzed,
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
        Binned spike counts of one target neuron in population A. The
        spike count in each bin is used as a weight in the average.
    population_activity : array-like, shape (n_neurons_B, n_time_bins)
        Binned spike counts for all neurons in population B during the
        same trial and time bins as `target_activity`.
    max_lag_ms : float, default=100
        Maximum absolute lag in milliseconds.
    bin_size_ms : float, default=1
        Duration of each time bin in milliseconds.
    plot_stpr : bool, default=False
        Plot the stPR values against lag.
    plot_activity : bool, default=False
        Plot target spikes and the baseline-centred B population activity.
    trial_id, neuron_id : scalar or None
        Only used in plot titles.
    subpopulation_A, subpopulation_B : str or None
        Population names, only used in plot titles.
    condition : str or None
        Behavioural condition ("Hit"/"Miss"), only used in plot titles.

    Returns
    -------
    lags_ms : numpy.ndarray, shape (2 * max_lag_bins + 1,)
    stpr : numpy.ndarray, same shape as `lags_ms`
        Normalized stPR value at each lag (NaN if no valid samples).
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

    This does not find the maximum of the stPR profile or take its
    absolute value. The returned value may be positive, negative, or NaN.
    """

    lags_ms = np.asarray(lags_ms)
    stpr = np.asarray(stpr)

    zero_idx = np.flatnonzero(np.isclose(lags_ms, 0))
    if len(zero_idx) == 0:
        raise ValueError("Zero lag is not present in lags_ms.")

    return stpr[zero_idx[0]]


def summarize_coupling(coupling_values):
    """
    Return the median of the finite values (NaN if there are none).
    Negative finite values are retained.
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

    The stPR profile is low-pass filtered, min-max normalized to [0, 1],
    and its centre of mass (in ms) is returned together with the filtered
    profile. Returns NaN delay if the filtered profile is constant.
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
    """Histogram of zero-lag coupling strengths across neurons."""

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


def plot_median_stpr_profile(lags_ms, median_stpr, title="Median stPR profile"):
    """Median stPR profile across neurons against lag."""

    plt.figure(figsize=(8, 4))
    plt.plot(lags_ms, median_stpr)
    plt.axvline(0, linestyle="--", color="black", label="Zero lag")
    plt.xlabel("Time lag (ms)")
    plt.ylabel("stPR")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_coupling_delay_histogram(delays_ms, trial_id=None, bins=30,
                                  condition=None, population_text=None):
    """Histogram of coupling-delay estimates across neurons."""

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
    plt.title(_join_title("Coupling delay distribution",
                          _trial_label(trial_id, condition),
                          population_text))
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
    plot_median_stpr=False,
    condition=None,
    trial_id_col="trial_number",
    tensor_trial_idx_col="tensor_trial_idx",
    neuron_id_col="neuron_id",
    tensor_neuron_idx_col="tensor_neuron_idx",
):
    """
    Run the single-trial coupling analysis for every trial in the metadata.

    Calls `analyze_trial_coupling` once per trial (in tensor order) and
    summarizes across trials. `condition` and `plot_median_stpr` are
    passed through and only affect plots.

    Returns
    -------
    batch_results : dict
        trial_results, trial_ids, median_coupling_strengths,
        median_coupling_delays_ms, mean_trial_median_strength,
        median_trial_median_strength, pooled_median_coupling_strength,
        mean_trial_median_delay_ms, median_trial_median_delay_ms,
        pooled_median_coupling_delay_ms, all_coupling_strengths,
        all_coupling_delays_ms, n_analyzed_trials,
        n_valid_strength_measurements, n_valid_delay_measurements,
        condition.

    Notes
    -----
    Trial-level summaries (mean/median of trial medians) weight each trial
    equally; pooled summaries combine all neuron measurements first, so
    trials with more analysed neurons contribute more values.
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
            plot_median_stpr=plot_median_stpr,
            condition=condition,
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
        "condition": condition,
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