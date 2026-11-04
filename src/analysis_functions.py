# Cami
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt


def analyze_trial_coupling(
    trial_id,
    trial_metadata,
    tensor_A,
    tensor_B,
    neuron_metadata_A,
    subpopulation_A,
    subpopulation_B,
    bin_size_ms=1,
    max_lag_ms=100,
    plot_each_neuron=False,
    plot_delays=True,
    trial_id_col="trial_number"
):
    """
    Compute coupling between individual neurons in subpopulation A
    and the population activity in subpopulation B for one trial.

    Parameters
    ----------
    trial_id : int
        Original ID of the trial to analyze.

    trial_metadata : pandas.DataFrame
        Metadata for all trials, including trial_number and
        tensor_trial_idx.

    tensor_A : np.ndarray
        Spike-count tensor for population A.
        Shape: (n_trials, n_neurons_A, n_time_bins).

    tensor_B : np.ndarray
        Spike-count tensor for population B.
        Shape: (n_trials, n_neurons_B, n_time_bins).

    neuron_metadata_A : pandas.DataFrame or None
        Metadata corresponding to the neurons in tensor_A.
        Must contain one row per neuron, in tensor order.

    subpopulation_A : str
        Name of the population whose neurons are analyzed individually.

    subpopulation_B : str
        Name of the population used to compute coupling with each
        neuron in subpopulation A.

    bin_size_ms : float, optional
        Width of each time bin in milliseconds. Default is 1.

    max_lag_ms : float, optional
        Maximum absolute time lag considered when computing the stPR.
        Default is 100.

    plot_each_neuron : bool, optional
        If True, plot the stPR and activity for each neuron in A.
        Default is False.

    plot_delays : bool, optional
        If True, plot the distribution of coupling delays.
        Default is True.

    trial_id_col : str, optional
        Name of the column containing the original trial ID.
        Default is "trial_number".

    Returns
    -------
    results : dict
        Dictionary containing:
        - trial_id: Original trial number.
        - trial_idx: Corresponding tensor row index.
        - subpopulation_A: Name of population A.
        - subpopulation_B: Name of population B.
        - neuron_results: List of coupling results for each
          analyzed neuron in A.
        - median_coupling_strength: Median coupling strength.
        - coupling_delays_ms: Array of coupling delays.
        - n_skipped_neurons: Number of neurons skipped due to
          having no spikes during the selected trial.
    """

    # 1. Find the tensor index corresponding to the original trial ID
    selected_trial = trial_metadata[
        trial_metadata[trial_id_col] == trial_id
    ]

    if len(selected_trial) == 0:
        raise ValueError(f"Trial {trial_id} was not found.")

    if len(selected_trial) > 1:
        raise ValueError(f"Trial ID {trial_id} is not unique.")

    trial_idx = int(selected_trial["tensor_trial_idx"].iloc[0])

    # 2. Convert tensors to arrays and validate their dimensions
    tensor_A = np.asarray(tensor_A)
    tensor_B = np.asarray(tensor_B)

    if tensor_A.ndim != 3 or tensor_B.ndim != 3:
        raise ValueError("Both tensors must have three dimensions.")

    if tensor_A.shape[0] != tensor_B.shape[0]:
        raise ValueError("Tensors must contain the same number of trials.")

    if tensor_A.shape[2] != tensor_B.shape[2]:
        raise ValueError("Tensors must share the same time axis.")

    if not 0 <= trial_idx < tensor_A.shape[0]:
        raise IndexError("trial_idx is outside the available trial range.")

    if tensor_A.shape[1] == 0:
        raise ValueError(f"No neurons found in {subpopulation_A}.")

    if tensor_B.shape[1] == 0:
        raise ValueError(f"No neurons found in {subpopulation_B}.")

    # Validate neuron metadata
    if neuron_metadata_A is not None:
        if len(neuron_metadata_A) != tensor_A.shape[1]:
            raise ValueError(
                "neuron_metadata_A must contain one row per neuron "
                "in tensor_A."
            )

    # 3. Extract activity for the selected trial
    # Resulting shapes: (n_neurons, n_time_bins)
    activity_A = tensor_A[trial_idx]
    activity_B = tensor_B[trial_idx]

    # 4. Compute coupling for every neuron in A
    neuron_results = []
    n_skipped_neurons = 0

    for neuron_idx, target_activity in enumerate(activity_A):

        # Skip neurons with no spikes during this trial
        if target_activity.sum() == 0:
            n_skipped_neurons += 1
            continue

        # Compute the stPR profile
        lags_ms, stpr = compute_stpr(
            target_activity,
            activity_B,
            max_lag_ms=max_lag_ms,
            bin_size_ms=bin_size_ms,
            plot_stpr=plot_each_neuron,
            plot_activity=plot_each_neuron
        )

        # Extract coupling strength at zero lag
        strength = extract_coupling_strength(lags_ms, stpr)

        # Extract coupling delay
        delay_ms, filtered_stpr = compute_coupling_delay(
            lags_ms,
            stpr,
            cutoff_hz=20,
            bin_size_ms=bin_size_ms
        )

        # Retrieve the original neuron ID, if metadata is provided
        if neuron_metadata_A is not None:
            neuron_info = neuron_metadata_A.iloc[neuron_idx]
            neuron_id = neuron_info["neuron_id"]
            tensor_neuron_idx = neuron_info["tensor_neuron_idx"]
        else:
            neuron_id = neuron_idx
            tensor_neuron_idx = neuron_idx

        neuron_results.append({
            "neuron_id": neuron_id,
            "tensor_neuron_idx": tensor_neuron_idx,
            "coupling_strength": strength,
            "coupling_delay_ms": delay_ms,
            "lags_ms": lags_ms,
            "stpr": stpr,
            "filtered_stpr": filtered_stpr
        })

    # 5. Summarize coupling strength across neurons in A
    all_strengths = [
        result["coupling_strength"]
        for result in neuron_results
    ]

    median_strength = summarize_coupling(all_strengths)

    # 6. Extract coupling delays
    all_delays = [
        result["coupling_delay_ms"]
        for result in neuron_results
    ]

    # 7. Plot the distribution of coupling delays
    if plot_delays and len(all_delays) > 0:
        plot_coupling_delay_histogram(all_delays)

    # 8. Return results
    return {
        "trial_id": trial_id,
        "trial_idx": trial_idx,
        "subpopulation_A": subpopulation_A,
        "subpopulation_B": subpopulation_B,
        "neuron_results": neuron_results,
        "median_coupling_strength": median_strength,
        "coupling_delays_ms": np.asarray(all_delays),
        "n_skipped_neurons": n_skipped_neurons
    }


# we dont use it
def bin_spikes(spike_times, duration_ms=800, bin_size_ms=1):
    """
    Bin one neuron's spike times into fixed-width time bins.

    Args: 
        spike_times : array-like
            Spike times in milliseconds.
        duration_ms : float
            Total recording duration in milliseconds.
        bin_size_ms : float
            Width of each bin in milliseconds.

    Returns:
        activity : ndarray
            Spike count in each time bin.
    """
    edges = np.arange(0, duration_ms + bin_size_ms, bin_size_ms)

    activity, _ = np.histogram(spike_times, bins=edges)

    return activity


def compute_stpr(target_activity, population_activity,
                 max_lag_ms=100, bin_size_ms=1,
                 plot_stpr=False, plot_activity=False):
    """
    Compute the spike-triggered population rate (stPR) profile.

    Optional plots:
        plot_stpr: Plot stPR against time lag.
        plot_activity: Plot target neuron spikes above population activity.

    Args:
        target_activity : 1D array
            Binned activity of the target neuron in area A.
        population_activity : 2D array
            Binned activity of neurons in area B.
            Shape: (n_neurons, n_time_bins).
        max_lag_ms : int
            Maximum absolute time lag.
        bin_size_ms : float
            Duration of each time bin in milliseconds.
        plot_stpr : bool
            Whether to plot the stPR profile.
        plot_activity : bool
            Whether to plot the target and population activity.

    Returns:
        lags_ms : ndarray
            Time lags in milliseconds.
        stpr : ndarray
            Normalized spike-triggered population rate.
    """
    target_activity = np.asarray(target_activity, dtype=float)
    population_activity = np.asarray(
        population_activity, dtype=float
    )

    if population_activity.ndim != 2:
        raise ValueError("Population activity must be a 2D array.")

    if population_activity.shape[1] != len(target_activity):
        raise ValueError("Target and population must share a time axis.")

    # Mean firing rate of each neuron (spikes per bin)
    mean_rates = population_activity.mean(axis=1)

    # Population activity relative to its baseline
    centered_population = (
        population_activity - mean_rates[:, None]
    ).sum(axis=0)

    # Normalize by the mean total population activity
    denominator = mean_rates.sum()

    n_spikes = target_activity.sum()

    if n_spikes == 0:
        raise ValueError("Target neuron has no spikes.")

    if denominator == 0:
        raise ValueError("Population mean activity is zero.")

    max_lag_bins = int(round(max_lag_ms / bin_size_ms))
    lags_bins = np.arange(-max_lag_bins, max_lag_bins + 1)

    lags_ms = lags_bins * bin_size_ms
    stpr = np.full(len(lags_bins), np.nan)
    
    # Index of time bins where the target neuron spiked
    spike_bins = np.flatnonzero(target_activity > 0)

    for k, lag in enumerate(lags_bins):

        # Use the convention in the supplied formula:
        # population at time t, target spike at time t + tau.
        # Therefore, sample the population at target_time - tau.
        population_bins = spike_bins - lag

        # Keep only spikes with valid population time points
        valid = (
            (population_bins >= 0)
            & (population_bins < len(centered_population))
        )

        if not np.any(valid):
            continue

        # Each target spike contributes to the average
        spike_weights = target_activity[spike_bins[valid]]

        population_values = centered_population[
            population_bins[valid]
        ]

        stpr[k] = np.sum(
            spike_weights * population_values
        ) / (spike_weights.sum() * denominator)

        # Optional plot 1: stPR profile
        if plot_stpr:
            plt.figure(figsize=(8, 4))
            plt.plot(lags_ms, stpr)
            plt.axvline(0, linestyle="--", color="black",
                        label="Zero lag")
            plt.xlabel("Time lag (ms)")
            plt.ylabel("stPR")
            plt.title("Spike-triggered population rate")
            plt.legend()
            plt.tight_layout()
            plt.show()

        # Optional plot 2: target and population activity
        if plot_activity:
            time_ms = np.arange(len(target_activity)) * bin_size_ms

            fig, axes = plt.subplots(
                2, 1,
                figsize=(12, 5),
                sharex=True,
                gridspec_kw={"height_ratios": [2, 1]}
            )

            for bin_idx in spike_bins:
                spike_count = int(target_activity[bin_idx])

                # Plot one vertical mark per spike
                axes[0].vlines(
                    time_ms[bin_idx],
                    0,
                    spike_count,
                    linewidth=1
                )

            axes[0].set_ylabel("Target neuron")
            axes[0].set_yticks([])
            axes[0].set_title("Target spikes and population activity relative to its baseline")

            # Bottom: population activity
            axes[1].plot(time_ms, centered_population)
            axes[1].axhline(0, linestyle="--", color="gray",
                            linewidth=0.8)
            axes[1].set_xlabel("Time (ms)")
            axes[1].set_ylabel("Population rate")

            plt.tight_layout()
            plt.show()

    return lags_ms, stpr

#maybe create function to plot it

def extract_coupling_strength(lags_ms, stpr):
    """
    Extract coupling strength as the stPR value at zero lag.

    Args: 
        lags_ms : array-like
            Time lags in milliseconds.
        stpr : array-like
            Normalized spike-triggered population rate.
    Returns:
        coupling_strength : float
            Coupling strength at zero lag.
    """
    zero_idx = np.flatnonzero(np.asarray(lags_ms) == 0)

    if len(zero_idx) == 0:
        raise ValueError("Zero lag is not present in lags_ms.")

    return stpr[zero_idx[0]]


def summarize_coupling(coupling_strengths):
    """
    Summarize coupling strength across neurons using the median.

    Args:
        coupling_strengths : array-like
            Coupling strengths for multiple neurons.
    
    Returns:
        median_strength : float
            Median coupling strength across neurons.
    """
    strengths = np.asarray(coupling_strengths, dtype=float)

    return np.nanmedian(strengths)

def compute_coupling_delay(
    lags_ms,
    stpr,
    cutoff_hz=20,
    bin_size_ms=1
):
    """
    Compute coupling delay as the centre of mass of the
    low-pass-filtered stPR profile.

    Missing stPR values are interpolated before filtering.
    """

    lags_ms = np.asarray(lags_ms, dtype=float)
    stpr = np.asarray(stpr, dtype=float)

    if len(lags_ms) != len(stpr):
        raise ValueError("lags_ms and stpr must have the same length.")

    # Identify finite stPR values
    finite_mask = np.isfinite(stpr)

    if finite_mask.sum() < 2:
        raise ValueError(
            "Not enough valid stPR values to calculate coupling delay."
        )

    # Interpolate missing values
    if not np.all(finite_mask):
        stpr = np.interp(
            lags_ms,
            lags_ms[finite_mask],
            stpr[finite_mask]
        )

    # Sampling frequency in Hz
    sampling_rate = 1000 / bin_size_ms

    if not 0 < cutoff_hz < sampling_rate / 2:
        raise ValueError("Cutoff must be below the Nyquist frequency.")

    # Design and apply a 4th-order Butterworth low-pass filter
    sos = butter(
        4,
        cutoff_hz,
        btype="lowpass",
        fs=sampling_rate,
        output="sos"
    )

    filtered_stpr = sosfiltfilt(sos, stpr)

    # Normalize the profile between 0 and 1
    profile_min = filtered_stpr.min()
    profile_max = filtered_stpr.max()

    if np.isclose(profile_max, profile_min):
        return np.nan, filtered_stpr

    normalized_profile = (
        (filtered_stpr - profile_min)
        / (profile_max - profile_min)
    )

    # Calculate centre of mass
    total_weight = normalized_profile.sum()

    if np.isclose(total_weight, 0):
        delay_ms = np.nan
    else:
        delay_ms = np.sum(
            normalized_profile * lags_ms
        ) / total_weight

    return delay_ms, filtered_stpr


def plot_coupling_delay_histogram(delays_ms, bins=30):
    """
    Plot the distribution of coupling delays across neurons.

    Args:
        delays_ms : array-like
            Coupling delay for each neuron, in milliseconds.
        bins : int
            Number of histogram bins.
    """
    delays_ms = np.asarray(delays_ms, dtype=float)
    delays_ms = delays_ms[np.isfinite(delays_ms)]

    if len(delays_ms) == 0:
        raise ValueError("No valid coupling delays to plot.")

    plt.figure(figsize=(8, 5))
    plt.hist(delays_ms, bins=bins, edgecolor="black")

    plt.axvline(0, linestyle="--", label="Zero delay")

    plt.xlabel("Coupling delay (ms)")
    plt.ylabel("Number of neurons")
    plt.title("Distribution of coupling delays")
    plt.legend()
    plt.tight_layout()
    plt.show()



