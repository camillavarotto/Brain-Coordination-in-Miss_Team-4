# Cami
import numpy as np

def bin_spikes(spike_times, duration_ms=200, bin_size_ms=1):
    """
    Bin one neuron's spike times into fixed-width time bins.

    Parameters
    ----------
    spike_times : array-like
        Spike times in milliseconds.
    duration_ms : float
        Total recording duration in milliseconds.
    bin_size_ms : float
        Width of each bin in milliseconds.

    Returns
    -------
    activity : ndarray
        Spike count in each time bin.
    """
    edges = np.arange(0, duration_ms + bin_size_ms, bin_size_ms)

    activity, _ = np.histogram(spike_times, bins=edges)

    return activity


def compute_stpr(target_activity, population_activity,
                 max_lag_ms=100, bin_size_ms=1):
    """
    Compute the spike-triggered population rate (stPR) profile.

    Parameters
    ----------
    target_activity : 1D array
        Binned activity of the target neuron in area A.
    population_activity : 2D array
        Binned activity of neurons in area B.
        Shape: (n_neurons, n_time_bins).
    max_lag_ms : int
        Maximum absolute time lag.
    bin_size_ms : float
        Duration of each time bin in milliseconds.

    Returns
    -------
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

    # Use the convention in the supplied formula:
    # population at time t, target spike at time t + tau.
    # Therefore, sample the population at target_time - tau.
    spike_bins = np.flatnonzero(target_activity > 0)

    for k, lag in enumerate(lags_bins):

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

    return lags_ms, stpr


def extract_coupling_strength(lags_ms, stpr):
    """
    Extract coupling strength as the stPR value at zero lag.
    """
    zero_idx = np.flatnonzero(np.asarray(lags_ms) == 0)

    if len(zero_idx) == 0:
        raise ValueError("Zero lag is not present in lags_ms.")

    return stpr[zero_idx[0]]


def summarize_coupling(coupling_strengths):
    """
    Summarize coupling strength across neurons using the median.
    """
    strengths = np.asarray(coupling_strengths, dtype=float)

    return np.nanmedian(strengths)


