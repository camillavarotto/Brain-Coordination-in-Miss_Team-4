# Cami
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# create function that accepts trial table (one row per neuron), let's 
# u select the trial you want to analyze, and two 2 subpopulations 
# names A and B (eg. layer1ALM and layer 6wM2), extracts the spike times 
# for each neuron of interest (belonging to the subpopulation), bins them, 
# and computes the stPR for each neuron in A with respect to the population
# in B (optionally plots), then returns the coupling strength and delay 
# for each neuron in A plotted in a histogram (optionally).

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


def compute_coupling_delay(lags_ms, stpr, cutoff_hz=20,
                           bin_size_ms=1):
    """
    Compute coupling delay as the centre of mass of the
    low-pass-filtered stPR profile.

    Args:
        lags_ms : 1D array
            Time lags in milliseconds.
        stpr : 1D array
            Spike-triggered population rate profile.
        cutoff_hz : float
            Low-pass filter cutoff frequency in Hz.
        bin_size_ms : float
            Sampling interval in milliseconds.

    Returns:
        delay_ms : float
            Centre-of-mass coupling delay in milliseconds.
        filtered_stpr : ndarray
            Low-pass-filtered and normalized stPR profile.
    """
    lags_ms = np.asarray(lags_ms, dtype=float)
    stpr = np.asarray(stpr, dtype=float)

    if len(lags_ms) != len(stpr):
        raise ValueError("lags_ms and stpr must have the same length.")

    if not np.all(np.isfinite(stpr)):
        raise ValueError("stPR must contain only finite values.")

    # Sampling frequency in Hz (1s = 1000ms)
    sampling_rate = 1000 / bin_size_ms

    if not 0 < cutoff_hz < sampling_rate / 2:
        raise ValueError("Cutoff must be below the Nyquist frequency.")

    # Design and apply a 4th-order Butterworth low-pass filter
    sos = butter(
        4, cutoff_hz,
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

    # Centre of mass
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



