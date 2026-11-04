# ============================================================
# PROJECT DATA PREPARATION
# ALM-wM2 COORDINATION DURING HIT AND MISS TRIALS
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pynwb import NWBHDF5IO, NWBFile
from scipy.sparse import csr_matrix
from scipy.stats import mode
from helper_functions import *


def preprocess_data(data_folder_path, filename,
                   window_start=0.2, window_end=1.0,
                   areas=("ALM", "wM2"), trial_type=1):
    """
    Preprocess NWB data for trial-by-trial ALM/wM2 neural activity analysis.

    Args:
        data_folder_path : str
            Path to the folder containing the NWB file.

        filename : str
            NWB filename without the '.nwb' extension.

        window_start : float, default=0.2
            Start of the analysis window in seconds relative to trial onset.
            Default: 0.2 s (200 ms after tone onset).

        window_end : float, default=1.0
            End of the analysis window in seconds relative to trial onset.
            Default: 1.0 s (end of the 1-second delay period).

        areas : str or tuple/list of str, default=("ALM", "wM2")
            Brain areas for which to extract spike data.
            Can be a single area (e.g. "ALM") or multiple areas
            (e.g. ["ALM", "wM2", "wS2"]).

        trial_type : int, default=1
            Trial type to include in the analysis.
            1 = Go-tone + Whisker trials (default).

    Returns:
        dict
            Dictionary containing:
            - Original spike timestamps and neuron IDs.
            - Chronologically sorted spike timestamps and neuron IDs.
            - Neuron metadata (cluster_df).
            - Behaviour data (behavior_df).
            - Valid Hit and Miss trial tables.
            - Trial-by-trial extracted spike data.
            - Neuron IDs belonging to each selected brain area.

    Notes
    -----
    - Only Go-tone + Whisker trials (trial_type = 1) are included.
    - Trials with early licking are excluded.
    - Hit and Miss trials are classified using the lick variable.
    - Spike timestamps are extracted separately for each trial.
    - Both absolute and trial-relative timestamps are preserved.
    - No spike binning or population coupling analysis is performed.
    """

    # ==========================================
    # 1. LOAD ORIGINAL DATA
    # ==========================================

    # Use the TA's original data-loading function.
    # This returns spike timestamps, neuron IDs, neuron metadata,
    # behavioural data and trial information.

    spike_times, spike_clusters, cluster_df, behavior_df, trial_df = \
        load_data(data_folder_path, filename)


    # ==========================================
    # 2. VALIDATE INPUT PARAMETERS
    # ==========================================

    # Ensure that the analysis window is within the 1-second delay period.
    if not (
        np.isfinite(window_start)
        and np.isfinite(window_end)
        and 0 <= window_start < window_end <= 1.0
    ):
        raise ValueError(
            "The analysis window must satisfy "
            "0 <= window_start < window_end <= 1.0 seconds."
        )

    # Allow the user to specify one area as a string
    # or multiple areas as a list/tuple.
    if isinstance(areas, str):
        areas = [areas]
    else:
        areas = list(areas)

    if not areas:
        raise ValueError("At least one brain area must be selected.")

    if not all(isinstance(area, str) for area in areas):
        raise TypeError("Brain area names must be strings.")

    # Remove duplicate area selections while preserving their order.
    areas = list(dict.fromkeys(areas))

    # Check that all requested areas exist in the dataset.
    available_areas = cluster_df["area"].unique()

    for area in areas:
        if area not in available_areas:
            raise ValueError(
                f"{area} is not available. "
                f"Available areas: {available_areas}"
            )


    # ==========================================
    # 3. SELECT GO-TONE + WHISKER TRIALS
    # ==========================================

    # Trial type 1 corresponds to Go-tone + Whisker trials.
    trials_type1 = trial_df[
        trial_df["trial_type"] == trial_type
    ].copy()


    # ==========================================
    # 4. EXCLUDE EARLY-LICK TRIALS
    # ==========================================

    # Retain only trials without an early lick.
    trials_valid = trials_type1[
        trials_type1["early_lick"] == False
    ].copy()


    # ==========================================
    # 5. DEFINE THE ANALYSIS WINDOW
    # ==========================================

    # The window is defined relative to trial onset (tone onset).
    # Default: final 800 ms of the 1-second delay period.

    trials_valid["window_start"] = (
        trials_valid["trial_onset"] + window_start
    )

    trials_valid["window_end"] = (
        trials_valid["trial_onset"] + window_end
    )


    # ==========================================
    # 6. CLASSIFY HIT AND MISS TRIALS
    # ==========================================

    # Hit: lick response during the response window.
    hit_trials = trials_valid[
        trials_valid["lick"] == True
    ].copy()

    # Miss: no lick response during the response window.
    miss_trials = trials_valid[
        trials_valid["lick"] == False
    ].copy()


    # ==========================================
    # 7. ORGANISE SPIKE TIMESTAMPS
    # ==========================================

    # Check that every spike array has a corresponding neuron ID.
    if len(spike_times) != len(spike_clusters):
        raise ValueError(
            "spike_times and spike_clusters must have the same length."
        )

    # Check that neuron IDs correspond to valid rows in cluster_df.
    if (
        not np.all(np.isfinite(spike_clusters))
        or np.any(spike_clusters < 0)
        or np.any(spike_clusters >= len(cluster_df))
        or not np.all(spike_clusters == np.floor(spike_clusters))
    ):
        raise ValueError(
            "Invalid neuron IDs found in spike_clusters."
        )

    # Sort all spikes chronologically.
    # Apply the same sorting order to spike_clusters so that
    # every spike remains associated with its original neuron.
    sort_idx = np.argsort(spike_times, kind="stable")

    sorted_spike_times = spike_times[sort_idx]
    sorted_spike_clusters = spike_clusters[sort_idx]


    # ==========================================
    # 8. EXTRACT SPIKES FOR EACH TRIAL
    # ==========================================

    trial_spikes = []

    # Process each valid trial separately.
    for trial in trials_valid.itertuples():

        # Get the absolute start and end of the trial's analysis window.
        start = trial.window_start
        end = trial.window_end

        # Find the indices corresponding to the analysis window.
        # searchsorted avoids repeatedly scanning the entire spike array.
        start_idx = np.searchsorted(
            sorted_spike_times, start, side="left"
        )

        end_idx = np.searchsorted(
            sorted_spike_times, end, side="left"
        )

        # Extract original spike timestamps and corresponding neuron IDs.
        # The end boundary is excluded.
        absolute_times = sorted_spike_times[start_idx:end_idx]
        neuron_ids = sorted_spike_clusters[start_idx:end_idx]

        # Convert absolute timestamps into times relative to window start.
        # The resulting timestamps range from 0 to less than the window duration.
        relative_times = absolute_times - start

        # Store all extracted information for this trial.
        trial_spikes.append({
            "trial_number": trial.trial_number,
            "trial_onset": trial.trial_onset,
            "trial_type": trial.trial_type,
            "lick": trial.lick,
            "lick_time": trial.lick_time,
            "window_start": start,
            "window_end": end,
            "spike_times_absolute": absolute_times,
            "spike_times_relative": relative_times,
            "spike_clusters": neuron_ids
        })


    # ==========================================
    # 9. IDENTIFY NEURONS BY BRAIN AREA
    # ==========================================

    # The TA's loader assigns local neuron IDs sequentially.
    # These IDs correspond to row positions in cluster_df.

    area_neuron_ids = {}

    for area in areas:

        # Find the local neuron IDs belonging to the requested area.
        area_neuron_ids[area] = np.flatnonzero(
            cluster_df["area"].to_numpy() == area
        )


    # ==========================================
    # 10. SEPARATE SPIKES BY BRAIN AREA
    # ==========================================

    # For each trial, identify which spikes came from each selected area.
    for trial in trial_spikes:

        # Convert neuron IDs to integers for indexing and comparison.
        neuron_ids = trial["spike_clusters"].astype(int)

        for area in areas:

            # Create a Boolean mask identifying spikes from this area.
            area_mask = np.isin(
                neuron_ids,
                area_neuron_ids[area]
            )

            # Use the mask to extract area-specific relative spike times.
            area_key = area.lower()

            trial[f"{area_key}_spike_times"] = (
                trial["spike_times_relative"][area_mask]
            )

            # Preserve the corresponding local neuron IDs.
            trial[f"{area_key}_neuron_ids"] = (
                neuron_ids[area_mask]
            )

    # 11. CREATE SPIKE TENSORS

    duration_ms = (window_end - window_start) * 1000

    spike_data = _create_spike_tensors(
        trial_spikes=trial_spikes,
        area_neuron_ids=area_neuron_ids,
        cluster_df=cluster_df,
        areas=areas,
        duration_ms=duration_ms,
        bin_size_ms=1
    )

    # ==========================================
    # 11. PRINT PREPROCESSING SUMMARY
    # ==========================================

    print("=== PREPROCESSING SUMMARY ===")

    print("\nTrials:")
    print("Total valid trials:", len(trials_valid))
    print("Hit trials:", len(hit_trials))
    print("Miss trials:", len(miss_trials))

    print("\nAnalysis window:")
    print(f"Start: {window_start:.3f} s")
    print(f"End: {window_end:.3f} s")
    print(f"Duration: {window_end - window_start:.3f} s")

    print("\nSelected brain areas:")

    for area in areas:

        print(f"\n{area}:")
        print("Number of neurons:", len(area_neuron_ids[area]))

        # Calculate total extracted spikes across all valid trials.
        total_spikes = sum(
            len(trial[f"{area.lower()}_spike_times"])
            for trial in trial_spikes
        )

        print("Total extracted spikes:", total_spikes)


    # ==========================================
    # 12. RETURN PREPROCESSED DATA
    # ==========================================

    return {
        # Original data
        "spike_times": spike_times,
        "spike_clusters": spike_clusters,

        # Chronologically sorted data
        "sorted_spike_times": sorted_spike_times,
        "sorted_spike_clusters": sorted_spike_clusters,

        # Neuron and behavioural metadata
        "cluster_df": cluster_df,
        "behavior_df": behavior_df,

        # Valid trial tables
        "trials_valid": trials_valid,
        "hit_trials": hit_trials,
        "miss_trials": miss_trials,

        # Trial-by-trial extracted spike data
        "trial_spikes": trial_spikes,

        # Local neuron IDs for each selected brain area
        "area_neuron_ids": area_neuron_ids,

        # Selected brain areas
        "areas": areas,

        "spike_data": spike_data
    }



def _create_spike_tensors(
    trial_spikes,
    area_neuron_ids,
    cluster_df,
    areas,
    duration_ms=800,
    bin_size_ms=1
):
    """
    Create spike-count tensors for each condition and brain area.

    Tensor dimensions:
        (trials, neurons, time_bins)

    Each value represents the number of spikes in one time bin.
    """

    n_bins = int(duration_ms / bin_size_ms)

    spike_tensors = {}
    trial_numbers = {}

    for condition in ["Hit", "Miss"]:

        # Select trials belonging to this condition
        trials = [
            trial for trial in trial_spikes
            if (
                (condition == "Hit" and trial["lick"] == True)
                or
                (condition == "Miss" and trial["lick"] == False)
            )
        ]

        spike_tensors[condition] = {}

        trial_numbers[condition] = [
            trial["trial_number"] for trial in trials
        ]

        for area in areas:

            area_key = area.lower()

            # All neurons belonging to this brain area
            all_neurons = area_neuron_ids[area]
            n_neurons = len(all_neurons)

            # Map original local neuron IDs to tensor row indices
            neuron_to_row = np.full(len(cluster_df), -1, dtype=int)
            neuron_to_row[all_neurons] = np.arange(n_neurons)

            # Initialise tensor with zeros
            tensor = np.zeros(
                (len(trials), n_neurons, n_bins),
                dtype=np.uint16
            )

            # Fill tensor for each trial
            for trial_idx, trial in enumerate(trials):

                spike_times_ms = (
                    trial[f"{area_key}_spike_times"] * 1000
                )

                neuron_ids = (
                    trial[f"{area_key}_neuron_ids"].astype(int)
                )

                # Convert spike times into time-bin indices
                time_bins = np.floor(
                    spike_times_ms / bin_size_ms
                ).astype(int)

                # Keep valid time and neuron indices
                valid = (
                    (time_bins >= 0)
                    & (time_bins < n_bins)
                    & (neuron_ids >= 0)
                    & (neuron_ids < len(neuron_to_row))
                )

                row_indices = neuron_to_row[neuron_ids[valid]]
                valid_rows = row_indices >= 0

                # Add spike counts to the tensor
                np.add.at(
                    tensor[trial_idx],
                    (row_indices[valid_rows], time_bins[valid][valid_rows]),
                    1
                )

            spike_tensors[condition][area] = tensor

    return {
        "tensors": spike_tensors,
        "trial_numbers": trial_numbers,
        "areas": areas,
        "duration_ms": duration_ms,
        "bin_size_ms": bin_size_ms
    }







