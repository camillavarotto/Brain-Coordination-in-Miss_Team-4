import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pynwb import NWBHDF5IO, NWBFile
from scipy.sparse import csr_matrix
from scipy.stats import mode
import os


def load_data(data_folder_path, filename):
    # Loads the NWB file and extracts spike times, spike clusters, cluster information, behavior data, and trial information.
    load_path = data_folder_path
    nwb_filename = filename + '.nwb'
    nwb_path = os.path.join(load_path, nwb_filename)

    with NWBHDF5IO(nwb_path, 'r') as io:
        nwbfile = io.read()

        units = nwbfile.units
        trials = nwbfile.trials

        spike_clusters = []
        spike_times = []

        # clusters table
        cluster_df = pd.DataFrame(columns=("neuron_index", "area", "excitatory", "depth", "cluster", "firing_rate"))
        df_entry = pd.DataFrame(columns=cluster_df.columns)
        local_index_neuron = 0
        for neuron in units:
            if (not neuron['rsUnits'].values[0] and not neuron['fsUnits'].values[0]): # ignore non-excitatory/inhibitory unit
                continue
            if (not filter_area(neuron)): # skip units with misaligned target location and recorded ccf location
                continue
            excitatory = neuron['rsUnits'].values[0]
            df_entry['neuron_index'] = neuron.index
            df_entry['excitatory'] = [excitatory]
            df_entry['area'] = neuron['location'].values[0]
            df_entry['depth'] = neuron['allenccf_area_layer'].values[0]
            df_entry['cluster'] = neuron['cluster_id'].values[0]
            df_entry['firing_rate'] = neuron['firing_rate'].values[0]

            spike_clusters.append(np.ones_like(neuron.spike_times.values[0]) * local_index_neuron)
            spike_times.append(neuron.spike_times.values[0])
            local_index_neuron += 1

            cluster_df = pd.concat([cluster_df, df_entry], ignore_index=True)
        spike_clusters = np.concatenate(spike_clusters)
        spike_times = np.concatenate(spike_times)

        # behaviours table
        jaw_coord = nwbfile.processing['behavior']['BehavioralTimeSeries']['Jaw_Coordinate']
        whisker_angle = nwbfile.processing['behavior']['BehavioralTimeSeries']['C2Whisker_Angle']
        snout_angle = nwbfile.processing['behavior']['BehavioralTimeSeries']['Snout_Angle']
        tongue_coord = nwbfile.processing['behavior']['BehavioralTimeSeries']['Tongue_Coordinate']
        behavior_time = jaw_coord.timestamps[:]

        jaw_coord_x = jaw_coord.data[:, 0][~np.isnan(jaw_coord.data[:, 0])]
        jaw_coord_y = jaw_coord.data[:, 1][~np.isnan(jaw_coord.data[:, 1])]
        jaw_closed_coord = np.squeeze(np.array([mode(jaw_coord_x)[0], mode(jaw_coord_y)[0]]))
        jaw_trace = np.linalg.norm(jaw_coord.data - jaw_closed_coord, axis=1)

        tongue_coord_x = tongue_coord.data[:, 0][~np.isnan(tongue_coord.data[:, 0])]
        tongue_coord_y = tongue_coord.data[:, 1][~np.isnan(tongue_coord.data[:, 1])]
        tongue_closed_coord = np.squeeze(np.array([mode(tongue_coord_x)[0], mode(tongue_coord_y)[0]]))
        tongue_trace = np.linalg.norm(tongue_coord.data - tongue_closed_coord, axis=1)

        behavior_df = pd.DataFrame(columns=("jaw", "whisker", "tongue", "snout"))
        behavior_df['jaw'] = jaw_trace
        behavior_df['whisker'] = whisker_angle.data
        behavior_df['tongue'] = tongue_trace
        behavior_df['snout'] = snout_angle.data
        behavior_df['time'] = behavior_time

        behavior_df = behavior_df.fillna(0)

        # trials table
        trial_df = pd.DataFrame(columns=("trial_number", "audio_cue", "audio_frequency", "whisker_stim", "trial_type", "lick", "lick_time", "early_lick", "trial_onset"))
        df_entry = pd.DataFrame(columns=trial_df.columns)
        for trial in trials:
            # trial information
            df_entry['trial_number'] = trial.index
            df_entry['audio_cue'] = trial['context'].values[0]
            df_entry['audio_frequency'] = trial['auditory_stim_frequency'].values[0]
            df_entry['whisker_stim'] = trial['whisker_stim'].values[0]
            df_entry['trial_type'] = trial['trial_type'].values[0]
            df_entry['lick'] = trial['lick_flag'].values[0]
            df_entry['lick_time'] = trial['lick_time'].values[0]
            df_entry['early_lick'] = trial['early_lick'].values[0]
            df_entry['trial_onset'] = trial['start_time'].values[0]

            # add entry to trial_df
            trial_df = pd.concat([trial_df, df_entry], ignore_index=True)
        trial_df = trial_df.fillna(0)
    return spike_times, spike_clusters, cluster_df, behavior_df, trial_df

def get_raster(spike_times, spike_clusters, dt): # Time x Neurons
    spike_clusters = spike_clusters.astype(int)
    data = np.ones_like(spike_clusters).astype(int)
    binned_spike_times = (spike_times // dt).astype(int)
    
    raster = csr_matrix(
        (data, (binned_spike_times, spike_clusters)),
        (binned_spike_times.max() + 1, spike_clusters.max() + 1),
    )
    return raster

def get_trial_spikes(spikes_raster, trial_df, dt, initial_window=0.2, final_window=2.): # Trial x Neurons x Time
    _trial_length = int(2 // dt) # 2 seconds per trial
    _initial_window = int(initial_window // dt)
    _final_window = int(final_window // dt)
    total_time = _trial_length + _initial_window + _final_window

    trial_spikes = np.zeros((trial_df.shape[0], spikes_raster.shape[1], total_time), dtype=np.float32)
    trial_onsets = trial_df.trial_onset.values[:]

    for i, trial_onset in enumerate(trial_onsets):
        start = int(np.round((trial_onset) // dt)) - _initial_window
        stop = start + total_time
        if spikes_raster[start:stop].shape[0] != total_time:  # checking if slicing outside
            trial_spikes[i] = np.ones_like(trial_spikes[i]) * np.nan
        else:
            trial_spikes[i] = spikes_raster[start:stop].toarray().T

    return trial_spikes

def get_trial_behavior(behavior_df, trial_df, dt_behavior, initial_window=0.2, final_window=2.): # Trial x Behaviours x Time
    _trial_length = int(2 // dt_behavior) # 2 seconds per trial
    _initial_window = int(initial_window // dt_behavior)
    _final_window = int(final_window // dt_behavior)
    total_time = _trial_length + _initial_window + _final_window

    behavior_keys = behavior_df.keys().tolist()
    trial_behavior = np.zeros((trial_df.shape[0], len(behavior_keys), total_time), dtype=np.float32)
    trial_onsets = trial_df.trial_onset.values[:]

    for i, trial_onset in enumerate(trial_onsets):
        start = np.argmin(np.abs(behavior_df.time - trial_onset)) - _initial_window
        stop = start + total_time
        
        for j, key in enumerate(behavior_keys):
            if behavior_df[key].values[start:stop].shape[0] != total_time:  # checking if slicing outside
                trial_behavior[i, j] = np.ones(total_time) * np.nan
            else:
                trial_behavior[i, j] = behavior_df[key].values[start:stop]

    return trial_behavior, behavior_keys

def filter_area(neuron):
    """ Filter units by brain area
        Args:
            neuron (pd.Series): DataFrame row containing the unit information
        Returns:
            valid (bool): validity of the unit area
    """
    location = neuron['location'].values[0]
    ccf_loc = neuron['ccf_location'].values[0]

    if location == 'unassigned_area':
        return False
    elif location == 'A1': # equivalent to the area list
        splits = ccf_loc.split(' ')

        if len(splits) < 3:
            return False
        else:
            return splits[2] == "auditory"
    elif location == 'wS1': # equivalent to the area list
        splits = ccf_loc.split(' ')

        if len(splits) < 3:
            return False
        else:
            return splits[2] == "somatosensory"
    elif location == 'wS2': # equivalent to the area list
        splits = ccf_loc.split(' ')

        if len(splits) < 3:
            return False
        else:
            return splits[1] == "Supplemental"
    elif location == 'wM2': # equivalent to the area list
        splits = ccf_loc.split(' ')

        if len(splits) < 3:
            return False
        else:
            return splits[1] != "Prelimbic"
    elif location == 'ALM': # equivalent to the area list
        splits = ccf_loc.split(' ')
        if len(splits) < 3:
            return False
        else:
            return splits[2] == "motor"
    elif location == 'tjM1': # no area list to compare to
        splits = ccf_loc.split(' ')
        if len(splits) < 3:
            return False
        else:
            return splits[2] == "motor"


# ---------------------------------------------------------------------------
# Spike-data preprocessing helpers for ALM-wM2 analyses
# ---------------------------------------------------------------------------

def validate_spikes(spike_times, spike_clusters, neurons):
    """Validate and chronologically sort spike events and their neuron IDs.

    Times must be in seconds on the same clock as trial onsets. IDs must
    index rows of the supplied neuron table. Return both arrays in the same
    sorted order, preserving the association between each spike and neuron."""
    spike_times = np.asarray(spike_times, dtype=float)
    spike_clusters = np.asarray(spike_clusters, dtype=int)
    if spike_times.ndim != 1 or spike_clusters.ndim != 1:
        raise ValueError("Spike times and cluster IDs should be 1D arrays.")
    if len(spike_times) != len(spike_clusters):
        raise ValueError("Spike times and cluster IDs have different lengths.")
    if len(spike_times) == 0:
        raise ValueError("No spikes were returned. Check the NWB file and unit filters.")
    if not np.isfinite(spike_times).all():
        raise ValueError("Spike times contain NaN or infinite values.")
    if (spike_times < 0).any():
        raise ValueError("Negative spike times found; check the time reference.")
    if (spike_clusters < 0).any() or (spike_clusters >= len(neurons)).any():
        raise ValueError("Spike cluster IDs do not map to rows in neuron metadata.")
    order = np.argsort(spike_times)
    return spike_times[order], spike_clusters[order]


def prepare_trial_metadata(trials):
    """Add basic QC flags; does not infer Hit/Miss or quiet-trial labels.

    Return a copy with valid_onset, no_early_lick and valid_basic columns.
    This only annotates trials; callers must explicitly select valid_basic
    and the desired trial type. Early-lick exclusion is not a quiet filter."""
    out = trials.copy()
    required = ["trial_number", "trial_type", "early_lick", "trial_onset"]
    missing = [column for column in required if column not in out.columns]
    if missing:
        raise ValueError(f"Required trial columns missing: {missing}")
    out["trial_onset"] = pd.to_numeric(out["trial_onset"], errors="coerce")
    out["early_lick"] = pd.to_numeric(out["early_lick"], errors="coerce")
    out["valid_onset"] = np.isfinite(out["trial_onset"])
    # Assumes early_lick is coded 0/1; inspect the values before relying on this.
    out["no_early_lick"] = out["early_lick"].eq(0)
    out["valid_basic"] = out["valid_onset"] & out["no_early_lick"]
    return out


def print_spike_data_summary(spike_times, spike_clusters, neurons, trials):
    """Print recording, neuron, firing-rate and trial QC summaries."""
    print("=== Recording summary ===")
    print(f"Spikes: {len(spike_times):,}")
    print(f"Filtered neurons: {len(neurons):,}")
    print(f"Trials: {len(trials):,}")
    print("\nNeurons by area:")
    print(neurons["area"].value_counts(dropna=False).to_string())
    print("\nTrial type counts (inspect these labels):")
    print(trials["trial_type"].value_counts(dropna=False).to_string())
    print("\nEarly-lick values:")
    print(trials["early_lick"].value_counts(dropna=False).to_string())
    print("\nLick values:")
    print(trials["lick"].value_counts(dropna=False).to_string())
    print("\nNeuron firing-rate summary (Hz, as stored in NWB):")
    print(neurons["firing_rate"].describe().to_string())


def filter_neurons_and_spikes(spike_times, spike_clusters, neuron_df,
                              target_areas=("ALM", "wM2")):
    """Filter to selected areas and remap spike IDs to filtered neuron rows.

    Input IDs index neuron_df rows. Output IDs index the returned, reset
    neuron table. Keep the three returned objects together: the function
    rewrites neuron_index as a local index, not an original NWB unit ID."""
    keep_neurons = neuron_df["area"].isin(target_areas).to_numpy()
    if not keep_neurons.any():
        available = neuron_df["area"].value_counts(dropna=False).to_dict()
        raise ValueError(
            f"No neurons found for target areas {target_areas}. Available areas: {available}"
        )
    # Area selection changes row positions, so spike IDs need the same remapping.
    old_to_new = np.full(len(neuron_df), -1, dtype=int)
    old_to_new[np.flatnonzero(keep_neurons)] = np.arange(keep_neurons.sum())
    spike_clusters = np.asarray(spike_clusters, dtype=int)
    keep_spikes = keep_neurons[spike_clusters]
    spike_times_target = np.asarray(spike_times)[keep_spikes]
    spike_clusters_target = old_to_new[spike_clusters[keep_spikes]]
    neurons_target = neuron_df.loc[keep_neurons].reset_index(drop=True).copy()
    neurons_target["neuron_index"] = np.arange(len(neurons_target))
    return spike_times_target, spike_clusters_target, neurons_target


def bin_spikes_in_window(spike_times, spike_clusters, neuron_count, trial_onsets,
                         window_start_s, window_end_s, dt=0.001):
    """Return trial x neuron x time spike counts for offsets from trial onset.

    Input spike_times must be chronologically sorted, and spike_clusters must
    index the supplied neuron population. All times and dt are in seconds.
    Each window is [onset + start, onset + end): include its left boundary,
    exclude its right boundary. Counts accumulate when spikes share a bin.
    Trial order follows trial_onsets; nonfinite onsets produce NaN trial rows.
    A zero is no detected spike in a bin, not a missing observation.

    Window selection is explicit; this function does not select trial types,
    remove early licks or enforce quiet behaviour.
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if not (0 <= window_start_s < window_end_s):
        raise ValueError("Require 0 <= window_start_s < window_end_s.")
    duration = window_end_s - window_start_s
    n_time = int(round(duration / dt))
    if not np.isclose(n_time * dt, duration):
        raise ValueError("Window duration must be an integer multiple of dt.")
    spike_times = np.asarray(spike_times, dtype=float)
    spike_clusters = np.asarray(spike_clusters, dtype=int)
    trial_onsets = np.asarray(trial_onsets, dtype=float)
    result = np.zeros((len(trial_onsets), neuron_count, n_time), dtype=np.float32)
    for trial_idx, onset in enumerate(trial_onsets):
        if not np.isfinite(onset):
            result[trial_idx] = np.nan
            continue
        left = onset + window_start_s
        right = onset + window_end_s
        lo = np.searchsorted(spike_times, left, side="left")
        hi = np.searchsorted(spike_times, right, side="left")
        relative_times = spike_times[lo:hi] - left
        clusters = spike_clusters[lo:hi]
        bins = np.floor(relative_times / dt).astype(int)
        valid = (bins >= 0) & (bins < n_time)
        # add.at accumulates repeated neuron/bin indices rather than overwriting.
        np.add.at(result[trial_idx], (clusters[valid], bins[valid]), 1)
    return result


def save_preprocessed_spike_data(output_dir, filename, spike_times, spike_clusters,
                                 neurons, trials):
    """Save filtered spike events, neuron metadata and trial metadata."""
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    neurons.to_csv(output_dir / f"{filename}_neurons_ALM_wM2.csv", index=False)
    trials.to_csv(output_dir / f"{filename}_trials_with_qc.csv", index=False)
    np.savez_compressed(
        output_dir / f"{filename}_spikes_ALM_wM2.npz",
        spike_times=np.asarray(spike_times),
        spike_clusters=np.asarray(spike_clusters),
    )
    print(f"Saved preprocessing outputs to: {output_dir}")


def calculate_median_mad_threshold(values):
    """
    Calculate the baseline median + one median absolute deviation.

    Missing samples are ignored when estimating the threshold.
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    baseline_median = np.median(values)

    mad = np.median(
        np.abs(values - baseline_median)
    )

    return baseline_median + mad
