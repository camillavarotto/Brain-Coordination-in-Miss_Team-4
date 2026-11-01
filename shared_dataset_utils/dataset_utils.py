import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pynwb import NWBHDF5IO, NWBFile
from scipy.sparse import csr_matrix
from scipy.stats import mode
import os

def load_data(data_folder_path, filename):
    load_path = data_folder_path
    nwb_filename = filename + '.nwb'
    nwb_path = os.path.join(load_path, nwb_filename)

    with NWBHDF5IO(nwb_path, 'r') as io:
        nwbfile = io.read()

        units = nwbfile.units
        trials = nwbfile.trials

        spike_clusters = []  # which neuron produced each spike
        spike_times = []     # timestamp of each spike (s)

        # clusters table
        cluster_df = pd.DataFrame(columns=("neuron_index", "area", "excitatory", "depth", "cluster", "firing_rate"))
        df_entry = pd.DataFrame(columns=cluster_df.columns)
        local_index_neuron = 0
        for neuron in units:  # filters before retaining a neuron (rs = regular spiking, fs = fast spiking)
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

            # builds the spike arrays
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

        behavior_df = behavior_df.fillna(0)  # replaces missing behavioural measurements with 0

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
        trial_df = trial_df.fillna(0)  # replaces missing values with 0
    return spike_times, spike_clusters, cluster_df, behavior_df, trial_df

# would be useful for analysis functions - it converts spike timestamps into binned spikes
# note: uses timestamps from the beginning of the recording (not the trial onset)
def get_raster(spike_times, spike_clusters, dt): # Time x Neurons
    spike_clusters = spike_clusters.astype(int)
    data = np.ones_like(spike_clusters).astype(int)
    binned_spike_times = (spike_times // dt).astype(int)
    
    raster = csr_matrix(
        (data, (binned_spike_times, spike_clusters)),
        (binned_spike_times.max() + 1, spike_clusters.max() + 1),
    )
    return raster


# extracts neural activity around each trial onset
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

# extracts behavioural activity around each trial onset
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

# used in load_data - checks whether anatomical classification of neuron is same as its CCF location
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