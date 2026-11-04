import numpy as np
import pandas as pd
from helper_functions import *

def preprocess_data(
    data_folder_path,
    filename,
    window_start=0.2,
    window_end=1.0,
    areas=("ALM", "wM2"),
    trial_type=1,
    layer_col="depth",
    bin_size_ms=1
):
    """
    Load and preprocess neural and behavioural data from an NWB file.

    The function selects valid Go-tone + Whisker trials (type 1), separates
    Hit and Miss trials, extracts neuronal spike activity during
    the selected analysis window, and converts it into spike-count
    tensors.

    Neurons are grouped by brain area. Their anatomical information,
    including cortical layer, is preserved in separate metadata tables.
    Trial information is also stored separately to maintain the
    correspondence between tensor indices and original trial numbers.

    Args: 
        data_folder_path : str
            Path to the directory containing the NWB file.

        filename : str
            Name of the NWB file without the '.nwb' extension.

        window_start : float, default=0.2
            Start of the analysis window in seconds relative to trial onset.
            The default value corresponds to 200 ms after tone onset.

        window_end : float, default=1.0
            End of the analysis window in seconds relative to trial onset.
            The default value corresponds to the end of the 1-second
            delay period.

        areas : str or tuple/list of str, default=("ALM", "wM2")
            Brain areas to include in the analysis.
            Each area will have its own spike-count tensor and neuron
            metadata table.

        trial_type : int, default=1
            Trial type to include in the analysis.
            1 corresponds to Go-tone + Whisker trials.

        layer_col : str, default="layer"
            Name of the column in cluster_df containing the cortical
            layer information for each neuron.

        bin_size_ms : float, default=1
            Width of the time bins used to count spikes, in milliseconds.
            For example, 1 ms produces one spike-count value per
            millisecond.

    Returns:
        dict
            Dictionary containing the preprocessed data:

            'tensors' : dict
                Spike-count tensors organised by behavioural condition
                and brain area.

                Access using:
                    tensors[condition][area]

                Each tensor has dimensions:
                    (n_trials, n_neurons, n_time_bins)

                Each element represents the number of spikes recorded
                from one neuron during one time bin of one trial.

            'trial_metadata' : dict
                DataFrames containing information about the trials
                included in each condition (Hit or Miss).

                Each row corresponds to the trial at the same index
                along the first dimension of the corresponding tensor.

                Columns include:
                    - tensor_trial_idx: Index of the trial in the tensor.
                    - trial_number: Original trial number.
                    - trial_onset: Absolute trial onset time in seconds.
                    - condition: Behavioural condition (Hit or Miss).

            'neuron_metadata' : dict
                DataFrames containing information about the neurons
                included in each brain area.

                Each row corresponds to the neuron at the same index
                along the second dimension of the corresponding tensor.

                Columns include:
                    - tensor_neuron_idx: Index of the neuron in the tensor.
                    - neuron_id: Original local neuron ID.
                    - area: Brain area.
                    - layer: Cortical layer (or the column specified
                    by layer_col).
                    - Other metadata columns from cluster_df are preserved.

            'duration_ms' : float
                Duration of the analysis window in milliseconds.

            'bin_size_ms' : float
                Width of each time bin in milliseconds.

    Notes
    -----
    - Only the selected trial type is included.
    - Trials with early licking are excluded.
    - Hit and Miss trials are classified using the lick variable.
    - Spike times are converted from absolute timestamps to
      milliseconds relative to the start of the analysis window.
    - The analysis window is defined relative to trial onset.
    - Neurons are identified using their original local IDs from
      cluster_df.
    - Spike counts are stored as unsigned 16-bit integers.
    - Zero values indicate that no spikes were recorded in the
      corresponding time bin.

    Important
    ---------
    The ordering of neurons and trials in the tensors is preserved
    in the corresponding metadata tables.

    Therefore, tensor[trial_idx, neuron_idx, :] can be linked to
    its original trial and neuron using:

        trial_metadata[condition].iloc[trial_idx]
        neuron_metadata[area].iloc[neuron_idx]
    """
    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    spike_times, spike_clusters, cluster_df, behavior_df, trial_df = (
        load_data(data_folder_path, filename)
    )

    # --------------------------------------------------
    # 2. VALIDATE PARAMETERS
    # --------------------------------------------------

    if not (0 <= window_start < window_end <= 1.0):
        raise ValueError("Invalid analysis window.")

    if bin_size_ms <= 0:
        raise ValueError("bin_size_ms must be positive.")

    duration_ms = (window_end - window_start) * 1000

    n_bins = round(duration_ms / bin_size_ms)

    if not np.isclose(n_bins * bin_size_ms, duration_ms):
        raise ValueError(
            "Duration must be divisible by bin_size_ms."
        )

    if isinstance(areas, str):
        areas = [areas]
    else:
        areas = list(areas)

    # --------------------------------------------------
    # 3. PREPARE NEURON METADATA
    # --------------------------------------------------

    cluster_df = cluster_df.reset_index(drop=True).copy()

    if "area" not in cluster_df.columns:
        raise ValueError("cluster_df must contain an 'area' column.")

    if layer_col not in cluster_df.columns:
        raise ValueError(
            f"Layer column '{layer_col}' not found. "
            f"Available columns: {cluster_df.columns.tolist()}"
        )

    available_areas = cluster_df["area"].unique()

    for area in areas:
        if area not in available_areas:
            raise ValueError(f"Area {area} not found.")

    # --------------------------------------------------
    # 4. SELECT VALID TRIALS
    # --------------------------------------------------

    trials = trial_df[
        (trial_df["trial_type"] == trial_type) &
        (trial_df["early_lick"] == False)
    ].copy()

    # Define the analysis window in absolute time (seconds)

    trials["window_start"] = (
        trials["trial_onset"] + window_start
    )

    trials["window_end"] = (
        trials["trial_onset"] + window_end
    )

    # Classify behavioural conditions

    trials["condition"] = np.where(
        trials["lick"],
        "Hit",
        "Miss"
    )

    # --------------------------------------------------
    # 5. SORT SPIKES CHRONOLOGICALLY
    # --------------------------------------------------

    spike_times = np.asarray(spike_times)
    spike_clusters = np.asarray(spike_clusters)

    if len(spike_times) != len(spike_clusters):
        raise ValueError(
            "Spike times and cluster IDs must have equal lengths."
        )

    if (
        not np.all(np.isfinite(spike_clusters))
        or np.any(spike_clusters < 0)
        or np.any(spike_clusters >= len(cluster_df))
        or not np.all(spike_clusters == np.floor(spike_clusters))
    ):
        raise ValueError("Invalid neuron IDs in spike_clusters.")

    sort_idx = np.argsort(spike_times, kind="stable")

    spike_times = spike_times[sort_idx]
    spike_clusters = spike_clusters[sort_idx].astype(int)

    # --------------------------------------------------
    # 6. DEFINE NEURONS AND THEIR METADATA
    # --------------------------------------------------

    neuron_metadata = {}

    for area in areas:

        # Original neuron IDs belonging to this area

        neuron_ids = np.flatnonzero(
            cluster_df["area"].to_numpy() == area
        )

        # Metadata follows the exact tensor neuron ordering

        metadata = cluster_df.iloc[neuron_ids].copy()

        metadata.insert(
            0, "tensor_neuron_idx", np.arange(len(neuron_ids))
        )

        metadata.insert(
            1, "neuron_id", neuron_ids
        )

        neuron_metadata[area] = metadata.reset_index(drop=True)

    # --------------------------------------------------
    # 7. CREATE TRIAL METADATA AND SPIKE TENSORS
    # --------------------------------------------------

    tensors = {}
    trial_metadata = {}

    for condition in ["Hit", "Miss"]:

        condition_trials = trials[
            trials["condition"] == condition
        ].copy()

        # Preserve trial ordering

        condition_trials = condition_trials.reset_index(drop=True)

        trial_metadata[condition] = pd.DataFrame({
            "tensor_trial_idx": np.arange(len(condition_trials)),
            "trial_number": condition_trials["trial_number"].to_numpy(),
            "trial_onset": condition_trials["trial_onset"].to_numpy(),
            "condition": condition_trials["condition"].to_numpy()
        })

        tensors[condition] = {}

        # Create one tensor per brain area

        for area in areas:

            metadata = neuron_metadata[area]

            neuron_ids = metadata["neuron_id"].to_numpy()

            n_neurons = len(neuron_ids)

            # Original neuron ID -> tensor neuron index

            neuron_to_row = np.full(
                len(cluster_df), -1, dtype=int
            )

            neuron_to_row[neuron_ids] = np.arange(n_neurons)

            # Initialise tensor

            tensor = np.zeros(
                (len(condition_trials), n_neurons, n_bins),
                dtype=np.uint16
            )

            # Fill tensor trial by trial

            for trial_idx, trial in enumerate(
                condition_trials.itertuples()
            ):

                # Extract spikes within the analysis window

                start_idx = np.searchsorted(
                    spike_times,
                    trial.window_start,
                    side="left"
                )

                end_idx = np.searchsorted(
                    spike_times,
                    trial.window_end,
                    side="left"
                )

                trial_times = spike_times[start_idx:end_idx]
                trial_neurons = spike_clusters[start_idx:end_idx]

                # Convert to milliseconds relative to window start

                relative_times_ms = (
                    trial_times - trial.window_start
                ) * 1000

                # Convert spike times to bin indices

                time_bins = np.floor(
                    relative_times_ms / bin_size_ms
                ).astype(int)

                # Convert original neuron IDs to tensor indices

                neuron_rows = neuron_to_row[trial_neurons]

                # Keep only neurons belonging to the current area
                # and valid time bins

                valid = (
                    (neuron_rows >= 0) &
                    (time_bins >= 0) &
                    (time_bins < n_bins)
                )

                # Add spike counts to the tensor

                np.add.at(
                    tensor[trial_idx],
                    (neuron_rows[valid], time_bins[valid]),
                    1
                )

            tensors[condition][area] = tensor

    # --------------------------------------------------
    # 8. PRINT PREPROCESSING SUMMARY
    # --------------------------------------------------

    print("\n========== PREPROCESSING SUMMARY ==========")

    # Trial information

    print("\nTRIALS")
    print(f"Total valid trials: {len(trials)}")
    print(f"Hit trials:         {len(trial_metadata['Hit'])}")
    print(f"Miss trials:        {len(trial_metadata['Miss'])}")

    # Analysis window

    print("\nANALYSIS WINDOW")
    print(f"Start:       {window_start:.3f} s")
    print(f"End:         {window_end:.3f} s")
    print(f"Duration:    {duration_ms:.1f} ms")
    print(f"Bin size:    {bin_size_ms} ms")
    print(f"Time bins:   {n_bins}")

    # Neuron information

    print("\nNEURON POPULATIONS")

    for area in areas:

        metadata = neuron_metadata[area]

        print(f"\n{area}")
        print(f"Total neurons: {len(metadata)}")

        # Number of neurons in each cortical layer

        print("Neurons per layer:")

        layer_counts = metadata[layer_col].value_counts(
            dropna=False
        )

        for layer, count in layer_counts.items():
            print(f"  {layer}: {count}")

        # Total number of spikes across all valid trials

        total_spikes = sum(
            int(tensor.sum())
            for tensor in tensors.values()
            for area_name, tensor in tensor.items()
            if area_name == area
        )

        print(f"Total spikes: {total_spikes:,}")

    print("\n===========================================")


    # --------------------------------------------------
    # 9. RETURN RESULTS
    # --------------------------------------------------

    return {
        "tensors": tensors,
        "trial_metadata": trial_metadata,
        "neuron_metadata": neuron_metadata,
        "duration_ms": duration_ms,
        "bin_size_ms": bin_size_ms
    }

def extract_layer_population(
    tensor,
    neuron_metadata,
    layer,
    layer_col="depth"
):
    """
    Extract neural activity and metadata for a selected cortical layer.

    The function identifies neurons belonging to the requested layer
    using the neuron metadata table and selects their corresponding
    activity from the spike-count tensor.

    Parameters
    ----------
    tensor : np.ndarray
        Spike-count tensor with dimensions:
            (n_trials, n_neurons, n_time_bins)

    neuron_metadata : pandas.DataFrame
        Metadata table containing one row per neuron, ordered
        according to the neuron dimension of the tensor.

    layer : str
        Cortical layer to extract (e.g. "L2/3" or "L5/6").

    layer_col : str, default="depth"
        Name of the column containing the cortical layer information
        in neuron_metadata.

    Returns
    -------
    dict
        Dictionary containing:

        'tensor' : np.ndarray
            Spike-count tensor containing only neurons belonging
            to the selected layer.

            Dimensions:
                (n_trials, n_selected_neurons, n_time_bins)

        'neuron_metadata' : pandas.DataFrame
            Metadata table containing only the selected neurons,
            preserving their original ordering and tensor indices.

        'neuron_indices' : np.ndarray
            Indices of the selected neurons in the original tensor.

    Raises
    ------
    ValueError
        If the requested layer is not present in the metadata table
        or if no neurons belong to the selected layer.

    KeyError
        If the specified layer column does not exist.

    """

    # Check that the metadata contains the requested layer column

    if layer_col not in neuron_metadata.columns:
        raise KeyError(
            f"Column '{layer_col}' not found in neuron_metadata."
        )

    # Check that the number of metadata rows matches the tensor

    if tensor.ndim != 3:
        raise ValueError(
            "Tensor must have three dimensions: "
            "(trials, neurons, time_bins)."
        )

    if tensor.shape[1] != len(neuron_metadata):
        raise ValueError(
            "Number of neurons in tensor does not match "
            "the number of rows in neuron_metadata."
        )

    # Identify neurons belonging to the selected layer

    layer_mask = neuron_metadata[layer_col] == layer

    neuron_indices = np.flatnonzero(layer_mask.to_numpy())

    if len(neuron_indices) == 0:
        raise ValueError(
            f"No neurons found in layer '{layer}'."
        )

    # Extract corresponding neural activity

    layer_tensor = tensor[:, neuron_indices, :]

    # Extract corresponding neuron metadata

    layer_metadata = (
        neuron_metadata.iloc[neuron_indices].copy()
    )

    return {
        "tensor": layer_tensor,
        "neuron_metadata": layer_metadata,
        "neuron_indices": neuron_indices
    }