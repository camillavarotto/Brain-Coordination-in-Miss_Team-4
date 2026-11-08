"""BIO493 coupling workflows. Default: Camille's per-trial zero-lag stPR, 5 ms.

Per-trial values call analysis_functions.compute_stpr and
extract_coupling_strength directly, with max_lag_ms=0. No new per-trial
estimator or trial-shuffle correction is introduced. Pooled mode retains
the earlier separately documented raw-minus-mismatch adaptation.
"""
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product, permutations
from pathlib import Path
import hashlib
import io
import json
import re
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

CONDITIONS = ("Hit", "Miss")
SIGN_EPS = 1e-12
__all__ = ["run_exploratory", "run_detailed", "browse_results", "candidate_table", "export_trial_table"]

class _Excluded(ValueError):
    """An expected exclusion, such as an absent selected layer."""

@contextmanager
def _quiet_reader():
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.filterwarnings("ignore", category=UserWarning,
            message=r"Loaded namespace 'AIBS_ecephys' is missing the required key 'version'.*")
        warnings.filterwarnings("ignore", category=UserWarning,
            message=r"Date is missing timezone information\. Updating to local timezone\.",
            module=r"pynwb\.file")
        yield

def _layer(value):
    if value is None or str(value).strip().lower() == "all":
        return None
    return str(value).strip().lower()

def _settings(reference, population, reference_layer, population_layer,
              window_start, window_end, bin_size_ms):
    if reference == population:
        raise ValueError("Choose two different regions; within-region self-spikes need a separate control.")
    if not 0 <= window_start < window_end <= 1 or bin_size_ms <= 0:
        raise ValueError("Invalid analysis window or bin size.")
    bins = (window_end - window_start) * 1000 / bin_size_ms
    if not np.isclose(bins, round(bins)):
        raise ValueError("The window must contain a whole number of bins.")
    return dict(reference=reference, population=population,
        reference_layer=_layer(reference_layer), population_layer=_layer(population_layer),
        window_start_s=window_start, window_end_s=window_end, bin_size_ms=bin_size_ms)

def _inventory(path):
    """Same metadata checks and unit filter as the existing scan_coupling.py."""
    from pynwb import NWBHDF5IO
    from helper_functions import filter_area

    with NWBHDF5IO(str(path), "r") as reader:
        nwb = reader.read()
        if nwb.trials is None or nwb.units is None:
            raise ValueError("Missing trial or unit table.")
        trials = pd.DataFrame({k: nwb.trials[k][:]
            for k in ("trial_type", "early_lick", "lick_flag")})
        units = pd.DataFrame({k: nwb.units[k][:]
            for k in ("location", "ccf_location", "rsUnits", "fsUnits")})
        mouse = getattr(nwb.subject, "subject_id", None)
        session_id = nwb.session_id or nwb.identifier or path.stem
    match = re.match(r"sub-([^_]+)_ses-", path.stem)
    from_filename = match.group(1) if match else None
    mouse = str(mouse).strip().removeprefix("sub-") if mouse else from_filename
    if not mouse or (from_filename and mouse != from_filename):
        raise ValueError("Missing or inconsistent mouse identity.")
    go = trials.loc[trials.trial_type.eq(1)]
    valid = go.loc[go.early_lick.eq(0)]
    invalid = int((~go.early_lick.isin([0, 1])).sum()
                  + (~valid.lick_flag.isin([0, 1])).sum())
    candidates = units.loc[units.rsUnits.eq(1) | units.fsUnits.eq(1)]
    keep = [i for i in candidates.index if filter_area(candidates.loc[[i]])]
    return dict(mouse=mouse, session_id=str(session_id),
        n_hit=int(valid.lick_flag.eq(1).sum()), n_miss=int(valid.lick_flag.eq(0).sum()),
        invalid_trial_flags=invalid,
        regions=candidates.loc[keep, "location"].value_counts().to_dict())

def _prepare_pair(path, info, settings):
    from extract_data_functions import preprocess_data

    if info["invalid_trial_flags"]:
        raise _Excluded("Unknown behavioral flags in Go trials.")
    areas = (settings["reference"], settings["population"])
    if any(info["regions"].get(a, 0) == 0 for a in areas):
        raise _Excluded("One of the selected regions is absent after reader filtering.")
    with _quiet_reader():
        data = preprocess_data(str(path.parent), path.stem, areas=areas, trial_type=1,
            window_start=settings["window_start_s"], window_end=settings["window_end_s"],
            bin_size_ms=settings["bin_size_ms"])
    masks, metadata = {}, {}
    for role in ("reference", "population"):
        area, layer = settings[role], settings[f"{role}_layer"]
        meta = data["neuron_metadata"][area]
        labels = meta["depth"].astype("string").str.strip().str.lower()
        mask = (np.ones(len(meta), dtype=bool) if layer is None else
                labels.eq(layer).fillna(False).to_numpy(dtype=bool))
        if not mask.any():
            raise _Excluded(f"{area} layer {layer!r} is absent; no other layer is substituted.")
        masks[role] = mask
        metadata[role] = meta.loc[mask].copy().reset_index(drop=True)
    tensors, trials = {}, {}
    for condition in CONDITIONS:
        trials[condition] = data["trial_metadata"][condition].copy()
        tensors[condition] = {
            role: np.asarray(data["tensors"][condition][settings[role]])[:, masks[role], :]
            for role in ("reference", "population")}
        a, b = tensors[condition]["reference"], tensors[condition]["population"]
        if (a.shape[0] != b.shape[0] or a.shape[2] != b.shape[2]
                or len(trials[condition]) != a.shape[0]
                or a.shape[0] != info[f"n_{condition.lower()}"]):
            raise ValueError("Trial counts, time bins or metadata disagree.")
    return dict(tensors=tensors, trial_metadata=trials,
        reference_neurons=metadata["reference"], population_neurons=metadata["population"],
        settings=dict(settings), session_info={**info, "session": path.stem})

def load_pair(project_dir, filename, *, reference="ALM", population="wM2",
              reference_layer=None, population_layer=None,
              window_start=0.2, window_end=1.0, bin_size_ms=1):
    """Load ONE selected pair, including aligned Hit/Miss tensors and identities.

    NWB files belong in project_dir/data/. None or 'all' selects every layer.
    Example tensor: pair['tensors']['Hit']['reference'] has dimensions
    (trials, selected reference neurons, time bins); 'population' has the
    same trials in the same order. Trial rows are in pair['trial_metadata'].
    Original unit selection and original layer labels are retained.
    """
    root = Path(project_dir).expanduser().resolve()
    path = root / "data" / (Path(filename).name.removesuffix(".nwb") + ".nwb")
    settings = _settings(reference, population, reference_layer, population_layer,
                         window_start, window_end, bin_size_ms)
    with _quiet_reader():
        info = _inventory(path)
    return _prepare_pair(path, info, settings)

def estimate_coupling(tensor_reference, tensor_population, *, baseline="within_trial"):
    """Recompute one outcome's scores from aligned spike-count tensors.

    Returns one value per reference neuron: raw, shuffle_reference, corrected,
    n_spikes. Corrected = raw minus exact mean over same-set trial mismatches.
    This is a lag-zero pooled stPR, not Pearson correlation, a p-value or a
    balanced-trial draw. Silent reference neurons receive NaN.
    """
    a, b = np.asarray(tensor_reference), np.asarray(tensor_population)
    if (a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0]
            or a.shape[2] != b.shape[2]):
        raise ValueError("Expected aligned (trials, neurons, time bins) tensors.")
    if a.shape[0] < 2 or not a.shape[1] or not b.shape[1] or not a.shape[2]:
        raise ValueError("At least two paired trials, one neuron per region and one bin are needed.")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (a, b)):
        raise ValueError("Spike counts must be finite and nonnegative.")
    target = _target_stats(b, None)
    if target.mean_rate_per_bin <= 0:
        raise ValueError("The population has no spikes in this outcome.")
    if baseline == "across_trials":
        target.centered = b.sum(axis=1, dtype=float) - target.mean_rate_per_bin
        target.sum_time = target.centered.sum(axis=0)
    elif baseline != "within_trial":
        raise ValueError("Invalid baseline.")
    raw, reference, corrected, _ = _pair_scores(_source_stats(a, None), target, None)
    return dict(raw=raw, shuffle_reference=reference, corrected=corrected,
                n_spikes=a.sum(axis=(0, 2), dtype=float), n_trials=len(a))

def analyze_pair(pair, *, min_spikes=10, baseline="within_trial"):
    """One row per reference neuron; the same neuron is compared in Hit/Miss.

    Every selected neuron is retained; eligible marks >=min_spikes in EACH
    outcome and finite scores. delta_corrected is Hit minus Miss.
    This is pooled by condition, not one score per trial.
    """
    if min_spikes < 1:
        raise ValueError("min_spikes must be positive.")
    table = pair["reference_neurons"].copy().reset_index(drop=True)
    for condition in CONDITIONS:
        tensors = pair["tensors"][condition]
        if tensors["reference"].shape[1] != len(table):
            raise ValueError("Reference tensor and neuron identities disagree.")
        score = estimate_coupling(tensors["reference"], tensors["population"], baseline=baseline)
        for key in ("raw", "shuffle_reference", "corrected"):
            table[f"{condition}_{key}"] = score[key]
        table[f"n_spikes_{condition}"] = score["n_spikes"]
        table[f"n_{condition.lower()}"] = score["n_trials"]
    table["eligible"] = np.logical_and.reduce([
        table[f"n_spikes_{c}"].ge(min_spikes).to_numpy()
        & np.isfinite(table[f"{c}_corrected"].to_numpy()) for c in CONDITIONS])
    table["delta_corrected"] = table.Hit_corrected - table.Miss_corrected
    for key in ("mouse", "session", "session_id"):
        table[key] = pair["session_info"][key]
    for key, value in pair["settings"].items():
        table[key] = "all" if key.endswith("_layer") and value is None else value
    table["n_population_neurons"] = len(pair["population_neurons"])
    table["min_spikes"], table["baseline"] = min_spikes, baseline
    return table

@dataclass
class _Source:
    tensor: np.ndarray
    trial_spikes: np.ndarray
    sum_time: np.ndarray
    draw_sum_time: np.ndarray | None
    draw_spikes: np.ndarray | None

@dataclass
class _Target:
    centered: np.ndarray
    sum_time: np.ndarray
    mean_rate_per_bin: float
    draw_sum_time: np.ndarray | None
    draw_rate_per_bin: np.ndarray | None

def _source_stats(tensor, w):
    n_trials, n_neurons, n_bins = tensor.shape
    trial_spikes = tensor.sum(axis=2, dtype=np.float64)
    sum_time = tensor.sum(axis=0, dtype=np.float64)
    draw_sum_time = draw_spikes = None
    if w is not None:
        # Each trial is sparse at 1 ms. Reuse its contributions in all draws.
        sparse_trials = csr_matrix(tensor.reshape(n_trials, -1))
        wt = np.ascontiguousarray(w.T)
        draw_sum_time = (sparse_trials.T @ wt).T.reshape(-1, n_neurons, n_bins)
        draw_spikes = w @ trial_spikes
    return _Source(tensor, trial_spikes, sum_time, draw_sum_time, draw_spikes)

def _target_stats(tensor, w):
    population = tensor.sum(axis=1, dtype=np.float64)
    centered = population - population.mean(axis=1, keepdims=True)
    draw_sum_time = draw_rate = None
    if w is not None:
        draw_sum_time = w @ centered
        draw_rate = (w @ population.mean(axis=1)) / w.sum(axis=1)
    return _Target(
        centered, centered.sum(axis=0), float(population.mean()),
        draw_sum_time, draw_rate,
    )

def _pair_scores(a, b, w):
    """Return raw, shift reference, corrected, and corrected per draw.

    Let O be the sum of dot products A_i.P_i for the same trial, and
    T = (sum_i A_i).(sum_i P_i) the sum over all trial pairs.
    In a uniform derangement each off-diagonal match has probability
    1/(n-1), so the expected shuffled numerator is (T-O)/(n-1).
    Divide both observed and reference by source spikes * target mean rate.
    """
    n_trials = a.tensor.shape[0]
    if n_trials < 2 or b.centered.shape != (n_trials, a.tensor.shape[2]):
        raise ValueError("At least two aligned trials and the same window are required.")

    diagonal = np.einsum("knt,kt->kn", a.tensor, b.centered, dtype=np.float64)
    matched = diagonal.sum(axis=0)
    all_pairs = a.sum_time @ b.sum_time
    reference = (all_pairs - matched) / (n_trials - 1)
    denom = a.trial_spikes.sum(axis=0) * b.mean_rate_per_bin
    raw = np.divide(matched, denom, out=np.full_like(matched, np.nan), where=denom > 0)
    shift = np.divide(reference, denom, out=np.full_like(matched, np.nan), where=denom > 0)
    corrected = raw - shift

    if w is None:
        return raw, shift, corrected, corrected[None, :]

    d_matched = w @ diagonal
    d_all_pairs = np.einsum("dnt,dt->dn", a.draw_sum_time, b.draw_sum_time)
    d_reference = (d_all_pairs - d_matched) / (w.sum(axis=1, keepdims=True) - 1)
    d_denom = a.draw_spikes * b.draw_rate_per_bin[:, None]
    d_corrected = np.divide(
        d_matched - d_reference, d_denom,
        out=np.full_like(d_matched, np.nan), where=d_denom > 0,
    )
    return raw, shift, corrected, d_corrected

# Workflow adapters below select data and organize outputs; they do not replace
# Camille's per-trial coupling calculation.
RESULT_KEYS = ["suite", "reference", "population", "reference_layer", "population_layer"]
SESSION_COLUMNS = RESULT_KEYS + ["mouse", "session", "session_id", "mode", "metric",
    "bin_size_ms", "n_hit", "n_miss", "n_reference", "n_population", "n_eligible_neurons",
    "n_valid_Hit", "n_valid_Miss", "Hit_score", "Miss_score", "delta_Hit_minus_Miss",
    "comparison_status", "reason"]
DETAIL_COLUMNS = ["mouse", "session", "session_id", "reference", "population",
    "reference_layer", "population_layer", "mode", "metric", "bin_size_ms", "neuron_id",
    "depth", "condition", "trial_id", "tensor_trial_idx", "n_spikes", "coupling_raw",
    "eligible", "measurement_status", "Hit_raw", "Miss_raw", "Hit_shuffle_reference",
    "Miss_shuffle_reference", "Hit_corrected", "Miss_corrected", "delta_corrected"]


def _validate(*, pooled, bin_size_ms, window_start, window_end, min_trials,
              min_neurons, min_spikes_pooled, min_spikes_per_trial,
              min_valid_neurons_per_trial, min_mice=3, agreement=.75):
    if not isinstance(pooled, bool):
        raise ValueError("pooled must be True or False.")
    _settings("A", "B", None, None, window_start, window_end, bin_size_ms)
    for name, value in dict(min_trials=min_trials, min_neurons=min_neurons,
            min_spikes_pooled=min_spikes_pooled, min_spikes_per_trial=min_spikes_per_trial,
            min_valid_neurons_per_trial=min_valid_neurons_per_trial, min_mice=min_mice).items():
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if pooled and min_trials < 2:
        raise ValueError("Pooled trial-mismatch correction needs >=2 trials per condition.")
    if not 0.5 < agreement <= 1:
        raise ValueError("agreement must be >0.5 and <=1.")


def _paths(root, sessions):
    if sessions is None:
        paths = sorted((root / "data").glob("*.nwb"))
    else:
        sessions = [sessions] if isinstance(sessions, (str, Path)) else list(sessions)
        paths = [root / "data" / (Path(str(s)).name.removesuffix(".nwb") + ".nwb") for s in sessions]
    if not paths:
        raise FileNotFoundError(f"No selected NWB files in {root / 'data'}.")
    return paths


def _tag(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value))


def _new_output(root, job, settings, paths):
    settings = dict(settings, selected_files=[p.name for p in paths],
        estimator=("pooled_raw_minus_same_condition_trial_mismatch" if settings["pooled"]
                   else "Camille_compute_stpr_zero_lag_per_trial"),
        correction=("trial_mismatch" if settings["pooled"] else "none"),
        trial_type=1, early_lick_excluded=True, baseline="within_trial",
        figures=False, statistical_tests=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    mode = "pooled" if settings["pooled"] else "per_trial"
    output = root / "coupling_results" / f"{job}_{mode}_{settings['bin_size_ms']:g}ms" / f"{stamp}_{digest}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return output


def _select_loaded(data, info, *, reference, population, reference_layer,
                   population_layer, window_start, window_end, bin_size_ms):
    settings = _settings(reference, population, reference_layer, population_layer,
                         window_start, window_end, bin_size_ms)
    metadata, masks = {}, {}
    for role in ("reference", "population"):
        area, layer = settings[role], settings[f"{role}_layer"]
        meta = data["neuron_metadata"][area]
        mask = (np.ones(len(meta), bool) if layer is None else
                meta.depth.astype("string").str.strip().str.lower().eq(layer).fillna(False).to_numpy(bool))
        if not mask.any():
            raise _Excluded(f"No neurons in selected group {area}:{layer}.")
        masks[role] = mask
        metadata[role] = meta.loc[mask].copy().reset_index(drop=True)
    tensors = {c: {role: data["tensors"][c][settings[role]][:, masks[role], :]
                   for role in ("reference", "population")} for c in CONDITIONS}
    return dict(tensors=tensors, trial_metadata=data["trial_metadata"],
        reference_neurons=metadata["reference"], population_neurons=metadata["population"],
        settings=settings, session_info=info)


def _per_trial_details(pair, min_spikes_per_trial):
    """Direct original stPR/extractor calls; one row per neuron per trial.

    Only lag zero is requested. This is identical to the strength extracted
    by Camille's analyze_trial_coupling, without computing unused lag/delay
    profiles. Silent/undefined rows remain in CSV, with eligible=False.
    """
    from analysis_functions import compute_stpr, extract_coupling_strength
    parts = []
    meta = pair["reference_neurons"].reset_index(drop=True)
    for condition in CONDITIONS:
        a, b = (pair["tensors"][condition][k] for k in ("reference", "population"))
        for trial in pair["trial_metadata"][condition].itertuples(index=False):
            idx = int(trial.tensor_trial_idx)
            spikes = a[idx].sum(axis=1, dtype=float)
            values = np.full(len(meta), np.nan)
            silent_population = not np.any(b[idx])
            if not silent_population:
                for j in np.flatnonzero(spikes > 0):
                    lags, profile = compute_stpr(a[idx, j], b[idx],
                        bin_size_ms=pair["settings"]["bin_size_ms"], max_lag_ms=0,
                        plot_stpr=False, plot_activity=False,
                        trial_id=trial.trial_number, neuron_id=meta.iloc[j].neuron_id)
                    values[j] = extract_coupling_strength(lags, profile)
            frame = meta.copy()
            frame["condition"], frame["trial_id"] = condition, trial.trial_number
            frame["tensor_trial_idx"], frame["n_spikes"] = idx, spikes.astype(int)
            frame["coupling_raw"] = values
            frame["eligible"] = (spikes >= min_spikes_per_trial) & np.isfinite(values)
            frame["measurement_status"] = np.select([
                np.full(len(meta), silent_population), spikes == 0,
                ~np.isfinite(values), spikes < min_spikes_per_trial],
                ["silent_population", "silent_reference", "undefined", "below_spike_threshold"],
                default="valid")
            parts.append(frame)
    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=DETAIL_COLUMNS)
    for key in ("mouse", "session", "session_id"):
        result[key] = pair["session_info"][key]
    for key, value in pair["settings"].items():
        result[key] = "all" if key.endswith("_layer") and value is None else value
    result["n_population_neurons"] = len(pair["population_neurons"])
    result["min_spikes_per_trial"] = min_spikes_per_trial
    result["mode"], result["metric"] = "per_trial", "raw"
    return result


def _trial_summary(details, min_valid_neurons_per_trial=1):
    if details.empty:
        return pd.DataFrame(columns=["mouse", "session", "condition", "trial_id", "score", "n_valid_neurons", "eligible_trial"])
    # All trials retained, including those with zero valid neuron measurements.
    keys = ["mouse", "session", "condition", "trial_id"]
    base = details[keys].drop_duplicates()
    valid = details.loc[details.eligible]
    scores = valid.groupby(keys, as_index=False).agg(score=("coupling_raw", "median"),
                                                   n_valid_neurons=("coupling_raw", "count"))
    result = base.merge(scores, on=keys, how="left")
    result["n_valid_neurons"] = result.n_valid_neurons.fillna(0).astype(int)
    result["eligible_trial"] = result.n_valid_neurons.ge(min_valid_neurons_per_trial) & np.isfinite(result.score)
    return result


def export_trial_table(details, output_dir, *, min_valid_neurons_per_trial=1):
    """Save one row per trial from existing per-trial details; no NWB recalculation.

    Retains all trials with eligible_trial indicating sufficient valid neurons.
    The median uses only eligible neuron measurements. Pooled inputs cannot
    produce per-trial measurements and are rejected.
    """
    if not isinstance(min_valid_neurons_per_trial, (int, np.integer)) or min_valid_neurons_per_trial < 1:
        raise ValueError("min_valid_neurons_per_trial must be a positive integer.")
    required = {"mouse", "session", "condition", "trial_id", "neuron_id", "coupling_raw", "eligible"}
    if not required.issubset(details.columns):
        raise ValueError("Use the per-trial detailed table, not pooled or session-level results.")
    if not details.empty:
        if "mode" in details and not details["mode"].eq("per_trial").all():
            raise ValueError("A pooled table cannot be converted into per-trial scores.")
        if not pd.api.types.is_bool_dtype(details["eligible"]):
            raise ValueError("eligible must contain booleans (True/False).")
        if details.duplicated(["mouse", "session", "condition", "trial_id", "neuron_id"]).any():
            raise ValueError("Duplicate neuron/trial rows; check the input table.")
    trials = _trial_summary(details, min_valid_neurons_per_trial).rename(columns={"score": "median_coupling"})
    keys = ["mouse", "session", "condition", "trial_id"]
    metadata = [c for c in ("session_id", "reference", "population", "reference_layer", "population_layer",
                "mode", "metric", "bin_size_ms", "window_start_s", "window_end_s", "min_spikes_per_trial")
                if c in details.columns]
    if not details.empty:
        totals = details.groupby(keys, as_index=False).agg(n_reference_neurons=("neuron_id", "size"))
        trials = trials.merge(totals, on=keys, how="left", validate="one_to_one")
        if metadata:
            meta = details[keys + metadata].drop_duplicates()
            trials = trials.merge(meta, on=keys, how="left", validate="one_to_one")
    else:
        trials["n_reference_neurons"] = pd.Series(dtype=int)
        for name in metadata:
            trials[name] = pd.Series(dtype=details[name].dtype)
    trials["min_valid_neurons_per_trial"] = min_valid_neurons_per_trial
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output / "per_trial.csv", index=False)
    return trials


def _evaluate(pair, *, pooled, min_trials, min_neurons, min_spikes_pooled,
              min_spikes_per_trial, min_valid_neurons_per_trial):
    n = {c: len(pair["trial_metadata"][c]) for c in CONDITIONS}
    if min(n.values()) < min_trials:
        raise _Excluded(f"Fewer than {min_trials} trials in Hit or Miss.")
    if min(len(pair["reference_neurons"]), len(pair["population_neurons"])) < min_neurons:
        raise _Excluded(f"Fewer than {min_neurons} neurons in a selected group.")
    info, settings = pair["session_info"], pair["settings"]
    row = {k: info[k] for k in ("mouse", "session", "session_id")}
    row.update({k: ("all" if k.endswith("_layer") and v is None else v) for k, v in settings.items()})
    row.update(mode="pooled" if pooled else "per_trial", metric="corrected" if pooled else "raw",
        n_hit=n["Hit"], n_miss=n["Miss"], n_reference=len(pair["reference_neurons"]),
        n_population=len(pair["population_neurons"]), comparison_status="included", reason="")
    if pooled:
        details = analyze_pair(pair, min_spikes=min_spikes_pooled, baseline="within_trial")
        details["mode"], details["metric"] = "pooled", "corrected"
        valid = details.loc[details.eligible]
        row["n_eligible_neurons"] = len(valid)
        row["n_valid_Hit"], row["n_valid_Miss"] = n["Hit"], n["Miss"]
        if len(valid) < min_neurons:
            row.update(comparison_status="excluded", reason=f"Fewer than {min_neurons} eligible paired reference neurons.")
        row["Hit_score"] = valid.Hit_corrected.median()
        row["Miss_score"] = valid.Miss_corrected.median()
        # Paired-neuron median; not a difference of two separate medians.
        row["delta_Hit_minus_Miss"] = valid.delta_corrected.median()
    else:
        details = _per_trial_details(pair, min_spikes_per_trial)
        trials = _trial_summary(details, min_valid_neurons_per_trial)
        usable = trials.loc[trials.eligible_trial]
        row["n_eligible_neurons"] = details.loc[details.eligible, "neuron_id"].nunique()
        for c in CONDITIONS:
            vals = usable.loc[usable.condition.eq(c), "score"]
            row[f"n_valid_{c}"] = len(vals)
            row[f"{c}_score"] = vals.median()
        if min(row["n_valid_Hit"], row["n_valid_Miss"]) < min_trials:
            row.update(comparison_status="excluded", reason=f"Fewer than {min_trials} valid trial medians in Hit or Miss.")
        row["delta_Hit_minus_Miss"] = row["Hit_score"] - row["Miss_score"]
    return details, row


def _aggregate(per_session, min_mice=3, agreement=.75):
    mouse_columns = RESULT_KEYS + ["mouse", "n_sessions", "Hit_score", "Miss_score", "delta_Hit_minus_Miss"]
    summary_columns = RESULT_KEYS + ["n_sessions", "n_mice", "n_Hit_gt_Miss", "n_Miss_gt_Hit",
        "same_direction_fraction", "median_Hit_score", "median_Miss_score",
        "median_delta_Hit_minus_Miss", "exploratory_direction", "descriptive_candidate"]
    numeric_delta = pd.to_numeric(per_session.delta_Hit_minus_Miss, errors="coerce")
    good = per_session.loc[per_session.comparison_status.eq("included") & numeric_delta.notna()]
    if good.empty:
        return pd.DataFrame(columns=mouse_columns), pd.DataFrame(columns=summary_columns)
    mice = good.groupby(RESULT_KEYS + ["mouse"], as_index=False).agg(
        n_sessions=("session", "size"), Hit_score=("Hit_score", "median"),
        Miss_score=("Miss_score", "median"), delta_Hit_minus_Miss=("delta_Hit_minus_Miss", "median"))
    rows = []
    for key, group in mice.groupby(RESULT_KEYS):
        d = group.delta_Hit_minus_Miss
        n, pos, neg = len(d), int(d.gt(SIGN_EPS).sum()), int(d.lt(-SIGN_EPS).sum())
        fraction = max(pos, neg)/n
        direction = "Hit > Miss" if pos > neg else "Miss > Hit" if neg > pos else "mixed"
        candidate = n >= min_mice and fraction >= agreement
        rows.append(dict(zip(RESULT_KEYS, key), n_sessions=int(group.n_sessions.sum()),
            n_mice=n, n_Hit_gt_Miss=pos, n_Miss_gt_Hit=neg,
            same_direction_fraction=fraction, median_Hit_score=group.Hit_score.median(),
            median_Miss_score=group.Miss_score.median(), median_delta_Hit_minus_Miss=d.median(),
            exploratory_direction=direction if candidate else "mixed / insufficient mice",
            descriptive_candidate=candidate))
    summary = pd.DataFrame(rows, columns=summary_columns).sort_values(
        ["suite", "descriptive_candidate", "n_mice", "same_direction_fraction"],
        ascending=[True, False, False, False], ignore_index=True)
    return mice, summary


def _known_layers(meta, min_neurons):
    labels = meta.depth.astype("string").str.strip().str.lower()
    ignore = {"", "nan", "none", "unknown", "unassigned", "<na>"}
    return sorted(x for x, count in labels.value_counts().items() if x not in ignore and count >= min_neurons)


def run_exploratory(project_dir, *, sessions=None, bin_size_ms=5, pooled=False,
        regions=None, window_start=.2, window_end=1., min_trials=10,
        min_neurons=5, min_spikes_pooled=10, min_spikes_per_trial=1,
        min_valid_neurons_per_trial=1, min_mice=3, agreement=.75):
    """One session load; three screens: whole regions, ALM/wM2 layers, wS2/wS1 layers.

    All ordered cross-region pairs; no within-region pairs. Layer screens
    include all actual nonempty layer labels meeting min_neurons, including 1
    where recorded. No figures, inferential tests, balancing or lag estimates.
    Every execution creates a new output folder; no prior CSVs are needed.
    """
    settings = dict(pooled=pooled, bin_size_ms=bin_size_ms, window_start=window_start,
        window_end=window_end, min_trials=min_trials, min_neurons=min_neurons,
        min_spikes_pooled=min_spikes_pooled, min_spikes_per_trial=min_spikes_per_trial,
        min_valid_neurons_per_trial=min_valid_neurons_per_trial, min_mice=min_mice, agreement=agreement)
    _validate(**settings)
    regions = None if regions is None else list(dict.fromkeys([regions] if isinstance(regions, str) else regions))
    if regions is not None and len(regions) < 2:
        raise ValueError("Select at least two regions, or regions=None.")
    root = Path(project_dir).expanduser().resolve()
    paths = _paths(root, sessions)
    output = _new_output(root, "exploratory", dict(settings, regions=regions), paths)
    rows, logs, seen = [], [], set()
    evaluation = {k: settings[k] for k in ("pooled", "min_trials", "min_neurons", "min_spikes_pooled",
                                          "min_spikes_per_trial", "min_valid_neurons_per_trial")}
    for i, path in enumerate(paths, 1):
        print(f"Session {i}/{len(paths)}: {path.stem}", flush=True)
        record = dict(session=path.stem, status="excluded", reason="")
        data = None
        try:
            with _quiet_reader():
                info = _inventory(path)
            info["session"] = path.stem
            record.update({k: info[k] for k in ("mouse", "session_id", "n_hit", "n_miss")})
            key = (info["mouse"], info["session_id"])
            if key in seen:
                raise _Excluded("Duplicate session.")
            if info["invalid_trial_flags"]:
                raise _Excluded("Unknown behavioral flags in Go trials.")
            if min(info["n_hit"], info["n_miss"]) < min_trials:
                raise _Excluded(f"Fewer than {min_trials} Hit or Miss trials.")
            available = sorted(a for a, n in info["regions"].items() if n >= min_neurons)
            selected = available if regions is None else [a for a in available if a in regions]
            # Keep layer screens independent of the optional whole-region restriction.
            needed = sorted(set(selected) | (set(available) & {"ALM", "wM2", "wS2", "wS1"}))
            if len(needed) < 2:
                raise _Excluded("Fewer than two available selected regions.")
            from extract_data_functions import preprocess_data
            with _quiet_reader():
                data = preprocess_data(str(path.parent), path.stem, areas=needed, trial_type=1,
                    window_start=window_start, window_end=window_end, bin_size_ms=bin_size_ms)
            for c in CONDITIONS:
                if len(data["trial_metadata"][c]) != info[f"n_{c.lower()}"]:
                    raise ValueError("Reader and inventory trial counts disagree.")
            jobs = [("regions", a, b, None, None) for a, b in permutations(selected, 2)]
            for suite, areas in (("ALM_wM2_layers", ("ALM", "wM2")), ("wS2_wS1_layers", ("wS2", "wS1"))):
                if not set(areas).issubset(needed):
                    continue
                layers = {a: _known_layers(data["neuron_metadata"][a], min_neurons) for a in areas}
                for a, b in permutations(areas, 2):
                    jobs.extend((suite, a, b, la, lb) for la, lb in product(layers[a], layers[b]))
            start = len(rows)
            record["n_jobs"] = len(jobs)
            for suite, a, b, la, lb in jobs:
                try:
                    pair = _select_loaded(data, info, reference=a, population=b,
                        reference_layer=la, population_layer=lb, window_start=window_start,
                        window_end=window_end, bin_size_ms=bin_size_ms)
                    _, row = _evaluate(pair, **evaluation)
                    rows.append(dict(row, suite=suite))
                except _Excluded as exc:
                    rows.append(dict(suite=suite, reference=a, population=b,
                        reference_layer=la or "all", population_layer=lb or "all",
                        mouse=info["mouse"], session=path.stem, session_id=info["session_id"],
                        mode="pooled" if pooled else "per_trial", metric="corrected" if pooled else "raw",
                        bin_size_ms=bin_size_ms, comparison_status="excluded", reason=str(exc)))
                except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError) as exc:
                    rows.append(dict(suite=suite, reference=a, population=b,
                        reference_layer=la or "all", population_layer=lb or "all",
                        mouse=info["mouse"], session=path.stem, session_id=info["session_id"],
                        mode="pooled" if pooled else "per_trial", metric="corrected" if pooled else "raw",
                        bin_size_ms=bin_size_ms, comparison_status="error", reason=f"{type(exc).__name__}: {exc}"))
            new = rows[start:]
            errors = sum(r["comparison_status"] == "error" for r in new)
            record.update(n_included_pairs=sum(r["comparison_status"] == "included" for r in new), n_pair_errors=errors,
                status="processed_with_errors" if errors else "processed")
            seen.add(key)
        except _Excluded as exc:
            record["reason"] = str(exc)
        except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError) as exc:
            record.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        finally:
            logs.append(record)
            pd.DataFrame(logs).to_csv(output / "inventory.csv", index=False)
            # Checkpoint small session-level rows, never individual neuron profiles.
            pd.DataFrame(rows, columns=SESSION_COLUMNS).to_csv(output / "per_session.csv", index=False)
            data = pair = None
    per_session = pd.DataFrame(rows, columns=SESSION_COLUMNS)
    per_mouse, summary = _aggregate(per_session, min_mice, agreement)
    for name, table in (("per_session", per_session), ("per_mouse", per_mouse), ("summary", summary)):
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Saved exploratory results: {output}")
    return dict(output_dir=output, per_session=per_session, per_mouse=per_mouse,
                summary=summary, inventory=pd.DataFrame(logs), pooled=pooled)


def run_detailed(project_dir, *, sessions=None, reference="ALM", population="wM2",
        reference_layer=None, population_layer=None, bin_size_ms=5, pooled=False,
        window_start=.2, window_end=1., min_trials=10, min_neurons=5,
        min_spikes_pooled=10, min_spikes_per_trial=1, min_valid_neurons_per_trial=1,
        detail_level="trial"):
    """Selected pair, all/selected sessions; choose exported detail.

    detail_level='session': session summary only.
    'trial' (default): session summary plus per_trial.csv (non-pooled only).
    'neuron': also coupling_details.csv, and per_trial.csv when non-pooled.
    Inventory/settings are always saved. Scores are unchanged by export level;
    neuron details remain available in memory for the existing browser.
    None/'all' selects all layers; a string selects one recorded layer.
    """
    if detail_level not in ("session", "trial", "neuron"):
        raise ValueError("detail_level must be 'session', 'trial' or 'neuron'.")
    if pooled and detail_level == "trial":
        raise ValueError("Pooled mode has no per-trial scores: choose detail_level='session' or 'neuron'.")
    settings = dict(pooled=pooled, bin_size_ms=bin_size_ms, window_start=window_start,
        window_end=window_end, min_trials=min_trials, min_neurons=min_neurons,
        min_spikes_pooled=min_spikes_pooled, min_spikes_per_trial=min_spikes_per_trial,
        min_valid_neurons_per_trial=min_valid_neurons_per_trial)
    _validate(**settings)
    settings["detail_level"] = detail_level
    selection = _settings(reference, population, reference_layer, population_layer,
                          window_start, window_end, bin_size_ms)
    root = Path(project_dir).expanduser().resolve()
    paths = _paths(root, sessions)
    job = "detailed_" + "__".join(_tag(selection[r]) + "-" + _tag(selection[f"{r}_layer"] or "all")
                                   for r in ("reference", "population"))
    output = _new_output(root, job, dict(settings, **{k:v for k,v in selection.items()
                                                   if k in ("reference", "population", "reference_layer", "population_layer")}), paths)
    tables, rows, logs, seen = [], [], [], set()
    evaluation = {k: settings[k] for k in ("pooled", "min_trials", "min_neurons", "min_spikes_pooled",
                                          "min_spikes_per_trial", "min_valid_neurons_per_trial")}
    for i, path in enumerate(paths, 1):
        print(f"Session {i}/{len(paths)}: {path.stem}", flush=True)
        record = dict(session=path.stem, status="excluded", reason="")
        pair = None
        try:
            pair = load_pair(root, path.name, reference=reference, population=population,
                reference_layer=reference_layer, population_layer=population_layer,
                window_start=window_start, window_end=window_end, bin_size_ms=bin_size_ms)
            info = pair["session_info"]
            record.update({k: info[k] for k in ("mouse", "session_id", "n_hit", "n_miss")})
            key = (info["mouse"], info["session_id"])
            if key in seen:
                raise _Excluded("Duplicate session.")
            details, row = _evaluate(pair, **evaluation)
            rows.append(dict(row, suite="selected_pair"))
            tables.append(details)
            record.update(status="included" if row["comparison_status"] == "included" else "comparison_excluded",
                          reason=row["reason"], n_rows=len(details), n_eligible=int(details.eligible.sum()))
            seen.add(key)
        except _Excluded as exc:
            record["reason"] = str(exc)
        except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError) as exc:
            record.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        finally:
            logs.append(record)
            pd.DataFrame(logs).to_csv(output / "inventory.csv", index=False)
            pair = None
    details = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=DETAIL_COLUMNS)
    per_session = pd.DataFrame(rows, columns=SESSION_COLUMNS)
    if detail_level == "neuron":
        details.to_csv(output / "coupling_details.csv", index=False)
    per_session.to_csv(output / "per_session.csv", index=False)
    per_trial = (None if pooled or detail_level == "session" else export_trial_table(details, output,
                 min_valid_neurons_per_trial=min_valid_neurons_per_trial))
    print(f"Saved detailed results: {output}")
    return dict(output_dir=output, details=details, per_session=per_session, per_trial=per_trial,
                inventory=pd.DataFrame(logs), pooled=pooled, detail_level=detail_level,
                min_valid_neurons_per_trial=min_valid_neurons_per_trial)


def candidate_table(result, *, suite=None, only_candidates=True):
    """Descriptive recurrence only; never a significance test."""
    table = result["summary"].copy()
    if suite is not None:
        table = table.loc[table.suite.eq(suite)]
    if only_candidates:
        table = table.loc[table.descriptive_candidate]
    return table.reset_index(drop=True)


def browse_results(result):
    """Session/condition menus, trial medians and pagination, with no recomputation."""
    from IPython.display import display, clear_output
    table = result["details"]
    if table.empty:
        print("No detailed measurements. See inventory.csv.")
        display(result["inventory"])
        return None
    pooled = result["pooled"]
    try:
        import ipywidgets as widgets
    except ImportError:
        print("Menus require ipywidgets in this notebook's kernel (%pip install ipywidgets). CSVs are already saved.")
        display(table.head(30))
        return None
    session = widgets.Dropdown(options=[("All sessions", "__all__")] +
        [(s,s) for s in table.session.drop_duplicates()], description="Session:", layout=widgets.Layout(width="95%"))
    condition = widgets.Dropdown(options=["All", "Hit", "Miss"], description="Condition:", disabled=pooled)
    eligible = widgets.Checkbox(value=True, description="Eligible rows only")
    view = widgets.Dropdown(options=["Neuron details"] + ([] if pooled else ["Trial medians"]), description="View:")
    page = widgets.IntText(value=1, description="Page:")
    out = widgets.Output()
    def update(change=None):
        df = table if session.value == "__all__" else table.loc[table.session.eq(session.value)]
        if not pooled and condition.value != "All":
            df = df.loc[df.condition.eq(condition.value)]
        if not pooled and view.value == "Trial medians":
            df = _trial_summary(df, result["min_valid_neurons_per_trial"])
            if eligible.value:
                df = df.loc[df.eligible_trial]
            columns = list(df.columns)
        else:
            if eligible.value:
                df = df.loc[df.eligible]
            columns = [c for c in ["mouse", "session", "neuron_id", "depth", "condition", "trial_id",
                "n_spikes", "n_spikes_Hit", "n_spikes_Miss", "coupling_raw", "Hit_raw", "Miss_raw",
                "Hit_corrected", "Miss_corrected", "delta_corrected", "eligible", "measurement_status"] if c in df]
        n_pages = max(1, (len(df)+49)//50)
        current = min(max(1,page.value), n_pages)
        with out:
            clear_output(wait=True)
            print(f"{len(df)} rows | page {current}/{n_pages} | CSV retains all detailed rows.")
            display(df[columns].iloc[(current-1)*50:current*50].round(4))
    for control in (session, condition, eligible, view, page):
        control.observe(update, names="value")
    display(widgets.VBox([session, widgets.HBox([condition, eligible]), widgets.HBox([view, page]), out]))
    update()
    return dict(session=session, condition=condition, eligible=eligible, view=view, page=page, update=update)
