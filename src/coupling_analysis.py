"""Exploratory screens and per-neuron exports for the existing BIO493 project.

Uses Cami's reader and the existing pooled stPR estimator. The correction is
the exact same-condition trial-mismatch mean used in the previous scanner.
The exploratory screen and the per-neuron export share the same estimator.
No p-values or prediction model are computed.
"""
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
import hashlib
from inspect import signature
from scipy.sparse import csr_matrix
from pathlib import Path
import io
import re
import warnings

import numpy as np
import pandas as pd

CONDITIONS = ("Hit", "Miss")
SIGN_EPS = 1e-12  # Numerical roundoff only.
__all__ = ["load_pair", "estimate_coupling", "analyze_pair", "analyze_sessions",
           "show_table", "run_exploratory_scan", "load_exploratory_scan",
           "get_exploratory_scan", "candidate_table"]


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


def analyze_sessions(project_dir, *, filenames=None, reference="ALM", population="wM2",
        reference_layer=None, population_layer=None, min_trials=10, min_neurons=5,
        min_spikes=10, window_start=0.2, window_end=1.0, bin_size_ms=1,
        baseline="within_trial", output_dir=None):
    """Export the selected pair across all local sessions (or filenames).

    Default inclusion thresholds match the previous screen: >=10 trials per
    outcome, >=5 units in each selected group and >=5 eligible reference units.
    Expected exclusions and file errors are recorded in inventory.csv.
    No existing screen is rerun. Different layer selections use different
    default folders; rerunning the SAME selection replaces its two CSVs.
    """
    if min_trials < 2 or min_neurons < 1 or min_spikes < 1:
        raise ValueError("Invalid trial, neuron or spike threshold.")
    if baseline not in ("within_trial", "across_trials"):
        raise ValueError("Invalid baseline.")
    root = Path(project_dir).expanduser().resolve()
    settings = _settings(reference, population, reference_layer, population_layer,
                         window_start, window_end, bin_size_ms)
    if filenames is None:
        paths = sorted((root / "data").glob("*.nwb"))
    else:
        filenames = [filenames] if isinstance(filenames, (str, Path)) else list(filenames)
        paths = [root / "data" / (Path(f).name.removesuffix(".nwb") + ".nwb") for f in filenames]
    if not paths:
        raise FileNotFoundError(f"No selected .nwb files in {root / 'data'}")
    def tag(value):
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value if value is not None else "all"))
    selection = "__".join(tag(settings[r]) + "_" + tag(settings[f"{r}_layer"])
                           for r in ("reference", "population"))
    output = Path(output_dir) if output_dir is not None else root / "coupling_scan" / f"per_neuron_{selection}"
    tables, records, seen = [], [], set()
    for path in paths:
        record = dict(session=path.stem, status="excluded", reason="", **settings)
        pair = None
        try:
            with _quiet_reader():
                info = _inventory(path)
            record.update({k: info[k] for k in ("mouse", "session_id", "n_hit", "n_miss")})
            key = (info["mouse"], info["session_id"])
            if key in seen:
                raise _Excluded("Duplicate session.")
            if min(info["n_hit"], info["n_miss"]) < min_trials:
                raise _Excluded(f"Fewer than {min_trials} Hit or Miss trials.")
            if min(info["regions"].get(a, 0) for a in (reference, population)) < min_neurons:
                raise _Excluded(f"Selected region absent or fewer than {min_neurons} units.")
            pair = _prepare_pair(path, info, settings)
            record["n_reference"] = len(pair["reference_neurons"])
            record["n_population"] = len(pair["population_neurons"])
            if min(record["n_reference"], record["n_population"]) < min_neurons:
                raise _Excluded(f"Fewer than {min_neurons} units in a selected layer/group.")
            table = analyze_pair(pair, min_spikes=min_spikes, baseline=baseline)
            record["n_eligible"] = int(table.eligible.sum())
            if record["n_eligible"] < min_neurons:
                raise _Excluded(f"Fewer than {min_neurons} eligible reference units.")
            tables.append(table)
            seen.add(key)
            record["status"] = "included"
        except _Excluded as exc:
            record["reason"] = str(exc)
        except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError) as exc:
            record.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        finally:
            records.append(record)
            pair = None
    sessions = pd.DataFrame(records)
    columns = ["mouse", "session", "session_id", "neuron_id", "depth", "reference",
        "population", "reference_layer", "population_layer", "n_hit", "n_miss",
        "n_population_neurons", "n_spikes_Hit", "n_spikes_Miss", "Hit_raw", "Miss_raw",
        "Hit_shuffle_reference", "Miss_shuffle_reference", "Hit_corrected", "Miss_corrected",
        "delta_corrected", "eligible", "window_start_s", "window_end_s", "bin_size_ms",
        "min_spikes", "baseline"]
    per_neuron = (pd.concat(tables, ignore_index=True).sort_values(
        ["mouse", "session", "neuron_id"]).reset_index(drop=True) if tables else pd.DataFrame(columns=columns))
    per_neuron = per_neuron[columns + [c for c in per_neuron if c not in columns]]
    per_neuron["min_trials"], per_neuron["min_neurons"] = min_trials, min_neurons
    sessions["min_trials"], sessions["min_neurons"], sessions["min_spikes"] = min_trials, min_neurons, min_spikes
    sessions["baseline"] = baseline
    output.mkdir(parents=True, exist_ok=True)
    per_neuron.to_csv(output / "per_neuron.csv", index=False)
    sessions.to_csv(output / "inventory.csv", index=False)
    return dict(per_neuron=per_neuron, sessions=sessions, output_dir=output)


def show_table(per_neuron):
    """Browse an already-computed table by session; never rerun NWB analysis.

    The eligible-only checkbox affects display only. The CSV keeps all rows.
    If ipywidgets is unavailable, display a plain table instead.
    """
    from IPython.display import display, HTML, clear_output
    if per_neuron.empty:
        print("No session met the criteria. See inventory.csv for exclusion reasons or errors.")
        return
    columns = ["mouse", "session", "neuron_id", "depth", "n_hit", "n_miss",
        "n_spikes_Hit", "n_spikes_Miss", "Hit_corrected", "Miss_corrected",
        "delta_corrected", "eligible"]
    try:
        import ipywidgets as widgets
    except ImportError:
        print("Optional session menu: run %pip install ipywidgets, then rerun this display cell.")
        display(per_neuron.loc[per_neuron.eligible, columns])
        return
    sessions = per_neuron[["mouse", "session", "n_hit", "n_miss"]].drop_duplicates()
    options = [(f"{r.mouse} | {r.session.split('_ses-')[-1][:15]} | {r.n_hit} Hit / {r.n_miss} Miss", r.session)
               for r in sessions.itertuples()]
    menu = widgets.Dropdown(options=[("All sessions", "__all__")] + options,
        value=options[0][1], description="Session:", layout=widgets.Layout(width="700px"))
    eligible = widgets.Checkbox(value=True, description="Eligible neurons only")
    out = widgets.Output()
    def update(change=None):
        view = per_neuron if menu.value == "__all__" else per_neuron.loc[per_neuron.session.eq(menu.value)]
        total = len(view)
        if eligible.value:
            view = view.loc[view.eligible]
        labels = view[columns].rename(columns={"depth": "reference_neuron_layer", "delta_corrected": "Hit_minus_Miss"}).copy()
        dates = pd.to_datetime(labels.session.str.extract(r"_ses-(\d{8}T\d{6})")[0],
                               format="%Y%m%dT%H%M%S", errors="coerce")
        labels["session"] = dates.dt.strftime("%Y-%m-%d %H:%M:%S").fillna(labels.session)
        with out:
            clear_output(wait=True)
            selection = per_neuron.iloc[0]
            print(f"{selection.reference}:{selection.reference_layer} vs {selection.population}:{selection.population_layer}")
            print(f"{len(view)} / {total} rows. One row = one reference neuron in one session.")
            display(HTML("<div style='max-height:500px;overflow:auto'>" + labels.to_html(
                index=False, float_format=lambda x: f"{x:.4f}", escape=True) + "</div>"))
    menu.observe(update, names="value")
    eligible.observe(update, names="value")
    display(widgets.VBox([menu, eligible, out]))
    update()
    return dict(session=menu, eligible=eligible, update=update)


# Original exploratory-screen estimator and aggregation.

def _trial_weights(counts, n_draws, seed, session_id):
    """Share the same trial draws across all pairs in a session."""
    if n_draws == 0 or counts["Hit"] == counts["Miss"]:
        return {c: None for c in CONDITIONS}

    n_equal = min(counts.values())
    digest = hashlib.sha256(session_id.encode("utf-8")).digest()
    rng = np.random.default_rng([seed, int.from_bytes(digest[:8], "little")])
    weights = {}
    for c, n in counts.items():
        if n == n_equal:
            weights[c] = None
            continue
        w = np.zeros((n_draws, n), dtype=np.float64)
        for row in w:
            row[rng.choice(n, size=n_equal, replace=False)] = 1
        weights[c] = w
    return weights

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

def _analyse_session(d, info, filename, by_layer, min_neurons, min_spikes,
                     balance_draws, seed, bin_size_ms):
    counts = {c: len(d["trial_metadata"][c]) for c in CONDITIONS}
    if counts != {"Hit": info["n_hit"], "Miss": info["n_miss"]}:
        raise ValueError(f"Trial counts differ from the reader: {counts}.")

    w = _trial_weights(counts, balance_draws, seed, info["session_id"])
    groups = {}
    for region, meta in d["neuron_metadata"].items():
        layers = sorted(meta["depth"].dropna().astype(str).unique()) if by_layer else ["all"]
        for layer in layers:
            if by_layer and layer.strip().lower() in {"", "nan", "none", "unknown", "unassigned"}:
                continue
            mask = (
                meta["depth"].astype(str).eq(layer).to_numpy()
                if by_layer else np.ones(len(meta), dtype=bool)
            )
            if mask.sum() < min_neurons:
                continue
            groups[region, layer] = {
                c: (
                    d["tensors"][c][region][:, mask, :]
                    if by_layer else d["tensors"][c][region]
                )
                for c in CONDITIONS
            }

    target = {
        key: {c: _target_stats(tensors[c], w[c]) for c in CONDITIONS}
        for key, tensors in groups.items()
    }
    rows = []
    for ref, tensors in groups.items():
        # Prepare one source at a time so layer scans do not retain all draw tensors.
        source = {c: _source_stats(tensors[c], w[c]) for c in CONDITIONS}
        keep_spikes = np.logical_and.reduce([
            source[c].trial_spikes.sum(axis=0) >= min_spikes for c in CONDITIONS
        ])
        if keep_spikes.sum() < min_neurons:
            continue

        for pop, b in target.items():
            if ref[0] == pop[0] or any(b[c].mean_rate_per_bin <= 0 for c in CONDITIONS):
                continue
            h = _pair_scores(source["Hit"], b["Hit"], w["Hit"])
            m = _pair_scores(source["Miss"], b["Miss"], w["Miss"])
            keep = keep_spikes & np.isfinite(h[2]) & np.isfinite(m[2])
            if keep.sum() < min_neurons:
                continue

            gap_draws, units_draws = [], []
            if balance_draws > 0:
                # Singleton draw axis broadcasts the full (smaller) condition.
                hit_d, miss_d = np.broadcast_arrays(h[3], m[3])
                for hit_row, miss_row in zip(hit_d, miss_d):
                    valid = keep & np.isfinite(hit_row) & np.isfinite(miss_row)
                    if valid.sum() >= min_neurons:
                        gap_draws.append(np.median(hit_row[valid] - miss_row[valid]))
                        units_draws.append(int(valid.sum()))

            low, med, high = (
                np.percentile(gap_draws, [5, 50, 95]) if gap_draws else [np.nan] * 3
            )
            rows.append({
                "mouse": info["mouse"],
                "session": filename,
                "reference": f"{ref[0]}:{ref[1]}",
                "population": f"{pop[0]}:{pop[1]}",
                "n_hit": counts["Hit"],
                "n_miss": counts["Miss"],
                "n_reference_used": int(keep.sum()),
                "n_reference_total": int(keep.size),
                "n_target": groups[pop]["Hit"].shape[1],
                "target_Hit_Hz": b["Hit"].mean_rate_per_bin * 1000 / bin_size_ms,
                "target_Miss_Hz": b["Miss"].mean_rate_per_bin * 1000 / bin_size_ms,
                "Hit_raw": np.median(h[0][keep]),
                "Miss_raw": np.median(m[0][keep]),
                "delta_raw": np.median(h[0][keep] - m[0][keep]),
                "Hit_shuffle_reference": np.median(h[1][keep]),
                "Miss_shuffle_reference": np.median(m[1][keep]),
                "Hit_corrected": np.median(h[2][keep]),
                "Miss_corrected": np.median(m[2][keep]),
                "delta_corrected": np.median(h[2][keep] - m[2][keep]),
                "n_balanced_each": min(counts.values()) if balance_draws else 0,
                "n_balanced_draws_valid": len(gap_draws),
                "balanced_reference_neurons_min": min(units_draws) if units_draws else np.nan,
                "balanced_fraction_Hit_gt_Miss": (
                    float(np.mean(np.asarray(gap_draws) > SIGN_EPS)) if gap_draws else np.nan
                ),
                "delta_balanced_p05": low,
                "delta_balanced": med,
                "delta_balanced_p95": high,
            })

    return rows

def _summarize(per_session, min_mice, agreement):
    keys = ["reference", "population"]
    per_mouse = per_session.groupby(keys + ["mouse"], as_index=False).agg(
        n_sessions=("session", "size"),
        delta_raw=("delta_raw", "median"),
        Hit_corrected=("Hit_corrected", "median"),
        Miss_corrected=("Miss_corrected", "median"),
        delta_corrected=("delta_corrected", "median"),
        delta_balanced=("delta_balanced", "median"),
    )

    rows = []
    for (ref, pop), g in per_mouse.groupby(keys, sort=True):
        d = g["delta_corrected"]
        b = g["delta_balanced"]
        n = len(g)
        n_hit = int(d.gt(SIGN_EPS).sum())
        n_miss = int(d.lt(-SIGN_EPS).sum())
        n_balanced = int(b.notna().sum())
        n_hit_bal = int(b.gt(SIGN_EPS).sum())
        n_miss_bal = int(b.lt(-SIGN_EPS).sum())
        n_hit_both = int((d.gt(SIGN_EPS) & b.gt(SIGN_EPS)).sum())
        n_miss_both = int((d.lt(-SIGN_EPS) & b.lt(-SIGN_EPS)).sum())
        hit_above_ref = g["Hit_corrected"].gt(SIGN_EPS)
        recurrent = "insufficient mice" if n < min_mice else "mixed"
        if n >= min_mice:
            if n_hit / n >= agreement:
                recurrent = "Hit > Miss"
            elif n_miss / n >= agreement:
                recurrent = "Miss > Hit"

        rows.append({
            "reference": ref,
            "population": pop,
            "n_sessions": int(g["n_sessions"].sum()),
            "n_mice": n,
            "n_Hit_gt_Miss": n_hit,
            "n_Miss_gt_Hit": n_miss,
            "n_Hit_above_shuffle_ref": int(hit_above_ref.sum()),
            "n_Miss_above_shuffle_ref": int(g["Miss_corrected"].gt(SIGN_EPS).sum()),
            "n_Hit_above_ref_and_gt_Miss": int((hit_above_ref & d.gt(SIGN_EPS)).sum()),
            "median_Hit_corrected": g["Hit_corrected"].median(),
            "median_Miss_corrected": g["Miss_corrected"].median(),
            "median_delta_corrected": d.median(),
            "n_mice_balanced": n_balanced,
            "n_Hit_gt_Miss_balanced": n_hit_bal,
            "n_Miss_gt_Hit_balanced": n_miss_bal,
            "n_Hit_gt_Miss_both": n_hit_both,
            "n_Miss_gt_Hit_both": n_miss_both,
            "median_delta_balanced": b.median() if n_balanced else np.nan,
            "exploratory_direction": recurrent,
        })

    recurrence = pd.DataFrame(rows).sort_values(
        ["n_Hit_gt_Miss_both", "n_Hit_gt_Miss", "n_mice", "median_delta_corrected"],
        ascending=False, ignore_index=True,
    )
    return per_mouse, recurrence


def _screen_directory(project_dir, by_layer, regions):
    areas = (regions,) if isinstance(regions, str) else tuple(regions or ("all",))
    name = ("exploratory_regions" + ("_" + "_".join(areas) if regions is not None else "")
            if not by_layer else "exploratory_layers_" + "_".join(areas))
    return Path(project_dir).expanduser().resolve() / "coupling_scan" / name


def run_exploratory_scan(project_dir, *, by_layer=False, regions=None,
        min_trials=10, min_neurons=5, min_spikes=10, balance_draws=50,
        min_mice=3, agreement=0.75, seed=493, window_start=0.2,
        window_end=1.0, bin_size_ms=1, output_dir=None):
    """Run the original exploratory screen, across regions or their layers.

    regions=None includes all available regions. For a layer screen, the
    notebook selects regions=('ALM','wM2'). This retains the original paired
    median, balanced subsampling and mouse-first aggregation. The descriptive
    candidate rule is >=min_mice and >=agreement of mice in the same direction;
    it is not a statistical test. New outputs use English filenames.
    """
    from extract_data_functions import preprocess_data

    if (min_trials < 2 or min_neurons < 1 or min_spikes < 1 or balance_draws < 0
            or min_mice < 2 or seed < 0 or not 0.5 < agreement <= 1):
        raise ValueError("Invalid trial, neuron, draw or recurrence settings.")
    _settings("reference", "population", None, None, window_start, window_end, bin_size_ms)
    if regions is not None:
        regions = (regions,) if isinstance(regions, str) else tuple(regions)
        if len(regions) < 2 or len(set(regions)) != len(regions):
            raise ValueError("Choose at least two different regions.")
    root = Path(project_dir).expanduser().resolve()
    paths = sorted((root / "data").glob("*.nwb"))
    if not paths:
        raise FileNotFoundError(f"No .nwb files in {root / 'data'}")
    rows, audit, counts, seen, recorded = [], [], [], set(), {}
    unknown = {"", "nan", "none", "na", "n/a", "<na>", "unassigned",
               "unassigned_layer", "unknown"}
    for path in paths:
        log = dict(session=path.stem, status="excluded", reason="", n_pairs=0)
        data = None
        try:
            with _quiet_reader():
                info = _inventory(path)
            log.update({k: info[k] for k in ("mouse", "session_id", "n_hit", "n_miss")})
            log["regions_after_filters"] = ", ".join(f"{a} ({n})" for a, n in sorted(info["regions"].items()))
            key = (info["mouse"], info["session_id"])
            if key in seen:
                raise _Excluded("Duplicate session.")
            if info["invalid_trial_flags"]:
                raise _Excluded("Unknown behavioral flags in Go trials.")
            if min(info["n_hit"], info["n_miss"]) < min_trials:
                raise _Excluded(f"Fewer than {min_trials} Hit or Miss trials.")
            areas = (list(regions) if regions is not None else
                     [a for a, n in sorted(info["regions"].items()) if n >= min_neurons])
            if len(areas) < 2 or any(info["regions"].get(a, 0) < min_neurons for a in areas):
                raise _Excluded(f"Fewer than {min_neurons} units in a selected region, or fewer than two regions.")
            with _quiet_reader():
                data = preprocess_data(str(path.parent), path.stem, areas=areas, trial_type=1,
                    window_start=window_start, window_end=window_end, bin_size_ms=bin_size_ms)
            if by_layer:
                for area in areas:
                    meta = data["neuron_metadata"][area]
                    labels = meta.depth.astype("string").str.strip().str.lower()
                    labels = labels.mask(labels.isin(unknown)).fillna("unknown")
                    data["neuron_metadata"][area] = meta.assign(depth=labels.astype(object))
                    for layer, n in labels.value_counts().items():
                        counts.append(dict(mouse=info["mouse"], session=path.stem,
                                           region=area, layer=layer, n_neurons=int(n)))
                        if layer != "unknown":
                            recorded.setdefault(area, {}).setdefault(layer, set()).add(path.stem)
            estimates = _analyse_session(data, info, path.stem, by_layer=by_layer,
                min_neurons=min_neurons, min_spikes=min_spikes, balance_draws=balance_draws,
                seed=seed, bin_size_ms=bin_size_ms)
            seen.add(key)
            rows.extend(estimates)
            log["n_pairs"] = len(estimates)
            if estimates:
                log["status"] = "included"
            else:
                log["reason"] = "No pair meets the selected criteria."
        except _Excluded as exc:
            log["reason"] = str(exc)
        except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError) as exc:
            log.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        finally:
            audit.append(log)
            data = None
    keys = ["reference", "population"]
    per_session = pd.DataFrame(rows) if rows else pd.DataFrame(columns=keys + [
        "mouse", "session", "delta_corrected", "delta_balanced"])
    if rows:
        per_mouse, recurrence = _summarize(per_session, min_mice, agreement)
    else:
        per_mouse = pd.DataFrame(columns=keys + ["mouse", "n_sessions", "delta_corrected", "delta_balanced"])
        recurrence = pd.DataFrame(columns=keys + ["n_sessions", "n_mice", "n_Hit_gt_Miss",
            "n_Miss_gt_Hit", "median_delta_corrected", "median_delta_balanced", "exploratory_direction"])
    if by_layer:
        availability = []
        for area, layers in recorded.items():
            for other, other_layers in recorded.items():
                if area == other:
                    continue
                for layer, sessions in layers.items():
                    for other_layer, other_sessions in other_layers.items():
                        availability.append((f"{area}:{layer}", f"{other}:{other_layer}",
                                             len(sessions & other_sessions)))
        available = pd.DataFrame(availability, columns=keys + ["n_sessions_with_both_layers"])
        recurrence = available.merge(recurrence, on=keys, how="left", validate="one_to_one")
        for column in recurrence:
            if column.startswith("n_"):
                recurrence[column] = recurrence[column].fillna(0).astype(int)
    config = pd.DataFrame([dict(regions="all" if regions is None else ",".join(regions),
        by_layer=by_layer, trial_type=1, n_nwb_files=len(paths), min_trials=min_trials,
        min_neurons=min_neurons, min_spikes=min_spikes, balance_draws=balance_draws,
        min_mice=min_mice, agreement=agreement, seed=seed, window_start_s=window_start,
        window_end_s=window_end, bin_size_ms=bin_size_ms, delta="Hit-Miss", lag_ms=0)])
    result = dict(inventory=pd.DataFrame(audit), per_session=per_session,
                  per_mouse=per_mouse, recurrence=recurrence, settings=config)
    if by_layer:
        result["layer_counts"] = pd.DataFrame(counts, columns=["mouse", "session", "region", "layer", "n_neurons"])
    output = Path(output_dir) if output_dir is not None else _screen_directory(root, by_layer, regions)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        table.to_csv(output / f"{name}.csv", index=False)
    return {**result, "output_dir": output}


def get_exploratory_scan(project_dir, *, by_layer=False, regions=None,
                         force_recompute=False, output_dir=None, **scan_options):
    """Load a complete matching screen, or calculate it from local NWB files.

    Missing folders, missing CSVs or incompatible settings trigger a fresh
    scan. The scanner creates all output directories. Existing complete
    results can also be reviewed without local NWB files. force_recompute
    requests a new calculation even when matching CSVs already exist.
    """
    root = Path(project_dir).expanduser().resolve()
    if regions is not None:
        regions = (regions,) if isinstance(regions, str) else tuple(regions)
    output = Path(output_dir) if output_dir is not None else _screen_directory(root, by_layer, regions)
    arguments = signature(run_exploratory_scan).bind(root, by_layer=by_layer,
        regions=regions, output_dir=output, **scan_options)
    arguments.apply_defaults()
    options = arguments.arguments
    expected = {name: options[name] for name in (
        "by_layer", "min_trials", "min_neurons", "min_spikes", "balance_draws",
        "min_mice", "agreement", "seed", "bin_size_ms")}
    expected.update(regions="all" if regions is None else ",".join(regions),
                    window_start_s=options["window_start"], window_end_s=options["window_end"])
    required = ["inventory", "per_session", "per_mouse", "recurrence", "settings"]
    if by_layer:
        required.append("layer_counts")
    reason = "Recalculation requested." if force_recompute else "Results are missing or incomplete."
    if not force_recompute and all((output / f"{name}.csv").is_file() for name in required):
        try:
            result = load_exploratory_scan(output)
            saved = result["settings"]
            valid = len(saved) == 1 and all(
                name in saved and saved.iloc[0][name] == value
                for name, value in expected.items())
            columns = {
                "inventory": {"session", "status", "reason"},
                "per_session": {"reference", "population", "mouse", "session", "delta_corrected"},
                "per_mouse": {"reference", "population", "mouse", "n_sessions", "delta_corrected"},
                "recurrence": {"reference", "population", "n_mice", "n_Hit_gt_Miss",
                               "n_Miss_gt_Hit", "median_delta_corrected"},
            }
            if by_layer:
                columns["layer_counts"] = {"mouse", "session", "region", "layer", "n_neurons"}
            valid = valid and all(names.issubset(result[key].columns) for key, names in columns.items())
            local_files = list((root / "data").glob("*.nwb"))
            if valid and local_files and "n_nwb_files" in saved:
                valid = int(saved.iloc[0]["n_nwb_files"]) == len(local_files)
            if valid:
                print(f"Loaded existing results: {output}")
                return result
            reason = "Saved settings or CSV structure differ from the requested screen."
        except (OSError, ValueError, KeyError, UnicodeError, pd.errors.ParserError) as exc:
            reason = f"Saved CSVs could not be loaded ({type(exc).__name__})."
    if not any((root / "data").glob("*.nwb")):
        raise FileNotFoundError(f"{reason} Calculation requires .nwb files in {root / 'data'}.")
    print(f"{reason} Calculating {'layer' if by_layer else 'region'} screen from NWB files...")
    result = run_exploratory_scan(**options)
    print(f"Saved CSV files: {output}")
    return result


def load_exploratory_scan(folder):
    """Read existing screen CSVs, accepting their original French filenames.

    Existing values are not recalculated or changed. Legacy audit labels and
    layer-count headers are translated for the English notebook.
    """
    folder = Path(folder)
    aliases = dict(inventory=("inventory", "inventaire"), per_session=("per_session", "par_session"),
        per_mouse=("per_mouse", "par_souris"), recurrence=("recurrence",),
        settings=("settings", "parametres"), layer_counts=("layer_counts", "neurones_par_couche"))
    result = {"output_dir": folder}
    for name, choices in aliases.items():
        path = next((folder / f"{n}.csv" for n in choices if (folder / f"{n}.csv").is_file()), None)
        if path is None:
            if name in ("per_session", "recurrence"):
                raise FileNotFoundError(f"Missing {name} CSV in {folder}. Check the notebook's folder setting.")
            result[name] = pd.DataFrame()
            continue
        try:
            table = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            table = pd.DataFrame()
        table = table.rename(columns={"statut": "status", "raison": "reason", "n_paires": "n_pairs",
            "n_sessions_deux_couches": "n_sessions_with_both_layers", "couche": "layer", "n_neurones": "n_neurons"})
        if "status" in table:
            table["status"] = table.status.replace({"analysée": "included", "exclue": "excluded", "erreur": "error"})
        result[name] = table
    return result


def candidate_table(screen, *, only_candidates=True):
    """A compact descriptive view of recurrence; considers BOTH directions.

    Uses the screen's recorded min_mice/agreement (defaults: 3 and 0.75).
    Neurons are summarized within sessions, then sessions within each mouse.
    The sign-agreement fraction and balanced-draw results are not p-values.
    """
    recurrence = screen["recurrence"].copy()
    if recurrence.empty:
        return recurrence
    settings = screen.get("settings", pd.DataFrame())
    min_mice = int(settings.iloc[0].get("min_mice", 3)) if not settings.empty else 3
    agreement = float(settings.iloc[0].get("agreement", 0.75)) if not settings.empty else 0.75
    recurrence["same_direction_fraction"] = (
        recurrence[["n_Hit_gt_Miss", "n_Miss_gt_Hit"]].max(axis=1)
        / recurrence.n_mice.replace(0, np.nan))
    recurrence["descriptive_candidate"] = (
        recurrence.n_mice.ge(min_mice) & recurrence.same_direction_fraction.ge(agreement))
    if only_candidates:
        recurrence = recurrence.loc[recurrence.descriptive_candidate].copy()
    recurrence["_size"] = recurrence.median_delta_corrected.abs()
    recurrence = recurrence.sort_values(["descriptive_candidate", "n_mice", "same_direction_fraction", "_size"],
                                        ascending=False, kind="stable")
    columns = ["reference", "population", "n_sessions", "n_mice", "same_direction_fraction",
        "median_Hit_corrected", "median_Miss_corrected", "median_delta_corrected",
        "n_mice_balanced", "median_delta_balanced", "exploratory_direction", "descriptive_candidate"]
    return recurrence[[c for c in columns if c in recurrence]].reset_index(drop=True)
