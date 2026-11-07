"""Exploratory cross-region Hit/Miss screen for the BIO-493 NWB files.

In the notebook, after adding
src/ to sys.path, run:
    from scan_coupling import run_coupling_scan
    result = run_coupling_scan(project_dir)

The score is the project's pooled stPR at lag 0, with within-trial target
centering. The corrected score subtracts the exact mean over same-condition
trial re-pairings that never match a trial to itself. This removes the
component explained by average task-aligned activity under that reference;
it cannot rule out shared trial-specific inputs or movements.
"""

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


CONDITIONS = ("Hit", "Miss")
SIGN_EPS = 1e-12  # Numerical roundoff only, not a biological threshold.


def _read_inventory(path):
    """Read trial and unit metadata; use the project's unit selection."""
    from pynwb import NWBHDF5IO
    from helper_functions import filter_area

    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        if nwb.trials is None or nwb.units is None:
            raise ValueError("Table des essais ou des neurones absente.")

        trials = pd.DataFrame({
            key: nwb.trials[key][:]
            for key in ("trial_type", "early_lick", "lick_flag")
        })
        meta = pd.DataFrame({
            key: nwb.units[key][:]
            for key in ("location", "ccf_location", "rsUnits", "fsUnits")
        })
        mouse = getattr(nwb.subject, "subject_id", None)
        session_id = nwb.session_id or nwb.identifier or path.stem

    match = re.match(r"sub-([^_]+)_ses-", path.stem)
    from_filename = match.group(1) if match else None
    mouse = str(mouse).strip().removeprefix("sub-") if mouse else from_filename
    if not mouse:
        raise ValueError("Identifiant de souris introuvable.")
    if from_filename and mouse != from_filename:
        raise ValueError(f"Identifiants de souris discordants: {mouse}, {from_filename}.")

    target_trials = trials.loc[trials["trial_type"].eq(1)]
    known_early = target_trials["early_lick"].isin([0, 1])
    valid = target_trials.loc[target_trials["early_lick"].eq(0)]
    known_lick = valid["lick_flag"].isin([0, 1])
    invalid_flags = int((~known_early).sum() + (~known_lick).sum())

    candidates = meta.loc[meta["rsUnits"].eq(1) | meta["fsUnits"].eq(1)]
    kept = [i for i in candidates.index if filter_area(candidates.loc[[i]])]
    counts = candidates.loc[kept, "location"].value_counts()
    return {
        "mouse": mouse,
        "session_id": str(session_id),
        "n_hit": int(valid["lick_flag"].eq(1).sum()),
        "n_miss": int(valid["lick_flag"].eq(0).sum()),
        "invalid_trial_flags": invalid_flags,
        "raw_regions": ", ".join(sorted(meta["location"].dropna().astype(str).unique())),
        "regions": {str(k): int(v) for k, v in counts.items()},
    }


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
        raise ValueError("Il faut au moins deux essais alignés et la même fenêtre.")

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
        raise ValueError(f"Comptage différent de celui du lecteur: {counts}.")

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

import contextlib
import io

def run_coupling_scan(
    project_dir, *, by_layer=False, min_trials=10, min_neurons=5, min_spikes=10,
    balance_draws=50, min_mice=3, agreement=0.75, seed=493, exclude_mice=(),
    window_start=0.2, window_end=1.0, bin_size_ms=1, run_name=None,
):
    """Scan downloaded NWB sessions and write four tables plus settings.

    Primary estimate: paired median of corrected Hit minus corrected Miss
    across eligible reference neurons, computed within each session. Across
    sessions, summarize within a mouse first. The direction label uses a
    descriptive screen (default >=3 mice and >=75% same sign), not a test.

    The optional balanced control subsamples only the larger trial group;
    percentiles of these draws are not confidence intervals. All full-data
    comparisons use the same reference neurons in Hit and Miss. A draw drops
    only neurons with an undefined score (e.g. no spikes in the draw), and
    reports how many remained. Set balance_draws=0 to skip that control.
    """
    from extract_data_functions import preprocess_data

    if run_name is not None and not re.fullmatch(r"[a-zA-Z0-9_-]+", run_name):
        raise ValueError("run_name doit contenir seulement des lettres, chiffres, _ ou -.")
    if (
        min_trials < 2 or min_neurons < 1 or min_spikes < 1
        or min_mice < 2 or balance_draws < 0 or seed < 0
        or not 0.5 < agreement <= 1
    ):
        raise ValueError("Paramètres invalides: essais >=2, souris >=2, accord >50%.")
    if not 0 <= window_start < window_end <= 1.0 or bin_size_ms <= 0:
        raise ValueError("Fenêtre ou taille de bin invalide.")
    n_bins = (window_end - window_start) * 1000 / bin_size_ms
    if not np.isclose(n_bins, round(n_bins)):
        raise ValueError("La durée doit être un multiple de la taille du bin.")

    data_dir = Path(project_dir).expanduser() / "data"
    files = sorted(data_dir.glob("*.nwb"))
    if not files:
        raise FileNotFoundError(f"Aucun .nwb trouvé dans {data_dir}")
    exclude_mice = {str(x).removeprefix("sub-") for x in exclude_mice}

    rows, audit, seen = [], [], set()
    for path in files:
        print(f"Session : {path.stem}", flush=True)
        record = {"session": path.stem, "status": "excluded", "reason": "", "n_pairs": 0}
        audit.append(record)
        try:
            info = _read_inventory(path)
            record.update({k: v for k, v in info.items() if k != "regions"})
            record["regions_after_filters"] = ", ".join(
                f"{k} ({v})" for k, v in sorted(info["regions"].items())
            )
            key = (info["mouse"], info["session_id"])
            if key in seen:
                record["reason"] = "Enregistrement déjà traité."
                continue
            if info["mouse"] in exclude_mice:
                record["reason"] = "Souris exclue de ce balayage."
                continue
            if info["invalid_trial_flags"]:
                record["reason"] = "Certains essais Go ont des indicateurs comportementaux inconnus."
                continue
            if min(info["n_hit"], info["n_miss"]) < min_trials:
                record["reason"] = f"Moins de {min_trials} essais dans au moins une condition."
                continue
            regions = [r for r, n in sorted(info["regions"].items()) if n >= min_neurons]
            if len(regions) < 2:
                record["reason"] = f"Moins de deux régions avec {min_neurons} neurones."
                continue

            with contextlib.redirect_stdout(io.StringIO()):
                d = preprocess_data(
                    str(data_dir), path.stem, areas=regions, trial_type=1,
                    window_start=window_start,
                    window_end=window_end,
                    bin_size_ms=bin_size_ms,
                )
            results = _analyse_session(
                d, info, path.stem, by_layer, min_neurons, min_spikes,
                balance_draws, seed, bin_size_ms,
            )
            del d
            seen.add(key)
            rows.extend(results)
            record["n_pairs"] = len(results)
            if results:
                record["status"] = "included"
            else:
                record["reason"] = "Aucune paire ne passe les seuils par groupe et condition."
        except (KeyError, ValueError, OSError, TypeError, AttributeError, IndexError) as exc:
            record["status"] = "error"
            record["reason"] = f"{type(exc).__name__}: {exc}"
            print(f"  Erreur : {record['reason']}", flush=True)

    out_dir = Path(project_dir).expanduser() / "coupling_scan" / (
        "layers" if by_layer else "regions"
    )
    if run_name is not None:
        out_dir = out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    per_session = pd.DataFrame(rows)
    per_mouse = recurrence = pd.DataFrame()
    if not per_session.empty:
        per_mouse, recurrence = _summarize(per_session, min_mice, agreement)
    result = {
        "inventaire": pd.DataFrame(audit),
        "par_session": per_session,
        "par_souris": per_mouse,
        "recurrence": recurrence,
    }

    config = pd.DataFrame([{
        "by_layer": by_layer, "min_trials": min_trials, "min_neurons": min_neurons,
        "min_spikes": min_spikes, "balance_draws": balance_draws, "min_mice": min_mice,
        "agreement": agreement, "seed": seed, "window_start_s": window_start,
        "window_end_s": window_end, "bin_size_ms": bin_size_ms,
        "exclude_mice": ",".join(sorted(exclude_mice)), "n_nwb_files": len(files),
        "delta": "Hit-Miss", "lag_ms": 0,
    }])
    for name, table in {**result, "parametres": config}.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)

    print(f"Résultats enregistrés dans : {out_dir}")
    if recurrence.empty:
        print("Aucune paire exploitable. Regarde la colonne reason dans inventaire.")
    return result
