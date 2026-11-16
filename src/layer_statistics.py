"""
Statistics of ALM-wM2 coupling by cortical layer (notebook 8).

Two tests for every layer combination (reference layer -> population layer):

STEP 1 - Is there coupling? (same test as notebook 6, non-pooled cell)
    Observed : median over trials of the per-trial coupling score, with
               ALM and wM2 taken from the SAME trial.
    Null     : the wM2 trial paired with each ALM trial is shuffled
               (no trial keeps its own partner) and the median is
               recomputed. One-sided: observed > null?
    Done separately for Hit and for Miss.

STEP 2 - Is coupling different between Hit and Miss?
    Observed : median(Hit trial scores) - median(Miss trial scores).
    Null     : Hit/Miss labels are shuffled between trials (group sizes
               kept), the difference is recomputed. Two-sided.

Per-trial score (identical to notebook 6, cell 2)
    For trial i of the reference area and trial j of the population area:
    for every reference neuron with >= min_spikes_per_trial spikes in
    trial i, the lag-0 stPR against the population of trial j
    (compute_stpr in analysis_functions.py), then the median across
    those neurons. The real score of trial i is the (i, i) pairing.

Speed
    All (i, j) trial pairings are computed at once with matrix products.
    The lag-0 stPR is
        sum_t f_n(t) * P_j(t) / (spikes_n * sum_k mu_k,j)
    which is exactly what compute_stpr returns at lag 0
    (checked numerically in check_against_compute_stpr()).

Because many layer combinations are tested, Benjamini-Hochberg q-values
(false-discovery rate) are reported next to the p-values.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hit_miss_functions import hit_miss_label_shuffle_test


# ======================================================================
# 1. Score of every (reference trial, population trial) pairing
# ======================================================================

def pair_score_matrix(tensor_A, tensor_B, min_spikes_per_trial=1,
                      min_valid_neurons_per_trial=1):
    """
    Coupling score for every pairing of a reference trial with a
    population trial.

    Args:
        tensor_A : ndarray (n_trials, n_A, n_bins)  reference area/layer
        tensor_B : ndarray (n_trials, n_B, n_bins)  population area/layer
        min_spikes_per_trial : int
            Reference neurons need at least this many spikes in a trial.
        min_valid_neurons_per_trial : int
            A trial is eligible only if at least this many reference
            neurons pass the spike threshold (and the population is not
            silent).

    Returns:
        S : ndarray (n_eligible, n_eligible)
            S[i, j] = median lag-0 stPR of the reference neurons of
            eligible trial i against the population of eligible trial j.
            The diagonal is the real (same-trial) score.
        eligible_idx : ndarray of int
            Positions (in the tensors) of the eligible trials.
        n_valid_neurons : ndarray of int (n_eligible,)
            Reference neurons used in each eligible trial.
    """
    A = np.asarray(tensor_A, dtype=np.float64)
    B = np.asarray(tensor_B, dtype=np.float64)

    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("Tensors must have shape (trials, neurons, bins).")
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[2]:
        raise ValueError("A and B must have the same trials and time bins.")

    spikes = A.sum(axis=2)                                  # (T, n_A)
    use = spikes >= min_spikes_per_trial                    # (T, n_A)
    eligible = ((use.sum(axis=1) >= min_valid_neurons_per_trial)
                & B.any(axis=(1, 2)))
    eligible_idx = np.flatnonzero(eligible)

    if len(eligible_idx) == 0:
        return np.empty((0, 0)), eligible_idx, np.empty(0, dtype=int)

    A = A[eligible_idx]
    B = B[eligible_idx]
    spikes = spikes[eligible_idx]
    use = use[eligible_idx]

    # Population signal of each trial, as in compute_stpr:
    # sum over B neurons of (activity - that neuron's mean in the trial)
    mean_rates = B.mean(axis=2)                             # (T, n_B)
    denominator = mean_rates.sum(axis=1)                    # (T,)
    centered = B.sum(axis=1) - denominator[:, None]         # (T, n_bins)

    # numerator[i, n, j] = sum_t A[i, n, t] * centered[j, t]
    numerator = np.einsum("int,jt->inj", A, centered)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = numerator / (spikes[:, :, None] * denominator[None, None, :])
    values = np.where(use[:, :, None], values, np.nan)

    S = np.nanmedian(values, axis=1)                        # (T, T)
    return S, eligible_idx, use.sum(axis=1)


# ======================================================================
# 2. STEP 1: coupling vs. trial-pairing shuffle
# ======================================================================

def coupling_vs_chance(S, n_shuffles=1000, seed=493):
    """
    Trial-pairing shuffle test on a score matrix from pair_score_matrix.

    Reproduces notebook 6 (non-pooled cell): same derangement procedure,
    same random-number sequence for a given seed, one-sided p-value.

    Returns dict: observed, null (n_shuffles,), p_value, n_trials,
                  per_trial (real scores).
    """
    n = S.shape[0]
    if n < 2:
        raise ValueError("Fewer than two eligible trials.")

    per_trial = np.diag(S).copy()
    observed = float(np.median(per_trial))

    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    null = np.empty(n_shuffles)
    for s in range(n_shuffles):
        while True:
            permutation = rng.permutation(n)
            if np.all(permutation != indices):
                break
        null[s] = np.median(S[indices, permutation])

    p_value = (1 + np.count_nonzero(null >= observed)) / (n_shuffles + 1)
    return {"observed": observed, "null": null, "p_value": p_value,
            "n_trials": n, "per_trial": per_trial}


# ======================================================================
# 3. Run everything for all layer combinations
# ======================================================================

def _layer_mask(neuron_metadata, layer, layer_col="depth"):
    if layer is None or str(layer).lower() == "all":
        return np.ones(len(neuron_metadata), dtype=bool)
    labels = neuron_metadata[layer_col].astype(str).str.strip().str.lower()
    return labels.eq(str(layer).strip().lower()).to_numpy()


def benjamini_hochberg(p_values):
    """False-discovery-rate correction (q-values). NaN entries are ignored."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q_ok = np.empty(m)
    q_ok[order] = np.minimum(ranked, 1.0)
    q[ok] = q_ok
    return q


def layers_with_enough_neurons(data, area, min_neurons=20, layer_col="depth"):
    """Layers of `area` with at least `min_neurons` neurons (largest first)."""
    counts = (data["neuron_metadata"][area][layer_col]
              .astype(str).str.strip().value_counts())
    unknown = {"", "nan", "none", "unknown", "unassigned", "<na>"}
    return [layer for layer, n in counts.items()
            if n >= min_neurons and layer.lower() not in unknown]


def make_comparisons(area_A, area_B, layers_A, layers_B,
                     both_directions=True, include_whole_area=True):
    """List of (reference area, reference layer, population area, population layer)."""
    jobs = []
    if include_whole_area:
        jobs.append((area_A, "all", area_B, "all"))
        if both_directions:
            jobs.append((area_B, "all", area_A, "all"))
    for la in layers_A:
        for lb in layers_B:
            jobs.append((area_A, la, area_B, lb))
    if both_directions:
        for lb in layers_B:
            for la in layers_A:
                jobs.append((area_B, lb, area_A, la))
    return jobs


def run_layer_statistics(data, comparisons, n_shuffles_pairing=1000,
                         n_shuffles_labels=10000, min_spikes_per_trial=1,
                         min_valid_neurons_per_trial=1, seed=493,
                         layer_col="depth"):
    """
    STEP 1 and STEP 2 for every comparison.

    Args:
        data : output of preprocess_data() (areas as keys).
        comparisons : list from make_comparisons().
        n_shuffles_pairing : shuffles for step 1 (notebook 6 used 1000).
        n_shuffles_labels  : shuffles for step 2.

    Returns:
        summary : DataFrame, one row per comparison (both steps + q-values).
        details : dict {comparison: {"Hit": step-1 result, "Miss": ...,
                                     "hit_minus_miss": step-2 result}}
        per_trial : DataFrame of real per-trial scores (all comparisons).
    """
    rows, details, trial_tables = [], {}, []

    for ref_area, ref_layer, pop_area, pop_layer in comparisons:
        name = f"{ref_area} {ref_layer} → {pop_area} {pop_layer}"
        mask_ref = _layer_mask(data["neuron_metadata"][ref_area], ref_layer, layer_col)
        mask_pop = _layer_mask(data["neuron_metadata"][pop_area], pop_layer, layer_col)
        row = {"comparison": name,
               "reference": f"{ref_area} {ref_layer}",
               "population": f"{pop_area} {pop_layer}",
               "whole_area": ref_layer == "all" and pop_layer == "all",
               "n_ref_neurons": int(mask_ref.sum()),
               "n_pop_neurons": int(mask_pop.sum())}
        if not mask_ref.any() or not mask_pop.any():
            print(f"Skipping {name}: layer not found.")
            continue

        details[name] = {}
        for condition in ("Hit", "Miss"):
            A = np.asarray(data["tensors"][condition][ref_area])[:, mask_ref, :]
            B = np.asarray(data["tensors"][condition][pop_area])[:, mask_pop, :]
            S, idx, n_valid = pair_score_matrix(
                A, B, min_spikes_per_trial, min_valid_neurons_per_trial)
            row[f"n_{condition.lower()}"] = len(idx)
            row[f"n_{condition.lower()}_excluded"] = A.shape[0] - len(idx)
            try:
                res = coupling_vs_chance(S, n_shuffles=n_shuffles_pairing, seed=seed)
            except ValueError as error:
                print(f"{name} | {condition}: {error}")
                res = None
            details[name][condition] = res
            if res is not None:
                row[f"{condition}_observed"] = res["observed"]
                row[f"{condition}_null_mean"] = float(res["null"].mean())
                row[f"{condition}_p_vs_chance"] = res["p_value"]
                trial_numbers = (data["trial_metadata"][condition]["trial_number"]
                                 .to_numpy()[idx])
                trial_tables.append(pd.DataFrame({
                    "comparison": name, "condition": condition,
                    "trial_number": trial_numbers,
                    "median_coupling": res["per_trial"],
                    "n_valid_neurons": n_valid}))

        if details[name].get("Hit") and details[name].get("Miss"):
            hm = hit_miss_label_shuffle_test(
                details[name]["Hit"]["per_trial"],
                details[name]["Miss"]["per_trial"],
                n_shuffles=n_shuffles_labels, statistic="median",
                alternative="two-sided", seed=seed)
            details[name]["hit_minus_miss"] = hm
            row["hit_minus_miss"] = hm["observed_diff"]
            row["p_hit_vs_miss"] = hm["p_value"]
        rows.append(row)

        print(f"{name:<22} Hit p={row.get('Hit_p_vs_chance', np.nan):.4f}  "
              f"Miss p={row.get('Miss_p_vs_chance', np.nan):.4f}  "
              f"Hit−Miss={row.get('hit_minus_miss', np.nan):+.4f} "
              f"(p={row.get('p_hit_vs_miss', np.nan):.4f})")

    summary = pd.DataFrame(rows)
    # q-values in two separate families:
    #   - whole-area tests (ALM all ↔ wM2 all, 2 directions)
    #   - layer-pair tests (8 combinations)
    for col in ("Hit_p_vs_chance", "Miss_p_vs_chance", "p_hit_vs_miss"):
        if col in summary:
            q = np.full(len(summary), np.nan)
            for is_whole in (True, False):
                rows_in_family = (summary["whole_area"] == is_whole).to_numpy()
                if rows_in_family.any():
                    q[rows_in_family] = benjamini_hochberg(
                        summary.loc[rows_in_family, col])
            summary[col.replace("p_", "q_") if col.startswith("p_")
                    else col.replace("_p_", "_q_")] = q
        # Copy the q-values into `details` so the plots can use them
    for _, row in summary.iterrows():
        d = details[row["comparison"]]
        for condition in ("Hit", "Miss"):
            if d.get(condition) is not None:
                d[condition]["q_value"] = row.get(f"{condition}_q_vs_chance", np.nan)
        if "hit_minus_miss" in d:
            d["hit_minus_miss"]["q_value"] = row.get("q_hit_vs_miss", np.nan)
    
    per_trial = (pd.concat(trial_tables, ignore_index=True)
                 if trial_tables else pd.DataFrame())
    return summary, details, per_trial


# ======================================================================
# 4. Plots
# ======================================================================
def _sig(res):
    """q-value if available (layer rows), otherwise p (whole-area rows)."""
    q = res.get("q_value", np.nan)
    return q if np.isfinite(q) else res["p_value"]


def plot_step1_grid(details, bins=35):
    """Rows = comparisons; columns = Hit, Miss. Grey null, red observed."""
    names = [n for n in details if details[n].get("Hit") or details[n].get("Miss")]
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 2.6 * len(names)),
                             squeeze=False)
    for r, name in enumerate(names):
        for c, condition in enumerate(("Hit", "Miss")):
            ax = axes[r, c]
            res = details[name].get(condition)
            if res is None:
                ax.set_visible(False)
                continue
            edges = np.histogram_bin_edges(
                np.r_[res["null"], res["observed"]], bins=bins)
            ax.hist(res["null"], bins=edges, color="lightgray", edgecolor="white")
            ax.axvline(res["observed"], color="crimson", linewidth=2)
            ax.set_title(f"{name} | {condition} ({res['n_trials']} trials)\n"
                         f"observed = {res['observed']:.4f} | p = {res['p_value']:.4f} | q = {res.get('q_value', np.nan):.4f}",
                         fontsize=9)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Median of per-trial coupling (lag-0 stPR)")
    fig.supylabel("Number of trial-pairing shuffles")
    fig.tight_layout()
    return fig


def plot_step1_overview(details):
    """
    One line per comparison: red dot = observed, grey bar = 95 % of the
    trial-pairing null. Dots to the right of their bar = coupling above chance.
    """
    names = list(details)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(names) + 1.8),
                             sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, condition in zip(axes, ("Hit", "Miss")):
        for yi, name in zip(y, names):
            res = details[name].get(condition)
            if res is None:
                continue
            lo, hi = np.percentile(res["null"], [2.5, 97.5])
            ax.plot([lo, hi], [yi, yi], color="lightgray", linewidth=6,
                    solid_capstyle="butt")
            ax.plot(res["observed"], yi, "o",
                    color="crimson" if _sig(res) < 0.05 else "black")
        ax.set_title(f"{condition}: observed vs. shuffled-pairing null (95 %)")
        ax.set_xlabel("Median per-trial coupling")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9)
    fig.text(0.01, 0.005, "red dot = q < 0.05 (BH-corrected)",
             fontsize=8, color="gray")
    fig.tight_layout()
    return fig


def plot_step2_overview(details):
    """One line per comparison: dot = observed Hit−Miss, bar = 95 % label-shuffle null."""
    names = [n for n in details if "hit_minus_miss" in details[n]]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(names) + 1.8))
    y = np.arange(len(names))[::-1]
    for yi, name in zip(y, names):
        res = details[name]["hit_minus_miss"]
        lo, hi = np.percentile(res["null_diff"], [2.5, 97.5])
        ax.plot([lo, hi], [yi, yi], color="lightgray", linewidth=6,
                solid_capstyle="butt")
        ax.plot(res["observed_diff"], yi, "o",
                color="crimson" if _sig(res) < 0.05 else "black")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Hit − Miss (median per-trial coupling)")
    ax.set_title("Hit − Miss vs. label-shuffle null (95 %)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, "rred dot = q < 0.05 (BH-corrected)",
             fontsize=8, color="gray")
    fig.tight_layout()
    return fig


def plot_step2_grid(details, n_cols=3, bins=40):
    """Small Hit−Miss null plot for every comparison."""
    names = [n for n in details if "hit_minus_miss" in details[n]]
    n_rows = int(np.ceil(len(names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.4 * n_rows),
                             squeeze=False)
    for ax, name in zip(axes.flat, names):
        r = details[name]["hit_minus_miss"]
        ax.hist(r["null_diff"], bins=bins, color="lightgray", edgecolor="white")
        ax.axvline(r["observed_diff"], color="crimson", linewidth=2)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{name}\nΔ = {r['observed_diff']:+.4f} | p = {r['p_value']:.4f} | q = {r.get('q_value', np.nan):.4f}")
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.supxlabel("Hit − Miss (median per-trial coupling)")
    fig.supylabel("Number of label shuffles")
    fig.tight_layout()
    return fig


# ======================================================================
# 5. Sanity check
# ======================================================================

def check_against_compute_stpr(tensor_A, tensor_B, bin_size_ms=10, n_pairs=20,
                               seed=0):
    """
    Recompute some (i, j) scores with compute_stpr (the slow, original way)
    and compare with pair_score_matrix. Returns the largest difference.
    """
    from analysis_functions import compute_stpr, extract_coupling_strength

    S, idx, _ = pair_score_matrix(tensor_A, tensor_B)
    A = np.asarray(tensor_A)[idx]
    B = np.asarray(tensor_B)[idx]
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_pairs):
        i, j = rng.integers(len(idx), size=2)
        values = []
        for neuron in np.flatnonzero(A[i].sum(axis=1) >= 1):
            lags, profile = compute_stpr(A[i, neuron], B[j], max_lag_ms=0,
                                         bin_size_ms=bin_size_ms)
            values.append(extract_coupling_strength(lags, profile))
        worst = max(worst, abs(np.median(values) - S[i, j]))
    return worst
