"""
Step 5 of the pipeline: compare ALM-wM2 coupling between Hit and Miss trials.

Idea
----
1. For every trial, compute ONE coupling score with the real (same-trial)
   pairing of ALM and wM2. This is exactly the non-pooled score of
   notebook 6 (cell 2): for each ALM neuron that fires in the trial, the
   lag-0 stPR against the wM2 population of the same trial
   (compute_stpr from analysis_functions.py), then the median across
   ALM neurons.

2. Observed statistic:
       difference = median(Hit trial scores) - median(Miss trial scores)

3. Null distribution: randomly swap the Hit/Miss LABELS between trials
   (keeping the number of Hit and Miss trials fixed) and recompute the
   difference. Each trial keeps its own coupling score; only its label
   changes. If Hit and Miss had the same coupling, the labels would be
   interchangeable and the observed difference would look like the
   shuffled ones.

Because the group sizes are kept fixed in every shuffle, the null
distribution already includes the extra noise caused by having few Miss
trials (unequal trial counts).

This is different from the test of step 4 (notebook 6), where the
TRIAL PAIRING between ALM and wM2 was shuffled to test "coupling vs
chance" within one condition.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analysis_functions import compute_stpr, extract_coupling_strength


# ======================================================================
# 1. One coupling score per trial (same as notebook 6, cell 2)
# ======================================================================

def per_trial_coupling(tensor_A, tensor_B, bin_size_ms=10,
                       min_spikes_per_trial=1,
                       min_valid_neurons_per_trial=1):
    """
    Coupling score of every trial, using the real same-trial pairing.

    Args:
        tensor_A : ndarray, shape (n_trials, n_A, n_bins)
            Reference area (e.g. ALM); its neurons are analysed one by one.
        tensor_B : ndarray, shape (n_trials, n_B, n_bins)
            Population area (e.g. wM2). Same trials, same order.
        bin_size_ms : float
            Bin width in ms (must match the tensors).
        min_spikes_per_trial : int
            An A neuron is used in a trial only if it has at least this
            many spikes in that trial.
        min_valid_neurons_per_trial : int
            A trial gets a score only if at least this many A neurons give
            a finite coupling value.

    Returns:
        scores : ndarray, shape (n_trials,)
            Median lag-0 stPR across A neurons for each trial
            (NaN = trial not eligible).
        n_valid_neurons : ndarray of int, shape (n_trials,)
            Number of A neurons that contributed to each score.
    """
    A = np.asarray(tensor_A)
    B = np.asarray(tensor_B)

    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("Tensors must have shape (trials, neurons, bins).")
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[2]:
        raise ValueError("A and B must have the same trials and time bins.")

    n_trials = A.shape[0]
    scores = np.full(n_trials, np.nan)
    n_valid = np.zeros(n_trials, dtype=int)

    enough_spikes = A.sum(axis=2) >= min_spikes_per_trial      # (trials, n_A)
    population_active = B.any(axis=(1, 2))                       # (trials,)

    for k in range(n_trials):
        if not population_active[k]:
            continue

        values = []
        for neuron in np.flatnonzero(enough_spikes[k]):
            lags, profile = compute_stpr(
                target_activity=A[k, neuron],
                population_activity=B[k],
                max_lag_ms=0,
                bin_size_ms=bin_size_ms,
                plot_stpr=False,
                plot_activity=False,
            )
            value = extract_coupling_strength(lags, profile)
            if np.isfinite(value):
                values.append(value)

        n_valid[k] = len(values)
        if len(values) >= min_valid_neurons_per_trial:
            scores[k] = float(np.median(values))

    return scores, n_valid


def per_trial_table(pair, bin_size_ms=10, min_spikes_per_trial=1,
                    min_valid_neurons_per_trial=1):
    """
    Per-trial coupling scores for Hit and Miss of a pair from load_pair().

    Returns:
        table : pandas.DataFrame with one row per trial:
            condition, trial_number, score, n_valid_neurons, eligible
    """
    parts = []
    for condition in ("Hit", "Miss"):
        A = pair["tensors"][condition]["reference"]
        B = pair["tensors"][condition]["population"]
        scores, n_valid = per_trial_coupling(
            A, B, bin_size_ms=bin_size_ms,
            min_spikes_per_trial=min_spikes_per_trial,
            min_valid_neurons_per_trial=min_valid_neurons_per_trial,
        )
        parts.append(pd.DataFrame({
            "condition": condition,
            "trial_number": pair["trial_metadata"][condition]["trial_number"].to_numpy(),
            "score": scores,
            "n_valid_neurons": n_valid,
            "eligible": np.isfinite(scores),
        }))
    return pd.concat(parts, ignore_index=True)


# ======================================================================
# 2. Hit - Miss label-shuffle test
# ======================================================================

def hit_miss_label_shuffle_test(scores_hit, scores_miss, n_shuffles=10000,
                                statistic="median",
                                alternative="two-sided", seed=493):
    """
    Permutation test of the Hit - Miss difference in coupling.

    Args:
        scores_hit, scores_miss : array-like
            One coupling score per trial (NaN values are dropped).
        n_shuffles : int
            Number of label shuffles.
        statistic : {"median", "mean"}
            How trials are summarized within each condition.
        alternative : {"two-sided", "greater", "less"}
            "two-sided": is there ANY difference between Hit and Miss?
            "greater"  : is Hit coupling larger than Miss?
            "less"     : is Hit coupling smaller than Miss?
        seed : int
            Random seed, for reproducibility.

    Returns:
        dict with
            observed_diff  : Hit summary - Miss summary
            null_diff      : (n_shuffles,) differences with shuffled labels
            p_value        : permutation p-value (+1 correction)
            hit_value, miss_value : summary of each condition
            n_hit, n_miss  : number of trials used
            settings       : parameters used
    """
    hit = np.asarray(scores_hit, dtype=float)
    miss = np.asarray(scores_miss, dtype=float)
    hit = hit[np.isfinite(hit)]
    miss = miss[np.isfinite(miss)]

    if len(hit) < 2 or len(miss) < 2:
        raise ValueError("Need at least two valid trials in Hit and in Miss.")

    if statistic == "median":
        summarize = np.median
    elif statistic == "mean":
        summarize = np.mean
    else:
        raise ValueError("statistic must be 'median' or 'mean'.")

    hit_value = float(summarize(hit))
    miss_value = float(summarize(miss))
    observed = hit_value - miss_value

    # Pool all trials; in every shuffle the first n_hit get the "Hit" label
    all_scores = np.concatenate([hit, miss])
    n_hit = len(hit)
    rng = np.random.default_rng(seed)

    null = np.empty(n_shuffles)
    for s in range(n_shuffles):
        shuffled = rng.permutation(all_scores)
        null[s] = summarize(shuffled[:n_hit]) - summarize(shuffled[n_hit:])

    if alternative == "two-sided":
        extreme = np.sum(np.abs(null) >= abs(observed))
    elif alternative == "greater":
        extreme = np.sum(null >= observed)
    elif alternative == "less":
        extreme = np.sum(null <= observed)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'.")

    p_value = (extreme + 1) / (n_shuffles + 1)

    return {
        "observed_diff": observed,
        "null_diff": null,
        "p_value": p_value,
        "hit_value": hit_value,
        "miss_value": miss_value,
        "n_hit": n_hit,
        "n_miss": len(miss),
        "settings": {
            "n_shuffles": n_shuffles,
            "statistic": statistic,
            "alternative": alternative,
            "seed": seed,
        },
    }


def summarize_hit_miss_test(result, label=""):
    """Print a short summary of hit_miss_label_shuffle_test()."""
    s = result["settings"]
    print(f"=== Hit - Miss label-shuffle test {label} ===".replace("  ", " "))
    print(f"Trials: {result['n_hit']} Hit | {result['n_miss']} Miss | "
          f"Shuffles: {s['n_shuffles']} | Statistic: {s['statistic']}")
    print(f"Hit  {s['statistic']} coupling: {result['hit_value']:.4f}")
    print(f"Miss {s['statistic']} coupling: {result['miss_value']:.4f}")
    print(f"Observed Hit - Miss:   {result['observed_diff']:.4f}")
    print(f"Null Hit - Miss:       {np.mean(result['null_diff']):.4f} "
          f"± {np.std(result['null_diff'], ddof=1):.4f}")
    print(f"p ({s['alternative']}) = {result['p_value']:.4f}")


# ======================================================================
# 3. Plot
# ======================================================================

def plot_hit_miss_null(result, title=None, bins=40, ax=None):
    """Grey histogram = shuffled-label differences; red line = observed."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    ax.hist(result["null_diff"], bins=bins, color="lightgray",
            edgecolor="white",
            label=f"Shuffled Hit/Miss labels (n={len(result['null_diff']):,})")
    ax.axvline(result["observed_diff"], color="crimson", linewidth=2,
               label=f"Observed Hit − Miss = {result['observed_diff']:.4f}")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")

    if title is None:
        title = "Hit − Miss coupling vs. label-shuffled null"
    ax.set_title(
        f"{title}\n{result['n_hit']} Hit, {result['n_miss']} Miss trials | "
        f"p ({result['settings']['alternative']}) = {result['p_value']:.4f}"
    )
    ax.set_xlabel(f"Difference of {result['settings']['statistic']} "
                  f"per-trial coupling (Hit − Miss)")
    ax.set_ylabel("Number of shuffles")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return ax


# ======================================================================
# 4. Extension: Hit - Miss for every layer combination (notebook 7)
# ======================================================================

def _layer_mask(neuron_metadata, layer, layer_col="depth"):
    labels = neuron_metadata[layer_col].astype(str).str.strip().str.lower()
    return labels.eq(str(layer).strip().lower()).to_numpy()


def _bh(p_values):
    """Benjamini-Hochberg q-values (false-discovery-rate correction)."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    n = ok.sum()
    if n == 0:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q_ok = np.empty(n)
    q_ok[order] = np.minimum(ranked, 1.0)
    q[ok] = q_ok
    return q


def hit_miss_layer_pairs(data, area_A="ALM", area_B="wM2",
                         layers_A=("6a", "5"), layers_B=("6a", "5", "2/3"),
                         both_directions=True, bin_size_ms=10,
                         min_spikes_per_trial=1,
                         min_valid_neurons_per_trial=1,
                         n_shuffles=10000, statistic="median",
                         alternative="two-sided", seed=493,
                         layer_col="depth"):
    """
    Hit - Miss label-shuffle test for every layer combination.

    Args:
        data : dict
            Output of preprocess_data() (as in notebook 7): must contain
            data["tensors"][condition][area] and data["neuron_metadata"][area].
        area_A, area_B : str
            The two areas.
        layers_A, layers_B : sequence of str
            Layers to combine (e.g. only layers with >= 20 neurons).
        both_directions : bool
            If True, test A-layer -> B-layer AND B-layer -> A-layer
            (reference neurons from one area, population from the other),
            like notebook 7 does.
        Other arguments: see per_trial_coupling and
        hit_miss_label_shuffle_test.

    Returns:
        summary : pandas.DataFrame, one row per combination, with the Hit
            and Miss values, the difference, p-value and BH q-value
            (corrected for the number of combinations tested).
        results : dict  {comparison name: test result dict}
        per_trial : pandas.DataFrame, per-trial scores of all combinations
    """
    jobs = [(area_A, la, area_B, lb) for la in layers_A for lb in layers_B]
    if both_directions:
        jobs += [(area_B, lb, area_A, la) for la in layers_A for lb in layers_B]

    rows, results, trial_tables = [], {}, []

    for ref_area, ref_layer, pop_area, pop_layer in jobs:
        name = f"{ref_area} {ref_layer} → {pop_area} {pop_layer}"
        mask_ref = _layer_mask(data["neuron_metadata"][ref_area], ref_layer, layer_col)
        mask_pop = _layer_mask(data["neuron_metadata"][pop_area], pop_layer, layer_col)
        if not mask_ref.any() or not mask_pop.any():
            print(f"Skipping {name}: layer not found.")
            continue

        scores = {}
        for condition in ("Hit", "Miss"):
            A = np.asarray(data["tensors"][condition][ref_area])[:, mask_ref, :]
            B = np.asarray(data["tensors"][condition][pop_area])[:, mask_pop, :]
            s, n_valid = per_trial_coupling(
                A, B, bin_size_ms=bin_size_ms,
                min_spikes_per_trial=min_spikes_per_trial,
                min_valid_neurons_per_trial=min_valid_neurons_per_trial,
            )
            scores[condition] = s
            trial_tables.append(pd.DataFrame({
                "comparison": name, "condition": condition,
                "trial_number": data["trial_metadata"][condition]["trial_number"].to_numpy(),
                "score": s, "n_valid_neurons": n_valid,
            }))

        try:
            result = hit_miss_label_shuffle_test(
                scores["Hit"], scores["Miss"], n_shuffles=n_shuffles,
                statistic=statistic, alternative=alternative, seed=seed,
            )
        except ValueError as error:
            print(f"Skipping {name}: {error}")
            continue

        results[name] = result
        rows.append({
            "comparison": name,
            "reference": f"{ref_area} {ref_layer}",
            "population": f"{pop_area} {pop_layer}",
            "n_ref_neurons": int(mask_ref.sum()),
            "n_pop_neurons": int(mask_pop.sum()),
            "n_hit": result["n_hit"], "n_miss": result["n_miss"],
            "hit_value": result["hit_value"],
            "miss_value": result["miss_value"],
            "hit_minus_miss": result["observed_diff"],
            "p_value": result["p_value"],
        })
        print(f"{name}: Hit−Miss = {result['observed_diff']:+.4f}, "
              f"p = {result['p_value']:.4f}")

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["q_value_BH"] = _bh(summary["p_value"])
    per_trial = (pd.concat(trial_tables, ignore_index=True)
                 if trial_tables else pd.DataFrame())
    return summary, results, per_trial


def plot_hit_miss_grid(results, n_cols=3, bins=40):
    """One small Hit - Miss null plot per layer combination."""
    names = list(results)
    if not names:
        print("Nothing to plot.")
        return None
    n_rows = int(np.ceil(len(names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.6 * n_cols, 3.6 * n_rows),
                             squeeze=False)
    for ax, name in zip(axes.flat, names):
        r = results[name]
        ax.hist(r["null_diff"], bins=bins, color="lightgray", edgecolor="white")
        ax.axvline(r["observed_diff"], color="crimson", linewidth=2)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{name}\nΔ = {r['observed_diff']:+.3f} | "
                     f"p = {r['p_value']:.3f}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.supxlabel("Hit − Miss (median per-trial coupling)")
    fig.supylabel("Number of shuffles")
    fig.tight_layout()
    return fig
