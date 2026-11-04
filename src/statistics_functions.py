# Maria
# María
"""
Step 4 of the pipeline: test whether ALM-wM2 coupling exists in Hit trials.

Idea
----
The observed coupling is computed with ALM and wM2 activity taken from the
SAME trial. To build the null distribution we shuffle which wM2 trial is paired
with which ALM trial. Inside each trial the spikes are untouched, so both areas
still contain the task-locked (evoked) response to the tone. Only the
trial-by-trial correspondence between the two areas is destroyed.

    observed : ALM trial k  <->  wM2 trial k
    shuffle  : ALM trial k  <->  wM2 trial perm[k]   (perm[k] != k)

If the coupling were only due to the shared evoked response, shuffled pairs
would couple as strongly as real pairs. Coupling above the null therefore
reflects coordination specific to each trial.

Why the coupling is pooled across trials
----------------------------------------
With ~4 Hz firing, a neuron emits ~3 spikes in an 800 ms window, so a
single-trial stPR is extremely noisy (and undefined if the neuron is silent).
Here the stPR of each neuron is accumulated over ALL trials of a condition:
the numerator (target spikes x population deviation) and the number of
target spikes are summed across trials and divided at the end. Lags never
cross trial boundaries. With one trial this reduces exactly to Camilla's
compute_stpr() in analysis_functions.py.

Inputs
------
The binned tensors returned by preprocess_data(), e.g.
    tensor_A = processed["spike_data"]["tensors"]["Hit"]["ALM"]   # (trials, n_A, T)
    tensor_B = processed["spike_data"]["tensors"]["Hit"]["wM2"]   # (trials, n_B, T)
Both must contain the same trials in the same order.
"""

import numpy as np
import matplotlib.pyplot as plt


# ======================================================================
# 1. Population signal of area B
# ======================================================================

def population_deviation(tensor_B, baseline="across_trials"):
    """
    Population activity of area B relative to its baseline, for each trial.

    P_k(t) = sum_j [ f_j,k(t) - mu_j ]

    Args:
        tensor_B : ndarray, shape (n_trials, n_B, n_bins)
            Binned spike counts of area B.
        baseline : {"across_trials", "within_trial"}
            How the mean rate mu_j of each B neuron is estimated.
            - "across_trials": one mean per neuron over all trials and bins
              (stable estimate, closer to Bimbard et al.).
            - "within_trial": a separate mean per neuron and trial (this is
              what compute_stpr() does when called on a single trial).
              Removes slow trial-to-trial rate changes (e.g. arousal, drift)
              before computing the coupling, so it is more conservative.

    Returns:
        P : ndarray, shape (n_trials, n_bins)
            Population deviation per trial.
        denominator : float
            sum_j mu_j over all trials (mean population spikes per bin),
            used to normalize the stPR.
    """
    tensor_B = np.asarray(tensor_B, dtype=np.float64)

    if tensor_B.ndim != 3:
        raise ValueError("tensor_B must have shape (trials, neurons, bins).")

    # Mean rate of each neuron over the whole condition (spikes per bin)
    mu_global = tensor_B.mean(axis=(0, 2))            # (n_B,)
    denominator = mu_global.sum()

    if denominator == 0:
        raise ValueError("Area B has no spikes in this condition.")

    if baseline == "across_trials":
        P = tensor_B.sum(axis=1) - denominator        # (n_trials, n_bins)
    elif baseline == "within_trial":
        mu_trial = tensor_B.mean(axis=2, keepdims=True)
        P = (tensor_B - mu_trial).sum(axis=1)
    else:
        raise ValueError("baseline must be 'across_trials' or 'within_trial'.")

    return P, denominator


# ======================================================================
# 2. Pooled coupling (observed or for one shuffle)
# ======================================================================

def _flatten_trials(tensor_A):
    """(trials, n_A, T) -> (n_A, trials*T) so a pooled sum is one matrix product."""
    tensor_A = np.asarray(tensor_A, dtype=np.float64)
    n_trials, n_A, n_bins = tensor_A.shape
    return tensor_A.transpose(1, 0, 2).reshape(n_A, n_trials * n_bins)


def pooled_coupling_strength(tensor_A, P, denominator, trial_order=None,
                             A_flat=None):
    """
    Coupling strength (stPR at zero lag) of every neuron in A, pooled over trials.

    c_i = sum_k sum_t f_i,k(t) * P_order[k](t)  /  ( N_i * sum_j mu_j )

    Args:
        tensor_A : ndarray, shape (n_trials, n_A, n_bins)
            Binned spike counts of area A (the neurons tested one by one).
        P : ndarray, shape (n_trials, n_bins)
            Population deviation of area B, from population_deviation().
        denominator : float
            sum_j mu_j of area B, from population_deviation().
        trial_order : array of int, optional
            Which B trial is paired with each A trial. None = real pairing.
            A permutation gives one shuffled sample.
        A_flat : ndarray, optional
            Pre-flattened tensor_A (from _flatten_trials) to avoid
            recomputing it in every shuffle.

    Returns:
        strength : ndarray, shape (n_A,)
            Coupling strength per A neuron (NaN if the neuron never spiked).
    """
    if A_flat is None:
        A_flat = _flatten_trials(tensor_A)

    P_used = P if trial_order is None else P[trial_order]

    numerator = A_flat @ P_used.reshape(-1)           # (n_A,)
    n_spikes = A_flat.sum(axis=1)                     # (n_A,)

    with np.errstate(invalid="ignore", divide="ignore"):
        strength = numerator / (n_spikes * denominator)

    strength[n_spikes == 0] = np.nan
    return strength


def pooled_stpr_profiles(tensor_A, P, denominator, max_lag_ms=100,
                         bin_size_ms=1, trial_order=None):
    """
    Full stPR profile (all lags) of every neuron in A, pooled over trials.

    Same convention as compute_stpr(): the population is taken at time t and
    the target spike at t + tau, i.e. the population is sampled at
    (spike time - lag). Positive lag = population active before the A neuron
    (the neuron follows). Lags never cross trial boundaries.

    Args:
        tensor_A, P, denominator, trial_order : see pooled_coupling_strength.
        max_lag_ms : int
            Maximum absolute lag.
        bin_size_ms : float
            Bin width in ms.

    Returns:
        lags_ms : ndarray, shape (n_lags,)
        stpr : ndarray, shape (n_A, n_lags)
    """
    A = np.asarray(tensor_A, dtype=np.float64)
    P_used = P if trial_order is None else P[trial_order]
    n_bins = A.shape[2]

    max_lag_bins = int(round(max_lag_ms / bin_size_ms))
    if max_lag_bins >= n_bins:
        raise ValueError("max_lag_ms must be shorter than the window.")

    lags_bins = np.arange(-max_lag_bins, max_lag_bins + 1)

    # Numerator for every lag at once: sum over trials of the
    # cross-correlation sum_t A(t) P(t - lag), computed with zero-padded FFTs
    # so that lags never wrap around the trial.
    n_fft = int(2 ** np.ceil(np.log2(2 * n_bins)))
    F_A = np.fft.rfft(A, n=n_fft, axis=2)                  # (K, n_A, F)
    F_P = np.fft.rfft(P_used, n=n_fft, axis=1)             # (K, F)
    cross = np.einsum("knf,kf->nf", F_A, np.conj(F_P))
    corr = np.fft.irfft(cross, n=n_fft, axis=1)            # (n_A, n_fft)
    numerator = corr[:, lags_bins % n_fft]                 # negative lags wrap to the end

    # Number of target spikes that have a valid population sample at each lag
    # lag >= 0: target bins [lag, T) ; lag < 0: target bins [0, T + lag)
    counts = A.sum(axis=0)                                 # (n_A, T)
    cum = np.concatenate(
        [np.zeros((counts.shape[0], 1)), np.cumsum(counts, axis=1)], axis=1
    )
    total = cum[:, -1][:, None]
    n_spikes = np.where(
        lags_bins >= 0,
        total - cum[:, np.clip(lags_bins, 0, None)],
        cum[:, n_bins + np.clip(lags_bins, None, 0)],
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        stpr = numerator / (n_spikes * denominator)
    stpr[n_spikes == 0] = np.nan

    return lags_bins * bin_size_ms, stpr


# ======================================================================
# 3. Trial shuffles
# ======================================================================

def random_derangement(n, rng):
    """
    Random permutation in which no trial keeps its own partner (perm[k] != k).

    A plain permutation leaves on average one trial correctly paired, which
    would leak a bit of real coupling into the null.
    """
    if n < 2:
        raise ValueError("At least 2 trials are needed to shuffle.")

    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


# ======================================================================
# 4. The test
# ======================================================================

def coupling_shuffle_test(tensor_A, tensor_B, n_shuffles=1000,
                          baseline="across_trials", min_spikes=10,
                          alternative="greater", seed=0):
    """
    Test whether coupling between area A neurons and area B population exceeds
    a trial-shuffled null distribution.

    Two levels are tested:
    - Population: median coupling across A neurons (the summary statistic of
      the pipeline) vs. the null distribution of that median.
    - Single neurons: each neuron's coupling vs. its own null distribution,
      with Benjamini-Hochberg correction across neurons.

    Args:
        tensor_A : ndarray, shape (n_trials, n_A, n_bins)
            Area whose neurons are tested individually (e.g. Hit ALM).
        tensor_B : ndarray, shape (n_trials, n_B, n_bins)
            Area used as population (e.g. Hit wM2). Same trials, same order.
        n_shuffles : int
            Number of shuffles in the null distribution.
        baseline : {"across_trials", "within_trial"}
            See population_deviation().
        min_spikes : int
            A neurons with fewer spikes in the window (all trials pooled)
            are excluded: their coupling estimate is too noisy.
        alternative : {"greater", "two-sided"}
            "greater" tests for coupling above chance (positive coupling).
        seed : int
            Random seed, for reproducibility.

    Returns:
        results : dict
            - "observed_median": median observed coupling across kept neurons
            - "null_median": (n_shuffles,) null distribution of the median
            - "p_value_median": p-value of the population test
            - "z_median": (observed - null mean) / null std
            - "observed": (n_kept,) observed coupling per kept neuron
            - "null": (n_shuffles, n_kept) null coupling per neuron
            - "p_value_neurons": (n_kept,) per-neuron p-values
            - "q_value_neurons": (n_kept,) BH-corrected p-values
            - "neuron_index": indices (in tensor_A) of the kept neurons
            - "n_spikes": spikes of each kept neuron
            - "settings": parameters used
    """
    tensor_A = np.asarray(tensor_A)
    tensor_B = np.asarray(tensor_B)

    if tensor_A.ndim != 3 or tensor_B.ndim != 3:
        raise ValueError("Tensors must have shape (trials, neurons, bins).")
    if tensor_A.shape[0] != tensor_B.shape[0]:
        raise ValueError("A and B must contain the same number of trials.")
    if tensor_A.shape[2] != tensor_B.shape[2]:
        raise ValueError("A and B must share the same time bins.")

    n_trials = tensor_A.shape[0]
    rng = np.random.default_rng(seed)

    # Keep neurons with enough spikes
    n_spikes_all = tensor_A.sum(axis=(0, 2))
    keep = np.flatnonzero(n_spikes_all >= min_spikes)
    if len(keep) == 0:
        raise ValueError("No A neuron reaches min_spikes.")

    A_kept = tensor_A[:, keep, :]
    A_flat = _flatten_trials(A_kept)

    P, denominator = population_deviation(tensor_B, baseline=baseline)

    # Observed coupling (real trial pairing)
    observed = pooled_coupling_strength(A_kept, P, denominator, A_flat=A_flat)
    observed_median = np.nanmedian(observed)

    # Null distribution
    null = np.empty((n_shuffles, len(keep)))
    for s in range(n_shuffles):
        perm = random_derangement(n_trials, rng)
        null[s] = pooled_coupling_strength(
            A_kept, P, denominator, trial_order=perm, A_flat=A_flat
        )
    null_median = np.nanmedian(null, axis=1)

    # Population-level test
    p_median = empirical_p_value(observed_median, null_median, alternative)
    z_median = (observed_median - null_median.mean()) / null_median.std(ddof=1)

    # Neuron-level tests
    p_neurons = np.array([
        empirical_p_value(observed[i], null[:, i], alternative)
        for i in range(len(keep))
    ])
    q_neurons = benjamini_hochberg(p_neurons)

    return {
        "observed_median": observed_median,
        "null_median": null_median,
        "p_value_median": p_median,
        "z_median": z_median,
        "observed": observed,
        "null": null,
        "p_value_neurons": p_neurons,
        "q_value_neurons": q_neurons,
        "neuron_index": keep,
        "n_spikes": n_spikes_all[keep],
        "settings": {
            "n_trials": n_trials,
            "n_shuffles": n_shuffles,
            "baseline": baseline,
            "min_spikes": min_spikes,
            "alternative": alternative,
            "seed": seed,
            "n_neurons_tested": len(keep),
            "n_neurons_excluded": tensor_A.shape[1] - len(keep),
        },
    }


# ======================================================================
# 5. Statistics helpers
# ======================================================================

def empirical_p_value(observed, null, alternative="greater"):
    """
    Permutation p-value with the +1 correction (never exactly 0).

    greater   : P(null >= observed)
    two-sided : P(|null - mean| >= |observed - mean|)
    """
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]

    if not np.isfinite(observed) or len(null) == 0:
        return np.nan

    if alternative == "greater":
        extreme = np.sum(null >= observed)
    elif alternative == "two-sided":
        center = null.mean()
        extreme = np.sum(np.abs(null - center) >= abs(observed - center))
    else:
        raise ValueError("alternative must be 'greater' or 'two-sided'.")

    return (extreme + 1) / (len(null) + 1)


def benjamini_hochberg(p_values):
    """False-discovery-rate correction across neurons (returns q-values)."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)

    finite = np.isfinite(p)
    p_f = p[finite]
    n = len(p_f)
    if n == 0:
        return q

    order = np.argsort(p_f)
    ranked = p_f[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]

    q_f = np.empty(n)
    q_f[order] = np.minimum(ranked, 1.0)
    q[finite] = q_f
    return q


def summarize_shuffle_test(results, label="", alpha=0.05):
    """Print a short summary of coupling_shuffle_test() results."""
    s = results["settings"]
    q = results["q_value_neurons"]
    n_sig = int(np.sum(q < alpha))

    print(f"=== Shuffle test {label} ===")
    print(f"Trials: {s['n_trials']} | Shuffles: {s['n_shuffles']} | "
          f"Baseline: {s['baseline']}")
    print(f"Neurons tested: {s['n_neurons_tested']} "
          f"(excluded < {s['min_spikes']} spikes: {s['n_neurons_excluded']})")
    print(f"Observed median coupling: {results['observed_median']:.4f}")
    print(f"Null median coupling:     {np.mean(results['null_median']):.4f} "
          f"± {np.std(results['null_median'], ddof=1):.4f}")
    print(f"z = {results['z_median']:.2f} | "
          f"p = {results['p_value_median']:.4f}")
    print(f"Neurons with significant coupling (BH q < {alpha}): "
          f"{n_sig} / {len(q)}")


# ======================================================================
# 6. Plots
# ======================================================================

def plot_null_distribution(results, label="", bins=40, ax=None):
    """Histogram of the null median coupling with the observed value marked."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    ax.hist(results["null_median"], bins=bins, color="lightgray",
            edgecolor="gray", label="Shuffled trials (null)")
    ax.axvline(results["observed_median"], color="crimson", linewidth=2,
               label=f"Observed (p = {results['p_value_median']:.3f})")

    ax.set_xlabel("Median coupling strength (stPR at lag 0)")
    ax.set_ylabel("Number of shuffles")
    ax.set_title(f"Observed vs. trial-shuffled coupling {label}".strip())
    ax.legend()
    plt.tight_layout()
    return ax


def plot_neuron_coupling_vs_null(results, label="", alpha=0.05, ax=None):
    """
    Observed coupling of each neuron against the 2.5-97.5 % range of its own
    null distribution. Significant neurons (BH q < alpha) are highlighted.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))

    obs = results["observed"]
    order = np.argsort(obs)
    lo, hi = np.nanpercentile(results["null"], [2.5, 97.5], axis=0)
    x = np.arange(len(obs))
    sig = results["q_value_neurons"] < alpha

    ax.fill_between(x, lo[order], hi[order], color="lightgray",
                    label="Null 2.5–97.5 %")
    ax.scatter(x[~sig[order]], obs[order][~sig[order]], s=12,
               color="gray", label="Not significant")
    ax.scatter(x[sig[order]], obs[order][sig[order]], s=14,
               color="crimson", label=f"Significant (q < {alpha})")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    ax.set_xlabel("Neurons (sorted by observed coupling)")
    ax.set_ylabel("Coupling strength")
    ax.set_title(f"Per-neuron coupling vs. null {label}".strip())
    ax.legend(fontsize=8)
    plt.tight_layout()
    return ax


def null_profile_band(tensor_A, tensor_B, n_shuffles=100, max_lag_ms=100,
                      bin_size_ms=1, baseline="across_trials",
                      min_spikes=10, seed=0):
    """
    Median stPR profile across neurons, observed and for shuffled pairings.

    Slower than coupling_shuffle_test (computes every lag), so use fewer
    shuffles (~100). Useful for a figure: if the observed profile only
    exceeds the null band near lag 0, the coupling is fast and trial-specific.

    Returns:
        lags_ms : (n_lags,)
        observed_profile : (n_lags,) median across kept neurons
        null_profiles : (n_shuffles, n_lags)
    """
    tensor_A = np.asarray(tensor_A)
    keep = np.flatnonzero(tensor_A.sum(axis=(0, 2)) >= min_spikes)
    A_kept = tensor_A[:, keep, :]

    P, denominator = population_deviation(tensor_B, baseline=baseline)
    rng = np.random.default_rng(seed)

    lags_ms, stpr = pooled_stpr_profiles(
        A_kept, P, denominator, max_lag_ms, bin_size_ms
    )
    observed_profile = np.nanmedian(stpr, axis=0)

    null_profiles = np.empty((n_shuffles, len(lags_ms)))
    for s in range(n_shuffles):
        perm = random_derangement(A_kept.shape[0], rng)
        _, stpr_s = pooled_stpr_profiles(
            A_kept, P, denominator, max_lag_ms, bin_size_ms, trial_order=perm
        )
        null_profiles[s] = np.nanmedian(stpr_s, axis=0)

    return lags_ms, observed_profile, null_profiles


def plot_profile_vs_null(lags_ms, observed_profile, null_profiles,
                         label="", ax=None):
    """Plot the observed median stPR profile over the shuffled 95 % band."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    lo, hi = np.percentile(null_profiles, [2.5, 97.5], axis=0)
    ax.fill_between(lags_ms, lo, hi, color="lightgray",
                    label="Shuffled 2.5–97.5 %")
    ax.plot(lags_ms, observed_profile, color="crimson", label="Observed")
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)

    ax.set_xlabel("Lag (ms)  [positive = population leads]")
    ax.set_ylabel("Median stPR")
    ax.set_title(f"stPR profile vs. trial-shuffled null {label}".strip())
    ax.legend()
    plt.tight_layout()
    return ax