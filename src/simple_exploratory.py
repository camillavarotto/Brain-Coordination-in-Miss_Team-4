"""Small single-session exploratory ranking for the BIO-493 coupling project.

Place in src/ next to coupling_pipeline.py. The coupling calculation is delegated
unchanged to coupling_pipeline._evaluate; this module only chooses comparisons
and presents the results. Private pipeline helpers are reused intentionally.
"""
from itertools import permutations, product
from pathlib import Path
import pandas as pd

import coupling_pipeline as cp

MODES = ("regions", "ALM_wM2", "wS1_wS2")


def explore_session(project_dir, session, *, mode="regions", top=10,
                    pooled=False, bin_size_ms=5, window_start=0.2,
                    window_end=1.0, min_trials=10, min_neurons=15,
                    min_spikes_pooled=10, min_spikes_per_trial=1,
                    min_valid_neurons_per_trial=1, regions=None):
    """Compute and rank cross-region Hit/Miss coupling differences in ONE session.

    mode='regions'  : all ordered region pairs (or only named `regions`).
    mode='ALM_wM2'  : both ordered directions, every eligible layer pair.
    mode='wS1_wS2' : both ordered directions, every eligible layer pair.
    Delta retains its sign; ranking is by descending absolute delta.
    Per-trial -1 counts are medians per eligible reference neuron, not trial counts.
    No mouse-consistency criterion or inferential significance is implied.

    Returns (ranking, audit) as two pandas DataFrames. Only `ranking` is printed.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not isinstance(top, int) or top < 1:
        raise ValueError("top must be a positive integer")
    cp._validate(pooled=pooled, bin_size_ms=bin_size_ms,
                 window_start=window_start, window_end=window_end,
                 min_trials=min_trials, min_neurons=min_neurons,
                 min_spikes_pooled=min_spikes_pooled,
                 min_spikes_per_trial=min_spikes_per_trial,
                 min_valid_neurons_per_trial=min_valid_neurons_per_trial)

    root = Path(project_dir).expanduser().resolve()
    filename = Path(str(session)).name
    path = root / "data" / (filename if filename.endswith(".nwb") else filename + ".nwb")
    if not path.is_file():
        raise FileNotFoundError(f"NWB session not found: {path}")

    with cp._quiet_reader():
        info = cp._inventory(path)
    info["session"] = path.stem
    if info["invalid_trial_flags"]:
        raise ValueError("Unknown Go trial flags in this session")
    if min(info["n_hit"], info["n_miss"]) < min_trials:
        raise ValueError(f"Only {info['n_hit']} Hits and {info['n_miss']} Misses; min_trials={min_trials}")

    available = {r for r, n in info["regions"].items() if n >= min_neurons}
    if mode == "regions":
        if regions is None:
            selected = sorted(available)
        else:
            selected = [r for r in dict.fromkeys(regions) if r in available]
        jobs = [(a, b, None, None) for a, b in permutations(selected, 2)]
    else:
        pair = ("ALM", "wM2") if mode == "ALM_wM2" else ("wS1", "wS2")
        selected = [a for a in pair if a in available]
        jobs = []  # populated from actual recorded layers after preprocessing

    if len(selected) < 2:
        raise ValueError(f"Not enough eligible regions for {mode}. Available: {sorted(available)}")

    from extract_data_functions import preprocess_data
    with cp._quiet_reader():
        data = preprocess_data(str(path.parent), path.stem, areas=selected,
                               trial_type=1, window_start=window_start,
                               window_end=window_end, bin_size_ms=bin_size_ms)
    for condition in cp.CONDITIONS:
        if len(data["trial_metadata"][condition]) != info[f"n_{condition.lower()}"]:
            raise ValueError(f"Trial counts disagree for {condition}")

    if mode != "regions":
        layers = {a: cp._known_layers(data["neuron_metadata"][a], min_neurons)
                  for a in selected}
        for a, b in permutations(selected, 2):
            jobs.extend((a, b, la, lb) for la, lb in product(layers[a], layers[b]))

    evaluation = dict(pooled=pooled, min_trials=min_trials,
                      min_neurons=min_neurons, min_spikes_pooled=min_spikes_pooled,
                      min_spikes_per_trial=min_spikes_per_trial,
                      min_valid_neurons_per_trial=min_valid_neurons_per_trial)
    rows, problems = [], []
    for a, b, la, lb in jobs:
        tag = f"{a} [{la or 'all'}] → {b} [{lb or 'all'}]"
        try:
            pair = cp._select_loaded(data, info, reference=a, population=b,
                reference_layer=la, population_layer=lb,
                window_start=window_start, window_end=window_end,
                bin_size_ms=bin_size_ms)
            details, result = cp._evaluate(pair, **evaluation)
            if result["comparison_status"] != "included":
                problems.append({"Comparison": tag, "Reason": result["reason"]})
                continue
            # Per-trial diagnostic: a reference neuron counts as "-1" if
            # its median eligible trial-level raw coupling equals -1.
            minus_one = {}
            if not pooled:
                eligible = details.loc[details["eligible"]].copy()
                for condition in cp.CONDITIONS:
                    neuron_medians = (eligible.loc[eligible["condition"].eq(condition)]
                                      .groupby("neuron_id")["coupling_raw"].median())
                    n_at_minus_one = int(neuron_medians.eq(-1).sum())
                    minus_one[condition] = f"{n_at_minus_one}/{int(result['n_reference'])}"
            else:
                # Pooled corrected scores are not directly comparable to
                # per-trial raw medians; leave this diagnostic undefined.
                minus_one = {"Hit": "n/a", "Miss": "n/a"}

            rows.append({
                "Comparison": tag,
                "Hits": int(result["n_hit"]),
                "Misses": int(result["n_miss"]),
                "N ref": int(result["n_reference"]),
                "N target": int(result["n_population"]),
                "Hit −1": minus_one["Hit"],
                "Miss −1": minus_one["Miss"],
                "Δ Hit−Miss": float(result["delta_Hit_minus_Miss"]),
            })
        except Exception as e:
            problems.append({"Comparison": tag, "Reason": f"{type(e).__name__}: {e}"})

    columns = ["Comparison", "Hits", "Misses", "N ref", "N target", "Hit −1", "Miss −1", "Δ Hit−Miss", "|Δ|"]
    ranking = pd.DataFrame(rows)
    if ranking.empty:
        ranking = pd.DataFrame(columns=columns)
    else:
        ranking["|Δ|"] = ranking["Δ Hit−Miss"].abs()
        ranking = (ranking.sort_values("|Δ|", ascending=False, kind="stable")
                   .head(top).reset_index(drop=True)[columns])
    audit = pd.DataFrame(problems, columns=["Comparison", "Reason"])
    print(f"Session: {path.stem} | mode: {mode} | "
          f"valid comparisons: {len(rows)}/{len(jobs)} | showing top {len(ranking)}")
    if audit.shape[0]:
        print(f"Excluded/failed comparisons: {len(audit)} (see returned audit table)")
    return ranking, audit
