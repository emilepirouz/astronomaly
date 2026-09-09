"""Benchmark harness for the active-learning loop.

One controlled experiment, run once per configuration. The pipeline is fixed:

    frozen BYOL features -> PCA-52 (computed once, cached) -> choose initial
    batch -> scorer + EI active-learning loop to N labels -> score per budget

The catalogue's expert scores stand in for the scientist. Only three things
vary across configs, passed on the command line:
  --init         pc1 | furthest_point | random   (how the first batch is chosen)
  --scorer       gp | rf                         (the regression model)
  --acquisition  ei | greedy | random            (how each next batch is chosen)

Everything else (features, PCA, evaluation) is held identical so that a
difference between two configs isolates the mechanism under test. Stochastic
inits are averaged over --seeds runs (mean +/- std); pc1 is deterministic.

Examples
  python audition.py --name protege_repro --init pc1            --seeds 1
  python audition.py --name furthest      --init furthest_point --seeds 5
  python audition.py --name random        --acquisition random  --seeds 5
"""

import argparse
import os

import numpy as np
import pandas as pd

from astronomaly.anomaly_detection import protege
from astronomaly.dimensionality_reduction import pca
from astronomaly.utils.utils import (
    furthest_point_initial_selection,
    pca_based_initial_selection,
)

import evaluate

SNAPSHOT_BUDGETS = (10, 20, 50, 100, 200, 300)


# ---------------------------------------------------------------- init strategies
def _mark(features: pd.DataFrame, selected) -> pd.DataFrame:
    """Astronomaly's initial-sample format: score 5 on the chosen rows, 0 else."""
    anomalies = pd.DataFrame(0, index=features.index, columns=["score"])
    anomalies.loc[selected] = 5
    return anomalies.sort_values("score", ascending=False)


def init_pc1(features, n, seed):
    return pca_based_initial_selection(features, n)  # deterministic; seed unused


def init_furthest_point(features, n, seed):
    return furthest_point_initial_selection(features, n, seed)


def init_random(features, n, seed):
    rng = np.random.default_rng(seed)
    sel = features.index[rng.choice(len(features), size=n, replace=False)]
    return _mark(features, sel)


INITS = {"pc1": init_pc1, "furthest_point": init_furthest_point, "random": init_random}

SCORERS = {"gp": protege.GaussianProcess, "rf": protege.RandomForest}


# ---------------------------------------------------------------- acquisition loops
def run_al(
    features,
    labels,
    init_scores,
    scorer,
    acquisition,
    output_dir,
    steps,
    initial_steps,
    n_labels,
    ei_tradeoff,
    snapshot_budgets,
):
    """Active learning with the given scorer class. Labels the initial batch,
    retrains, then repeatedly labels the top-acquisition batch until the label
    budget is spent. Returns (snapshots, churn) where churn is a list of
    (n_labelled, fraction of the top-100 ranking replaced since the previous
    refit)."""
    scores = init_scores.copy()
    scores["human_label"] = -1
    model = scorer(
        features, force_rerun=True, output_dir=output_dir,
        ei_tradeoff=ei_tradeoff, acquisition=acquisition,
    )
    snapshots = {}
    churn = []

    scores.sort_values("score", ascending=False, inplace=True)
    inds = scores[scores.human_label == -1].index[:initial_steps]
    scores.loc[inds, "human_label"] = labels.loc[inds, "human_label"]
    out = model.run(model.combine_data_frames(features, scores))
    scores["trained_score"] = out["trained_score"]
    scores["acquisition"] = out["acquisition"]
    prev_top = set(scores["trained_score"].nlargest(100).index)
    if initial_steps in snapshot_budgets:
        snapshots[initial_steps] = scores.copy()

    for i in range(initial_steps // steps, n_labels // steps):
        inds = (
            scores[scores.human_label == -1]
            .sort_values("acquisition", ascending=False)
            .index[:steps]
        )
        scores.loc[inds, "human_label"] = labels.loc[inds, "human_label"]
        out = model.run(model.combine_data_frames(features, scores))
        scores["trained_score"] = out["trained_score"]
        scores["acquisition"] = out["acquisition"]
        n_labelled = (i + 1) * steps
        top = set(scores["trained_score"].nlargest(100).index)
        churn.append((n_labelled, 1 - len(top & prev_top) / 100))
        prev_top = top
        if n_labelled in snapshot_budgets:
            snapshots[n_labelled] = scores.copy()

    return snapshots, churn


def run_random_ranking(features, seed, snapshot_budgets):
    """Lower bound: a uniform random ranking, no learning, so budget-independent."""
    rng = np.random.default_rng(seed)
    score = pd.Series(rng.random(len(features)), index=features.index)
    return {b: pd.DataFrame({"trained_score": score}) for b in snapshot_budgets}


# ---------------------------------------------------------------- evaluation
def metrics_for(scores, labels):
    df = pd.DataFrame(
        {
            evaluate.EVAL_LABEL_COLUMN: labels["human_label"],
            "s": scores.reindex(labels.index),
        }
    )
    return evaluate.evaluate(df, "s")


def load_pca_features(byol_parquet, n_components, cache_path):
    """PCA-52 is computed once and cached so every config shares identical features."""
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    features = pd.read_parquet(byol_parquet)
    assert features.shape[1] == 1280, "unexpected feature width — wrong parquet?"
    decomposer = pca.PCA_Decomposer(
        n_components=n_components,
        output_dir=os.path.dirname(cache_path),
        force_rerun=True,
        save_output=False,
    )
    features_pca = decomposer.run(features)
    features_pca.columns = [str(c) for c in features_pca.columns]
    features_pca.to_parquet(cache_path)
    return features_pca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", choices=list(INITS), default="furthest_point")
    ap.add_argument("--scorer", choices=list(SCORERS), default="gp")
    ap.add_argument("--acquisition", choices=["ei", "greedy", "random"], default="ei")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--byol-parquet",
        default="/idia/users/emilepirouz/astronomaly_output/mgcls_byol/BYOL_Features.parquet",
    )
    ap.add_argument(
        "--features-parquet",
        default=None,
        help="pre-reduced features (e.g. synthetic); skips BYOL load + PCA",
    )
    ap.add_argument("--catalogue", default="data/protege_catalogue.csv")
    ap.add_argument(
        "--base-dir",
        default=os.path.expanduser("~/workspace/astronomaly_output/ladder/"),
    )
    ap.add_argument("--n-components", type=int, default=52)
    ap.add_argument("--initial-steps", type=int, default=10)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--n-labels", type=int, default=200)
    ap.add_argument("--ei-tradeoff", type=float, default=3.0)
    ap.add_argument(
        "--subsample",
        type=float,
        default=1.0,
        help="fraction of the eval pool drawn per seed (<1 enables the "
        "consistency protocol; agreement computed by stability_eval.py)",
    )
    args = ap.parse_args()

    out_dir = os.path.join(args.base_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)

    catalogue = pd.read_csv(args.catalogue)
    eval_cat = catalogue[catalogue[evaluate.EVAL_LABEL_COLUMN] != -1].set_index("objid")
    labels = pd.DataFrame(index=eval_cat.index)
    labels["human_label"] = eval_cat[evaluate.EVAL_LABEL_COLUMN].astype(int)

    if args.features_parquet:
        features_pca = pd.read_parquet(args.features_parquet)
    else:
        cache = os.path.join(args.base_dir, f"features_pca_{args.n_components}.parquet")
        features_pca = load_pca_features(args.byol_parquet, args.n_components, cache)
    features_eval = features_pca.loc[labels.index]
    print(
        f"[{args.name}] init={args.init} scorer={args.scorer} "
        f"acq={args.acquisition} seeds={args.seeds} "
        f"| eval sources={len(features_eval)}",
        flush=True,
    )

    snapshot_budgets = tuple(b for b in SNAPSHOT_BUDGETS if b <= args.n_labels)

    # metrics[seed][budget] = {metric: value}
    per_seed = []
    churn_rows = []
    final_scores = {}
    for seed in range(args.seeds):
        if args.subsample < 1.0:
            rng = np.random.default_rng(10_000 + seed)
            pick = labels.index[
                rng.choice(
                    len(labels),
                    size=int(args.subsample * len(labels)),
                    replace=False,
                )
            ]
            pool_features, pool_labels = features_eval.loc[pick], labels.loc[pick]
        else:
            pool_features, pool_labels = features_eval, labels

        if args.acquisition == "random":
            snaps = run_random_ranking(pool_features, seed, snapshot_budgets)
        else:
            init_scores = INITS[args.init](pool_features, args.initial_steps, seed)
            snaps, churn = run_al(
                pool_features,
                pool_labels,
                init_scores,
                SCORERS[args.scorer],
                args.acquisition,
                out_dir,
                args.steps,
                args.initial_steps,
                args.n_labels,
                args.ei_tradeoff,
                snapshot_budgets,
            )
            churn_rows += [{"seed": seed, "budget": b, "churn": c} for b, c in churn]
        per_seed.append(
            {b: metrics_for(s["trained_score"], pool_labels) for b, s in snaps.items()}
        )
        final_scores[f"seed{seed}"] = snaps[max(snaps)]["trained_score"]
        print(f"  seed {seed} done", flush=True)

    # aggregate: mean +/- std over seeds, per budget
    budgets = sorted(per_seed[0])
    metric_names = list(per_seed[0][budgets[0]])
    rows = {}
    for b in budgets:
        row = {}
        for m in metric_names:
            vals = np.array([ps[b][m] for ps in per_seed], dtype=float)
            row[f"{m}_mean"] = vals.mean()
            row[f"{m}_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
        rows[b] = row
    results = pd.DataFrame(rows).T
    results.index.name = "budget"

    out_csv = os.path.join(out_dir, f"{args.name}_metrics.csv")
    results.to_csv(out_csv)
    if churn_rows:
        pd.DataFrame(churn_rows).to_csv(
            os.path.join(out_dir, f"{args.name}_churn.csv"), index=False
        )
    rankings = pd.DataFrame(final_scores)
    rankings.index.name = "objid"
    rankings.to_csv(os.path.join(out_dir, f"{args.name}_rankings.csv"))
    print(f"[{args.name}] wrote {out_csv}", flush=True)
    key = ["recall@200_mean", "recall@200_std", "Spearman rho_mean", "Spearman rho_std"]
    print(
        results[[c for c in key if c in results.columns]].round(4).to_string(),
        flush=True,
    )


if __name__ == "__main__":
    main()
