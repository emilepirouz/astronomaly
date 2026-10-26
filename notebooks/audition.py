"""Benchmark harness for the active-learning loop.

One controlled experiment per configuration, with the catalogue's expert
scores standing in for the scientist:

    frozen BYOL features -> PCA-52 (computed once, cached) -> initial batch
    (--init) -> scorer (--scorer) + EI loop to --n-labels -> recall@100

Everything else is held identical, so a difference between two configurations
isolates the mechanism under test. Stochastic inits are averaged over --seeds
runs (mean +/- std); pc1 is deterministic.

Example
  python audition.py --name furthest --init furthest_point --scorer gp --seeds 10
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

EVAL_LABEL_COLUMN = "evaluation_subset_author_ML_score"
SNAPSHOT_BUDGETS = tuple(range(10, 301, 10))


# ---------------------------------------------------------------- init strategies
def init_pc1(features, n, seed):
    return pca_based_initial_selection(features, n)  # deterministic; seed unused


def init_furthest_point(features, n, seed):
    return furthest_point_initial_selection(features, n, seed)


def init_random(features, n, seed):
    rng = np.random.default_rng(seed)
    anomalies = pd.DataFrame(0, index=features.index, columns=["score"])
    anomalies.iloc[rng.choice(len(features), size=n, replace=False)] = 5
    return anomalies.sort_values("score", ascending=False)


INITS = {
    "pc1": init_pc1,
    "furthest_point": init_furthest_point,
    "random": init_random,
}

SCORERS = {"gp": protege.GaussianProcess, "rf": protege.RandomForest}


# ---------------------------------------------------------------- acquisition loops
def run_al(
    features,
    labels,
    init_scores,
    scorer,
    output_dir,
    steps,
    initial_steps,
    n_labels,
    ei_tradeoff,
    snapshot_budgets,
):
    """Active learning with the given scorer class. Labels the initial batch,
    retrains, then repeatedly labels the top-acquisition batch until the label
    budget is spent. Returns the scores frame at each snapshot budget."""
    scores = init_scores.copy()
    scores["human_label"] = -1
    model = scorer(
        features, force_rerun=True, output_dir=output_dir, ei_tradeoff=ei_tradeoff
    )
    snapshots = {}

    scores.sort_values("score", ascending=False, inplace=True)
    inds = scores[scores.human_label == -1].index[:initial_steps]
    scores.loc[inds, "human_label"] = labels.loc[inds, "human_label"]
    out = model.run(model.combine_data_frames(features, scores))
    scores["trained_score"] = out["trained_score"]
    scores["acquisition"] = out["acquisition"]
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
        if n_labelled in snapshot_budgets:
            snapshots[n_labelled] = scores.copy()

    return snapshots


# ---------------------------------------------------------------- evaluation
def recall_at_100(scores, labels):
    """Fraction of the high-interest sources (scored 4 or 5) in the top 100."""
    y = labels["human_label"].to_numpy()
    top = np.argsort(-scores.reindex(labels.index).to_numpy(dtype=float))[:100]
    return float((y[top] >= 4).sum() / (y >= 4).sum())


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
    args = ap.parse_args()

    out_dir = os.path.join(args.base_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)

    catalogue = pd.read_csv(args.catalogue)
    eval_cat = catalogue[catalogue[EVAL_LABEL_COLUMN] != -1].set_index("objid")
    labels = pd.DataFrame(index=eval_cat.index)
    labels["human_label"] = eval_cat[EVAL_LABEL_COLUMN].astype(int)

    if args.features_parquet:
        features_pca = pd.read_parquet(args.features_parquet)
    else:
        cache = os.path.join(args.base_dir, f"features_pca_{args.n_components}.parquet")
        features_pca = load_pca_features(args.byol_parquet, args.n_components, cache)
    features_eval = features_pca.loc[labels.index]
    print(
        f"[{args.name}] init={args.init} scorer={args.scorer} seeds={args.seeds} "
        f"| eval sources={len(features_eval)}",
        flush=True,
    )

    snapshot_budgets = tuple(b for b in SNAPSHOT_BUDGETS if b <= args.n_labels)

    recall = {}
    final_scores = {}
    for seed in range(args.seeds):
        init_scores = INITS[args.init](features_eval, args.initial_steps, seed)
        snaps = run_al(
            features_eval,
            labels,
            init_scores,
            SCORERS[args.scorer],
            out_dir,
            args.steps,
            args.initial_steps,
            args.n_labels,
            args.ei_tradeoff,
            snapshot_budgets,
        )
        recall[seed] = {
            b: recall_at_100(s["trained_score"], labels) for b, s in snaps.items()
        }
        final_scores[f"seed{seed}"] = snaps[max(snaps)]["trained_score"]
        print(f"  seed {seed} done", flush=True)

    # rows seeds, columns budgets
    recall = pd.DataFrame(recall).T
    results = pd.DataFrame(
        {"recall@100_mean": recall.mean(), "recall@100_std": recall.std().fillna(0.0)}
    )
    results.index.name = "budget"

    out_csv = os.path.join(out_dir, f"{args.name}_metrics.csv")
    results.to_csv(out_csv)
    per_seed = recall.stack().rename_axis(["seed", "budget"]).rename("recall@100")
    per_seed.reset_index().to_csv(
        os.path.join(out_dir, f"{args.name}_per_seed.csv"), index=False
    )
    rankings = pd.DataFrame(final_scores)
    rankings.index.name = "objid"
    rankings.to_csv(os.path.join(out_dir, f"{args.name}_rankings.csv"))
    print(f"[{args.name}] wrote {out_csv}", flush=True)
    print(results.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
