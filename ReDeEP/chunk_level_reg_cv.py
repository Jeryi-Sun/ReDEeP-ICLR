"""Held-out evaluation of the chunk-level ReDeEP score.

chunk_level_reg.py ranks the copying heads and knowledge layers by their AUC on
the same chunks it then scores. This script repeats the evaluation with the
ranking and the min-max scaling fitted on training folds only: 5-fold
cross-validation grouped by response, repeated over several seeds, with the
published (i, j, alpha, m) kept fixed. Response scores are the mean chunk score,
as in chunk_level_reg.py, pooled out of fold.

Usage (from this directory, like chunk_level_reg.py):
    python chunk_level_reg_cv.py --model_name llama2-7b --dataset ragtruth [--seeds 20]
"""
import argparse
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

cli = argparse.ArgumentParser()
cli.add_argument("--model_name", default="llama2-7b")
cli.add_argument("--dataset", default="ragtruth")
cli.add_argument("--seeds", type=int, default=20)
cli.add_argument("--folds", type=int, default=5)
opts = cli.parse_args()

# chunk_level_reg parses its own arguments at import time.
sys.argv = [sys.argv[0], "--model_name", opts.model_name, "--dataset", opts.dataset]
from chunk_level_reg import construct_dataframe, calculate_auc_pcc  # noqa: E402

DATA = {"llama2-7b": "./log/test_llama2_7B/llama2_7B_response_chunk.json"}
PARAMS = {("llama2-7b", "ragtruth"): (3, 4, 0.6, 1)}  # same values as chunk_level_reg.py
NUMBER = 32


def score(df, train, top_ext, top_par, alpha, m):
    """m * minmax(sum of top layers) - alpha * minmax(sum of top heads); scaling fitted on train rows."""
    es = df[top_ext].sum(axis=1).to_numpy()
    ps = df[top_par].sum(axis=1).to_numpy()
    emin, emax = es[train].min(), es[train].max()
    pmin, pmax = ps[train].min(), ps[train].max()
    return m * (ps - pmin) / (pmax - pmin) - alpha * (es - emin) / (emax - emin)


def main():
    if opts.model_name not in DATA or (opts.model_name, opts.dataset) not in PARAMS:
        sys.exit("per-chunk scores are released only for llama2-7b / ragtruth")
    i, j, alpha, m = PARAMS[(opts.model_name, opts.dataset)]
    df, ext_map, par_map = construct_dataframe(DATA[opts.model_name], NUMBER)
    resp = df["identifier"].str.extract(r"response_(\d+)")[0].astype(int).to_numpy()
    lab = df["hallucination_label"].to_numpy()
    ids = np.unique(resp)

    pooled = []
    for seed in range(opts.seeds):
        perm = np.random.default_rng(seed).permutation(ids)
        oof = {}
        for f in range(opts.folds):
            test = np.isin(resp, perm[f::opts.folds])
            train = ~test
            auc_ext, _, auc_par, _ = calculate_auc_pcc(df[train].reset_index(drop=True), ext_map, par_map, NUMBER)
            top_ext = [c for _, c in sorted(auc_ext, reverse=True)[:i]]
            top_par = [c for _, c in sorted(auc_par, reverse=True)[:j]]
            s = score(df, train, top_ext, top_par, alpha, m)
            for r in np.unique(resp[test]):
                oof[r] = s[resp == r].mean()
        rid = np.array(sorted(oof))
        y = np.array([lab[resp == r].max() for r in rid])
        pooled.append(roc_auc_score(y, np.array([oof[r] for r in rid])))

    print({"heldout_auc_mean": float(np.mean(pooled)),
           "heldout_auc_min": float(np.min(pooled)),
           "heldout_auc_max": float(np.max(pooled)),
           "seeds": opts.seeds, "folds": opts.folds})


if __name__ == "__main__":
    main()
