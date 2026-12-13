"""Do different GA runs pass through the same STN locations?

Per representation and k (centers as in stn_clusters): how many runs visit each node, the overlap of every pair of
runs (Jaccard index of their visited locations and of their transitions) against a null model that keeps each run's
number of locations, the convergence of the runs over the generations, and the agreement with the permutation space.
Used by notebooks/stn_overlap.ipynb.
"""
import numpy as np
from scipy.stats import spearmanr

from .stn_clusters import best_vs_size_matched, build_stn, collapsed_sequences, location_entries, stn_config

OVERLAP_KS = stn_config['overlap_config']['ks']
NULL_DRAWS = stn_config['overlap_config']['null_draws']
NULL_SEED = stn_config['overlap_config']['null_seed']


def transition_sets(labels, run_id, k):
    """(runs, k*k) bool matrix: the transitions u -> v (index u*k + v) of each run's collapsed location sequence."""
    seqs = collapsed_sequences(labels, run_id)
    T = np.zeros((len(seqs), k * k), dtype=bool)
    for r, s in enumerate(seqs):
        T[r, s[:-1] * k + s[1:]] = True
    return T


def pair_jaccard(A):
    """Jaccard index of the rows of a bool matrix for every pair of rows i < j (1 for two empty rows)."""
    A = A.astype(float)
    inter = A @ A.T
    size = A.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    J = np.divide(inter, union, out=np.ones_like(inter), where=union > 0)
    return J[np.triu_indices(len(A), 1)]


def null_pairs(sets, weights, draws=NULL_DRAWS, seed=NULL_SEED):
    """Pair Jaccard indices under the null model, one row per draw: every run gets as many distinct items as it has,
    drawn with probability proportional to weights without replacement within the run (Gumbel top-k, the same
    distribution as drawing one item after another)."""
    rng = np.random.default_rng(seed)
    sizes = sets.sum(axis=1)
    with np.errstate(divide="ignore"):
        log_w = np.log(weights / weights.sum())
    out = []
    for _ in range(draws):
        keys = log_w + rng.gumbel(size=sets.shape)
        rank = np.argsort(np.argsort(-keys, axis=1), axis=1)
        out.append(pair_jaccard(rank < sizes[:, None]))
    return np.array(out)


def overlap_stats(labels, run_id, fitness, k, draws=NULL_DRAWS):
    """Statistics of one labeling (rows grouped by run, ordered by generation, repeated elites dropped).

    a) runs per node: nodes visited by >= 50% and >= 90% of the runs, share of all visits in the 3 largest nodes;
    b) pair overlap: Jaccard of the visited locations and of the transitions, mean, median and quartiles;
    c) null model (null_pairs, weights = visits per node / transitions per edge of the STN): mean Jaccard and the
       excess (obs - null) / (1 - null);
    f) elites per cell, share of the k nodes with < 5 visits, n_end / k; plus best-strength against size-matched
       locations (best_vs_size_matched).
    Also returns arrays for the agreement and the figures: the per-node run shares and, for locations and
    transitions, the pair Jaccards, the sets of every run and the null-model weights.
    """
    G = build_stn(labels, run_id, fitness)
    visits = np.zeros(k)
    for v, c in G.nodes(data="visits"):
        visits[v] = c
    transitions = np.zeros(k * k)
    for u, v, w in G.edges(data="weight"):
        transitions[u * k + v] = w
    V = location_entries(labels, run_id, include_start=True, size=k)[0]
    T = transition_sets(labels, run_id, k)
    run_share = V.mean(axis=0)
    out = {"nodes >=50% runs": int((run_share >= 0.5).sum()), "nodes >=90% runs": int((run_share >= 0.9).sum()),
           "top3 visit share": float(np.sort(visits)[::-1][:3].sum() / visits.sum())}
    arrays = {"run_share": run_share}
    for name, sets, weights in (("loc", V, visits), ("trans", T, transitions)):
        J = pair_jaccard(sets)
        null = null_pairs(sets, weights, draws).mean(axis=1)
        out.update({f"J {name} mean": float(J.mean()), f"J {name} median": float(np.median(J)),
                    f"J {name} q25": float(np.quantile(J, 0.25)), f"J {name} q75": float(np.quantile(J, 0.75)),
                    f"J {name} null": float(null.mean()),
                    f"J {name} excess": float((J.mean() - null.mean()) / (1 - null.mean()))})
        arrays.update({f"J {name}": J, f"sets {name}": sets, f"weights {name}": weights})
    size_matched = best_vs_size_matched(labels, run_id, fitness)
    out.update({"elites/cell": len(labels) / k, "rare nodes": float(np.mean(visits < 5)),
                "n_end/k": sum(e for _, e in G.nodes(data="end")) / k,
                "best_strength": size_matched["best_strength"], "size-matched ref": size_matched["ref_mean"]})
    return out, arrays


def convergence(labels, run_id, generation, k):
    """d) Per generation: probability that two different runs are in the same location, and the entropy of the
    distribution of the runs over the locations divided by log k. Rows: one per run and generation."""
    n_runs = len(np.unique(run_id))
    counts = np.zeros((generation.max() + 1, k))
    np.add.at(counts, (generation, labels), 1)
    p_same = (counts * (counts - 1)).sum(axis=1) / (n_runs * (n_runs - 1))
    p = counts / n_runs
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(p > 0, p * np.log(p), 0).sum(axis=1) / np.log(k)
    return p_same, entropy


def agreement(arrays, reference):
    """e) Agreement with the permutation space: Spearman correlation of the per-node run shares over the k nodes,
    and the difference of the mean pair Jaccard (locations, transitions)."""
    return {"run-share spearman": float(spearmanr(arrays["run_share"], reference["run_share"])[0]),
            "dJ loc": float(arrays["J loc"].mean() - reference["J loc"].mean()),
            "dJ trans": float(arrays["J trans"].mean() - reference["J trans"].mean())}
