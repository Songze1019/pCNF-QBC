"""Permutation/translation/O(3)-invariant RMSD threshold test, with no bond graph.

The fast path supplies a valid alignment. Failure is established by exhaustive
assignment search with conservative geometric lower bounds, not by a local
alignment failure. Both proper rotations and reflections are allowed.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def orthogonal_fit(a, b):
    u, _, vt = np.linalg.svd(a.T @ b)
    rotation = u @ vt  # O(3): deliberately no determinant correction.
    residual = a @ rotation - b
    return float(np.sum(residual * residual)), rotation


def matching_rmsd(reference, candidate, threshold=.075):
    """Return a witnessed RMSD <= threshold, or None if none exists.

    All atoms must have the same species (this campaign is Pt13). A returned
    value proves a match but is not necessarily the global minimum RMSD.
    """
    a = np.asarray(reference, dtype=float)
    b = np.asarray(candidate, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError('Expected two equal (N,3) arrays')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or threshold <= 0:
        raise ValueError('Finite coordinates and a positive threshold required')
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    n = len(a)
    limit = n * threshold**2
    slack = 1.e-10  # Only loosen pruning; final acceptance is <= threshold.
    da = np.linalg.norm(a[:, None] - a[None, :], axis=2)
    db = np.linalg.norm(b[:, None] - b[None, :], axis=2)
    ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    radial_cost = (ra[:, None] - rb[None, :])**2
    ii, jj = linear_sum_assignment(radial_cost)
    if radial_cost[ii, jj].sum() > limit + slack:
        return None
    upper = np.triu_indices(n, 1)
    pair_error = np.sort(da[upper]) - np.sort(db[upper])
    # Sum of squared pair-distance errors <= N * sum of squared atom errors.
    if pair_error @ pair_error > n * limit + slack:
        return None
    sorted_a, sorted_b = np.sort(da, axis=1), np.sort(db, axis=1)
    fingerprints = np.sum((sorted_a[:, None] - sorted_b[None, :])**2, axis=2)
    _, permutation = linear_sum_assignment(fingerprints)
    seen = set()
    for _ in range(20):
        key = tuple(permutation)
        if key in seen:
            break
        seen.add(key)
        error, rotation = orthogonal_fit(a, b[permutation])
        if error <= limit:
            return float(np.sqrt(error / n))
        costs = np.sum((a[:, None, :] @ rotation - b[None, :, :])**2, axis=2)
        _, permutation = linear_sum_assignment(costs)

    # Necessary single-atom/domain and pair-distance constraints. If total
    # residual SSE < limit, every |distance difference| < sqrt(2*limit).
    pair_bound = np.sqrt(2 * limit + slack)
    possible = ((radial_cost <= limit + slack)
                & (np.max(np.abs(sorted_a[:, None] - sorted_b[None, :]), axis=2) <= pair_bound))
    if np.any(~possible.any(axis=1)) or np.any(~possible.any(axis=0)):
        return None

    def search(remaining, assigned_a, assigned_b, radial_error, distance_error):
        if not remaining:
            error, _ = orthogonal_fit(a[assigned_a], b[assigned_b])
            return float(np.sqrt(error / n)) if error <= limit else None
        best = None
        for i in remaining:
            domain = []
            for j in np.flatnonzero(possible[i]):
                if j in assigned_b or radial_error + radial_cost[i, j] > limit + slack:
                    continue
                differences = da[i, assigned_a] - db[j, assigned_b]
                extra = float(differences @ differences)
                if (np.any(np.abs(differences) > pair_bound)
                        or distance_error + extra > n * limit + slack):
                    continue
                domain.append((float(fingerprints[i, j]), int(j), extra))
            if not domain:
                return None
            if best is None or len(domain) < len(best[1]):
                best = (i, domain)
        i, domain = best
        rest = [k for k in remaining if k != i]
        for _, j, extra in sorted(domain):
            ai, bj = assigned_a + [i], assigned_b + [j]
            # With full-cloud centroids fixed, the best orthogonal fit of any
            # assigned subset is a lower bound on the full-cloud residual SSE.
            error, _ = orthogonal_fit(a[ai], b[bj])
            if error > limit + slack:
                continue
            result = search(rest, ai, bj, radial_error + radial_cost[i, j], distance_error + extra)
            if result is not None:
                return result
        return None

    return search(list(range(n)), [], [], 0., 0.)
