"""
trsv_gen.py — GRG-like DAG generator + level-set utilities for the block
triangular solve  y = (I - A)^{-1} x.

The matrix the triangular solve runs on is the GRG *adjacency* A (nodes x
nodes, one nonzero per inheritance edge), NOT the genotype matrix G that the
SpMV kernel in cerebras/ uses. For the simulated 200k-cohort chr21 of the
Mikado paper this is 6,088,637 nodes / 91,467,812 edges (vs 5.28 B nnz in G).

Synthetic generator (`generate_grg_dag`): builds a *multi-tree* DAG, i.e. at
most one directed path between any two nodes, exactly like a GRG. That matters
numerically: for a multi-tree T = (I-A)^{-1} is binary, so y_i is a plain sum
of x over the nodes reachable from i and stays bounded. A generic random DAG
would have path counts that explode exponentially with the number of levels
and overflow f32.

Construction:
  * level 0: `n_leaves` sample nodes.
  * a hierarchy tree: level k clusters the level-(k-1) hierarchy nodes into
    groups (branching b1 at level 1, b above). Every hierarchy node has
    exactly one tree parent and height exactly k.
  * `n_mut` "mutation" nodes: each picks an anchor hierarchy node v and takes
    as children an antichain under v (a random subset of v's children, plus
    optionally a random subset of the children of the dropped children).
    Antichains of a tree have pairwise-disjoint reach sets, so the multi-tree
    property is preserved. Mutation nodes have no parents.
  * nodes are relabelled level-major (reverse topological / level-set order),
    shuffled within a level, so A is strictly lower triangular with
    A[i, j] = 1  <=>  edge i -> j  (i parent, higher level).

Level utilities (`heights_from_adjacency`, `level_order`) handle a real
adjacency matrix given in any order.
"""
import numpy as np
import scipy.sparse as sp


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _ragged_arange(counts):
    """[0..c0-1, 0..c1-1, ...] for an int array of counts."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.cumsum(counts) - counts
    return np.arange(total, dtype=np.int64) - np.repeat(starts, counts)


def _lognormal_int(rng, n, mean, sigma, lo=1):
    """Heavy-tailed positive integers with roughly the given mean."""
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    mu = np.log(max(mean, 1e-9)) - 0.5 * sigma * sigma
    v = rng.lognormal(mu, sigma, n)
    return np.maximum(lo, np.rint(v)).astype(np.int64)


# ----------------------------------------------------------------------------
# synthetic GRG-like multi-tree DAG
# ----------------------------------------------------------------------------
def generate_grg_dag(n_leaves, n_levels, n_mut, b1=28.0, b=1.5, rho=0.9,
                     sigma=0.8, seed=0, mut_level_bias=2.0, max_depth=3, shuffle=True):
    """Return (A_csr, cutoffs, info).

    n_leaves : number of height-0 sample nodes.
    n_levels : number of height levels H+1 (the tree is grown until it has a
               single root or this many levels, whichever comes first).
    n_mut    : number of parentless "mutation" nodes to add.
    b1, b    : branching factor of the hierarchy at level 1 / above.
    rho      : prob. a mutation node keeps a given child of its anchor.
    sigma    : prob. a dropped child is expanded into its own children
               (recursively, up to `max_depth` tree levels below the anchor).
    mut_level_bias : anchor weight ~ (#hierarchy nodes at that level)^(bias-1);
               1.0 = uniform over hierarchy nodes, 2.0 = proportional to level size
               (concentrates mutation nodes at the wide low levels, like a GRG).
    """
    rng = np.random.default_rng(seed)
    n_leaves = int(n_leaves)
    assert n_leaves >= 1 and n_levels >= 2

    # --- hierarchy tree, temporary ids: leaves 0..n_leaves-1, then level by level
    lvl_nodes = [np.arange(n_leaves, dtype=np.int64)]   # temp ids per level
    e_src = []   # parent temp id
    e_dst = []   # child temp id
    next_id = n_leaves
    for k in range(1, n_levels):
        prev = lvl_nodes[k - 1]
        n_prev = len(prev)
        if n_prev <= 1:
            break
        bk = b1 if k == 1 else b
        n_k = max(1, int(round(n_prev / bk)))
        n_k = min(n_k, n_prev)          # never more clusters than members
        ids = np.arange(next_id, next_id + n_k, dtype=np.int64)
        next_id += n_k
        perm = rng.permutation(n_prev)
        # first n_k members seed one cluster each (no empty cluster -> exact height)
        cluster = np.empty(n_prev, dtype=np.int64)
        cluster[perm[:n_k]] = np.arange(n_k)
        cluster[perm[n_k:]] = rng.integers(0, n_k, n_prev - n_k)
        e_src.append(ids[cluster])
        e_dst.append(prev)
        lvl_nodes.append(ids)
    L_tree = len(lvl_nodes)             # levels actually built
    n_hier = next_id
    tmp_level = np.empty(n_hier, dtype=np.int64)
    for k, ids in enumerate(lvl_nodes):
        tmp_level[ids] = k

    # tree children as CSR over hierarchy nodes
    if e_src:
        par = np.concatenate(e_src)
        chd = np.concatenate(e_dst)
    else:
        par = np.zeros(0, dtype=np.int64)
        chd = np.zeros(0, dtype=np.int64)
    order = np.argsort(par, kind="stable")
    par_s, chd_s = par[order], chd[order]
    child_ptr = np.zeros(n_hier + 1, dtype=np.int64)
    np.add.at(child_ptr, par_s + 1, 1)
    child_ptr = np.cumsum(child_ptr)
    child_idx = chd_s

    # --- mutation nodes: antichain children under a random anchor
    n_mut = int(n_mut)
    internal = np.arange(n_leaves, n_hier, dtype=np.int64)   # anchors: level >= 1
    if n_mut > 0 and len(internal) > 0:
        lvl_sizes = np.array([len(x) for x in lvl_nodes], dtype=np.float64)
        w = lvl_sizes[tmp_level[internal]] ** (mut_level_bias - 1.0)
        w /= w.sum()
        anchor = rng.choice(internal, size=n_mut, p=w)
        deg = child_ptr[anchor + 1] - child_ptr[anchor]
        m_rep = np.repeat(np.arange(n_mut, dtype=np.int64), deg)
        c1 = child_idx[np.repeat(child_ptr[anchor], deg) + _ragged_arange(deg)]
        keep = rng.random(len(c1)) < rho
        # force at least one depth-1 child per mutation node (keeps height exact)
        first = np.cumsum(deg) - deg
        none_kept = ~np.bincount(m_rep, weights=keep, minlength=n_mut).astype(bool)
        keep[first] |= none_kept[m_rep[first]]
        mut_ids = n_hier + np.arange(n_mut, dtype=np.int64)
        mp_parts = [mut_ids[m_rep[keep]]]
        mc_parts = [c1[keep]]
        # dropped internal children are expanded into their own children with
        # prob sigma, recursively: the kept set stays an antichain of the tree
        fr_c = c1[~keep]
        fr_m = m_rep[~keep]
        for _depth in range(1, max_depth):
            sel = (fr_c >= n_leaves) & (rng.random(len(fr_c)) < sigma)
            if not sel.any():
                break
            ac, am = fr_c[sel], fr_m[sel]
            d2 = child_ptr[ac + 1] - child_ptr[ac]
            g = child_idx[np.repeat(child_ptr[ac], d2) + _ragged_arange(d2)]
            g_m = np.repeat(am, d2)
            k2 = rng.random(len(g)) < rho
            mp_parts.append(mut_ids[g_m[k2]])
            mc_parts.append(g[k2])
            fr_c, fr_m = g[~k2], g_m[~k2]
        mp = np.concatenate(mp_parts)
        mc = np.concatenate(mc_parts)
        # height(m) = 1 + max level of children = level(anchor) (depth-1 child kept)
        mut_level = tmp_level[anchor]
        e_src.append(mp)
        e_dst.append(mc)
        tmp_level = np.concatenate([tmp_level, mut_level])
        n_total = n_hier + n_mut
    else:
        n_total = n_hier

    src = np.concatenate(e_src) if e_src else np.zeros(0, dtype=np.int64)
    dst = np.concatenate(e_dst) if e_dst else np.zeros(0, dtype=np.int64)

    # --- relabel level-major (level-set order), shuffled within level
    L = int(tmp_level.max()) + 1
    if shuffle:
        key = tmp_level * np.int64(n_total) + rng.permutation(n_total)
    else:
        key = tmp_level * np.int64(n_total) + np.arange(n_total)
    order = np.argsort(key, kind="stable")       # new id -> tmp id
    new_id = np.empty(n_total, dtype=np.int64)
    new_id[order] = np.arange(n_total)
    level_sorted = tmp_level[order]
    cutoffs = np.searchsorted(level_sorted, np.arange(L + 1), side="left").astype(np.int64)

    I = new_id[src]
    J = new_id[dst]
    assert (I > J).all(), "edges must go from higher to lower level"
    A = sp.csr_matrix((np.ones(len(I), dtype=np.float32), (I, J)),
                      shape=(n_total, n_total))
    A.sum_duplicates()
    A.data[:] = 1.0
    info = dict(K=n_total, nnz=int(A.nnz), n_leaves=n_leaves, n_hier=n_hier - n_leaves,
                n_mut=n_mut, levels=L, level_sizes=np.diff(cutoffs).tolist(),
                tree_levels=L_tree)
    return A, cutoffs, info


def preset_sizes(name):
    """Named problem sizes for the test scripts (K ~ nodes, nnz ~ edges)."""
    presets = {
        # name: (n_leaves, n_levels, n_mut, b1)   -> approx K / nnz (~12-13 edges/node)
        "tiny":   (2_000,   8,  10_000, 28.0),     # ~12k nodes / ~150k edges
        "small":  (20_000, 12, 100_000, 28.0),     # ~122k / ~1.5M
        "medium": (100_000, 20, 900_000, 28.0),    # ~1M  / ~13M
        "large":  (200_000, 26, 2_800_000, 28.0),  # ~3M  / ~40M
        # ~ chr21 of the simulated 200k cohort: 6.09M nodes, 91.5M edges
        "chr21":  (400_000, 31, 5_600_000, 32.0),
    }
    return presets[name]


# ----------------------------------------------------------------------------
# level-set ordering of a real adjacency matrix
# ----------------------------------------------------------------------------
def heights_from_adjacency(A):
    """Height (longest path to a leaf) of every node of a DAG given as a
    sparse adjacency with A[i, j] = 1 for edge i -> j. Vectorised Kahn
    layering on the reversed graph: O(nnz) numpy, one round per level."""
    A = sp.csr_matrix(A)
    K = A.shape[0]
    At = A.T.tocsr()                      # At[j, i] = 1 : parents of j
    remaining = np.diff(A.indptr).astype(np.int64)   # unresolved children
    height = np.full(K, -1, dtype=np.int64)
    frontier = np.flatnonzero(remaining == 0)
    h = 0
    while len(frontier):
        height[frontier] = h
        # parents of frontier nodes lose one unresolved child each
        sub = At[frontier]
        if sub.nnz:
            dec = np.bincount(sub.indices, minlength=K)
            remaining -= dec
            cand = np.flatnonzero(dec)
            frontier = cand[remaining[cand] == 0]
        else:
            frontier = np.zeros(0, dtype=np.int64)
        h += 1
    assert (height >= 0).all(), "graph has a cycle"
    return height


def level_order(A, heights=None):
    """Permute A into level-set order. Returns (A_perm, cutoffs, perm) with
    A_perm = A[perm][:, perm] strictly lower triangular and
    cutoffs[k]..cutoffs[k+1] the nodes of height k. perm[new] = old."""
    A = sp.csr_matrix(A)
    if heights is None:
        heights = heights_from_adjacency(A)
    perm = np.argsort(heights, kind="stable")
    hs = heights[perm]
    L = int(hs.max()) + 1
    cutoffs = np.searchsorted(hs, np.arange(L + 1), side="left").astype(np.int64)
    A_perm = A[perm][:, perm].tocsr()
    A_perm.data[:] = 1.0
    coo = A_perm.tocoo()
    assert (coo.row > coo.col).all(), "not strictly lower triangular after reorder"
    return A_perm, cutoffs, perm


def load_adjacency(path, cutoffs_path=None):
    """Load an adjacency matrix (.npz scipy sparse). If `cutoffs_path` is
    given it must be a .npy of level cutoffs matching the file's ordering;
    otherwise heights are computed and the matrix reordered."""
    A = sp.load_npz(path).tocsr()
    A.data[:] = 1.0
    if cutoffs_path is not None:
        cut = np.load(cutoffs_path).astype(np.int64)
        coo = A.tocoo()
        assert (coo.row > coo.col).all(), "file matrix is not strictly lower triangular"
        return A, cut, None
    return level_order(A)


# ----------------------------------------------------------------------------
# reference solve
# ----------------------------------------------------------------------------
def reference_solve(A, cutoffs, x):
    """y = (I - A)^{-1} x by level-blocked forward substitution (float64)."""
    A = sp.csr_matrix(A)
    y = np.asarray(x, dtype=np.float64).copy()
    L = len(cutoffs) - 1
    for k in range(1, L):
        a, b_ = int(cutoffs[k]), int(cutoffs[k + 1])
        if b_ > a:
            y[a:b_] += A[a:b_, :] @ y
    return y


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser(description="generate a GRG-like DAG and print stats")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None, help="save A as .npz and cutoffs as .npy (prefix)")
    args = ap.parse_args()
    n_leaves, n_levels, n_mut, b1 = preset_sizes(args.preset)
    t0 = time.perf_counter()
    A, cut, info = generate_grg_dag(n_leaves, n_levels, n_mut, b1=b1, seed=args.seed)
    print(f"generated in {time.perf_counter()-t0:.1f}s: K={info['K']:,} nnz={info['nnz']:,} "
          f"levels={info['levels']} leaves={info['n_leaves']:,} hier={info['n_hier']:,} mut={info['n_mut']:,}")
    print("level sizes:", info["level_sizes"])
    deg_out = np.diff(A.indptr)
    deg_in = np.bincount(A.indices, minlength=A.shape[0])
    print(f"out-degree: mean={deg_out.mean():.2f} max={deg_out.max()}  "
          f"in-degree: mean={deg_in.mean():.2f} max={deg_in.max()} roots={(deg_in==0).sum():,}")
    if args.save:
        sp.save_npz(args.save + "_A.npz", A)
        np.save(args.save + "_cutoffs.npy", cut)
        print("saved", args.save + "_A.npz", args.save + "_cutoffs.npy")
