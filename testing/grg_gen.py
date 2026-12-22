"""
grg_gen.py — Generate GRG-representative sparse matrices.

Reproduces the structure measured from the real 200k x 2.5M chr21 incidence
matrix: near-uniform row degrees + a heavy-tailed column-degree distribution
(~65%% empty columns, top 1%% of columns hold ~64%% of nonzeros, hottest column
touches nearly every row). The column-degree shape is baked below as a quantile
function of the normalized (degree/num_rows) real column degrees.
"""
import numpy as np
import scipy.sparse as sp

_QS = [0,0.01661,0.03322,0.049831,0.066441,0.083051,0.099661,0.116271,0.132881,0.149492,0.166102,0.182712,0.199322,0.215932,0.232542,0.249153,0.265763,0.282373,0.298983,0.315593,0.332203,0.348814,0.365424,0.382034,0.398644,0.415254,0.431864,0.448475,0.465085,0.481695,0.498305,0.514915,0.531525,0.548136,0.564746,0.581356,0.597966,0.614576,0.631186,0.647797,0.664407,0.681017,0.697627,0.714237,0.730847,0.747458,0.764068,0.780678,0.797288,0.813898,0.830508,0.847119,0.863729,0.880339,0.896949,0.913559,0.930169,0.94678,0.96339,0.98,0.980339,0.980678,0.981017,0.981356,0.981695,0.982034,0.982373,0.982712,0.983051,0.98339,0.983729,0.984068,0.984407,0.984746,0.985085,0.985424,0.985763,0.986102,0.986441,0.98678,0.987119,0.987458,0.987797,0.988136,0.988475,0.988814,0.989153,0.989492,0.989831,0.990169,0.990508,0.990847,0.991186,0.991525,0.991864,0.992203,0.992542,0.992881,0.99322,0.993559,0.993898,0.994237,0.994576,0.994915,0.995254,0.995593,0.995932,0.996271,0.99661,0.996949,0.997288,0.997627,0.997966,0.998305,0.998644,0.998983,0.999322,0.999661,1]
_QV = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3.9e-06,5e-06,5e-06,8.8e-06,1.21e-05,2.04e-05,2.87e-05,4.41e-05,6.14e-05,9.46e-05,0.0001456,0.0002236,0.0003541,0.0005684,0.0009212,0.0015805,0.0028708,0.0054697,0.0123688,0.0355679,0.120249,0.128266,0.136282,0.144299,0.152315,0.160331,0.168348,0.176364,0.184381,0.192397,0.200414,0.20843,0.216447,0.224463,0.23248,0.240496,0.248512,0.256529,0.264545,0.272562,0.280578,0.288595,0.296611,0.304628,0.312644,0.320661,0.328677,0.336694,0.34471,0.352726,0.36392,0.377706,0.393878,0.411395,0.430699,0.447981,0.468783,0.485438,0.503042,0.524944,0.548231,0.574845,0.598659,0.618549,0.644205,0.671573,0.698411,0.727592,0.758616,0.788773,0.82509,0.855999,0.889783,0.91883,0.94208,0.94208,0.94208,0.946413,0.977568,1]


def generate_grg_like(m, n, density=0.0106, seed=42):
    """CSR binary matrix, m x n, with uniform rows + heavy-tailed columns."""
    rng = np.random.default_rng(seed)
    w = np.interp(rng.random(n), _QS, _QV)
    w = np.maximum(w, 1e-12)
    cw = np.cumsum(w); cw /= cw[-1]
    place = int(round(1.45 * density * m * n))  # oversample; dedup below removes ~30%
    cols = np.searchsorted(cw, rng.random(place)).astype(np.int32)
    rows = rng.integers(0, m, place, dtype=np.int32)
    A = sp.csr_matrix((np.ones(place, np.float32), (rows, cols)), shape=(m, n))
    A.sum_duplicates(); A.data[:] = 1.0
    return A


def balanced_col_perm(coldeg, num_groups):
    """Column permutation so contiguous groups of ceil(n/num_groups) columns
    each carry ~equal nnz (sort by degree desc, round-robin). Apply as
    A[:, perm], x[perm]; y is unaffected. num_groups should be W*K."""
    order = np.argsort(coldeg, kind="stable")[::-1]      # columns by degree desc
    # Round-robin the sorted columns across num_groups groups, then concatenate
    # groups in order. Each contiguous group carries one column from every degree
    # tier -> ~equal nnz. Valid permutation of [0, n) for any n / num_groups.
    return np.concatenate([order[g::num_groups] for g in range(num_groups)])


# Same round-robin balancing works for rows (pass row degrees + H groups). Note:
# balancing rows permutes the output y, so the caller must un-permute y.
balanced_row_perm = balanced_col_perm
