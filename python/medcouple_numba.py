from typing import Callable
import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=False, nogil=True)
def kernel_same_partial(i, j, min_k, max_k, start_index):
    # partial matrix, shortcut for loop implementation
    # ensures we only add 0 for k times and ignore the other pairs as per paper
    if i == j:  # this only happens k times, as the antidiagonal of the square of ties
        return 0.0
    else:  # will be ignored
        return np.nan


@njit(cache=True, fastmath=False, nogil=True)
def kernel_same_full(i, j, min_k, max_k, start_index):
    # full matrix, necessary for matrix implementation
    # simpler than paper version as it does not bother with values of k, mi, mj (troublesome as it's using a different i/j compared to the rest)
    # however this is theoretically equivalent since the result is just the median as we also end up with 0 for k times, and equal numbers of 1 and -1 to offset each other, just in different positions
    # also empirically equivalent based on tests
    return np.sign(j - i)


@njit(cache=True, fastmath=False, nogil=True)
def kernel_same_monotonic(i, j, min_k, max_k, start_index):
    # full matrix preserving monotonicity, necessary for fast matrix implementation
    """
    # uses values of k, mi, mj according to the paper formula just to make the matrix monotonic
    k = max_k - min_k + start_index
    mi = i - min_k + start_index
    mj = j - min_k + start_index
    res = mi + mj - start_index - k
    """
    # simplify above
    res = i + j - min_k - max_k
    return np.sign(res)


# Not optimised, just testing my understanding first
# May be logically easier to understand than optimised versions, especially if you just assume either value for each argument as it's all the same
@njit(cache=True, fastmath=False, nogil=True, parallel=True)
def medcouple_naive_loop(xs, kernel_same, med_centred=False, start_index=0):
    # here the formulas are the same regardless of whether indexing starts at 0 or 1 due to our kernel_same implementations
    xs = np.asarray(xs)  # ensure xs is a numpy array
    xs_sorted = np.sort(xs)
    n = len(xs_sorted)
    if n % 2 == 0:
        med = np.float64((xs_sorted[n // 2 - 1] + xs_sorted[n // 2]) / 2.0)
    else:
        med = np.float64(xs_sorted[(n - 1) // 2])

    # Build xis list
    xis_list = []
    for i in range(len(xs_sorted)):
        x = xs_sorted[i]
        if x <= med:
            if med_centred:
                shifted_x = x - med
            else:
                shifted_x = x
            xis_list.append((shifted_x, i + start_index))

    # Build xjs list
    xjs_list = []
    for j in range(len(xs_sorted)):
        x = xs_sorted[j]
        if x >= med:
            if med_centred:
                shifted_x = x - med
            else:
                shifted_x = x
            xjs_list.append((shifted_x, j + start_index))

    # Build ks list
    ks_list = []
    for k in range(len(xs_sorted)):
        x = xs_sorted[k]
        if x == med:
            ks_list.append(k + start_index)

    if len(ks_list) > 0:
        min_k = ks_list[0]
        max_k = ks_list[0]
        for k in ks_list:
            if k < min_k:
                min_k = k
            if k > max_k:
                max_k = k
    else:  # these values will not be used
        min_k = np.nan
        max_k = np.nan

    # Pre-allocate buffer array for parallel computation
    n_xjs = len(xjs_list)
    n_xis = len(xis_list)
    buffer = np.empty(n_xjs * n_xis, dtype=np.float64)

    # Parallel iteration through xjs and xis
    for idx_j in prange(n_xjs):
        # Access in reverse order
        xj, j = xjs_list[n_xjs - 1 - idx_j]
        for idx_i in range(n_xis):
            # Access in reverse order
            xi, i = xis_list[n_xis - 1 - idx_i]

            # Calculate linear index for buffer
            buffer_idx = idx_j * n_xis + idx_i

            # if xi == med and xj == med:
            if xi == xj:  # simplified as this is only possible when they equal the median
                item = kernel_same(i, j, min_k, max_k, start_index)
            else:
                # Calculate kernel_diff inline
                if med_centred:
                    num = xj + xi
                else:
                    num = (xj - med) - (med - xi)
                den = xj - xi
                item = num / den
            buffer[buffer_idx] = item

    return np.nanmedian(buffer)


@njit(cache=True, fastmath=False, nogil=True)
def gen_matrix_same_partial(i_idx, j_idx, z_index, zs):
    same_ref = j_idx == i_idx
    return np.where(
        same_ref,
        np.zeros_like(same_ref, dtype=np.float64),
        np.full_like(same_ref, np.nan, dtype=np.float64),
    )


@njit(cache=True, fastmath=False, nogil=True)
def gen_matrix_same_full(i_idx, j_idx, z_index, zs):
    same_ref = j_idx - i_idx
    return np.where(
        same_ref == 0,
        np.zeros_like(same_ref, dtype=np.float64),
        np.where(same_ref > 0, np.ones_like(same_ref, dtype=np.float64), np.full_like(same_ref, -1.0, dtype=np.float64)),
    )


@njit(cache=True, fastmath=False, nogil=True)
def gen_matrix_same_monotonic(i_idx, j_idx, z_index, zs):
    k_idx = z_index[zs == 0]
    max_k = np.max(k_idx)
    min_k = np.min(k_idx)
    same_ref = i_idx + j_idx - min_k - max_k
    return np.where(
        same_ref == 0,
        np.zeros_like(same_ref, dtype=np.float64),
        np.where(same_ref > 0, np.ones_like(same_ref, dtype=np.float64), np.full_like(same_ref, -1.0, dtype=np.float64)),
    )


# slightly slower than statsmodels but hopefully more intuitive as logic is close to the loop version
@njit(cache=True, fastmath=False, nogil=True)
def medcouple_naive_matrix(
    xs: np.ndarray,
    gen_matrix_same: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
):  # kernel_same=gen_matrix_same, med_centred=True, start_index=0
    xs = np.asarray(xs)  # ensure xs is a numpy array
    xs = np.sort(xs)  # sorts and turns it into numpy array
    n = len(xs)
    if n % 2 == 0:
        med = np.float64((xs[n // 2 - 1] + xs[n // 2]) / 2.0)
    else:
        med = np.float64(xs[(n - 1) // 2])
    zs = np.flip(xs - med)
    zis = zs[zs <= 0]
    zjs = zs[zs >= 0]
    zjs = zjs[:, None]  # transpose to vertical
    num = zjs + zis
    den = zjs - zis
    if len(zs[zs == 0]):  # any ties with median
        z_index = np.flip(np.indices(np.shape(zs))[0])
        zis_idx = z_index[zs <= 0]
        zjs_idx = z_index[zs >= 0]
        zjs_idx = zjs_idx[:, None]  # transpose to vertical
        i_idx = np.ones_like(zjs_idx) * zis_idx
        j_idx = np.ones_like(zis_idx) * zjs_idx
        same = gen_matrix_same(i_idx, j_idx, z_index, zs)
    else:
        same = np.full_like(den, np.nan, dtype=np.float64)
    # with np.errstate(invalid='ignore'): # since we are handling the divide by zero
    res = np.where(den == 0, same, num / den)
    # print(res)
    return np.nanmedian(res)

# Specialized versions with inlined gen_matrix_same logic (can be cached properly)
@njit(cache=True, fastmath=False, nogil=True)
def medcouple_matrix_partial(xs):
    xs = np.asarray(xs)
    xs = np.sort(xs)
    n = len(xs)
    if n % 2 == 0:
        med = np.float64((xs[n // 2 - 1] + xs[n // 2]) / 2.0)
    else:
        med = np.float64(xs[(n - 1) // 2])
    zs = np.flip(xs - med)
    zis = zs[zs <= 0]
    zjs = zs[zs >= 0]
    zjs = zjs[:, None]
    num = zjs + zis
    den = zjs - zis
    if len(zs[zs == 0]):
        z_index = np.flip(np.indices(np.shape(zs))[0])
        zis_idx = z_index[zs <= 0]
        zjs_idx = z_index[zs >= 0]
        zjs_idx = zjs_idx[:, None]
        i_idx = np.ones_like(zjs_idx) * zis_idx
        j_idx = np.ones_like(zis_idx) * zjs_idx
        # Inline gen_matrix_same_partial
        same_ref = j_idx == i_idx
        same = np.where(same_ref, np.zeros_like(same_ref, dtype=np.float64), np.full_like(same_ref, np.nan, dtype=np.float64))
    else:
        same = np.full_like(den, np.nan, dtype=np.float64)
    res = np.where(den == 0, same, num / den)
    return np.nanmedian(res)

@njit(cache=True, fastmath=False, nogil=True)
def medcouple_matrix_full(xs):
    xs = np.asarray(xs)
    xs = np.sort(xs)
    n = len(xs)
    if n % 2 == 0:
        med = np.float64((xs[n // 2 - 1] + xs[n // 2]) / 2.0)
    else:
        med = np.float64(xs[(n - 1) // 2])
    zs = np.flip(xs - med)
    zis = zs[zs <= 0]
    zjs = zs[zs >= 0]
    zjs = zjs[:, None]
    num = zjs + zis
    den = zjs - zis
    if len(zs[zs == 0]):
        z_index = np.flip(np.indices(np.shape(zs))[0])
        zis_idx = z_index[zs <= 0]
        zjs_idx = z_index[zs >= 0]
        zjs_idx = zjs_idx[:, None]
        i_idx = np.ones_like(zjs_idx) * zis_idx
        j_idx = np.ones_like(zis_idx) * zjs_idx
        # Inline gen_matrix_same_full
        same_ref = j_idx - i_idx
        same = np.where(same_ref == 0, np.zeros_like(same_ref, dtype=np.float64),
                       np.where(same_ref > 0, np.ones_like(same_ref, dtype=np.float64),
                               np.full_like(same_ref, -1.0, dtype=np.float64)))
    else:
        same = np.full_like(den, np.nan, dtype=np.float64)
    res = np.where(den == 0, same, num / den)
    return np.nanmedian(res)

@njit(cache=True, fastmath=False, nogil=True)
def medcouple_matrix_monotonic(xs):
    xs = np.asarray(xs)
    xs = np.sort(xs)
    n = len(xs)
    if n % 2 == 0:
        med = np.float64((xs[n // 2 - 1] + xs[n // 2]) / 2.0)
    else:
        med = np.float64(xs[(n - 1) // 2])
    zs = np.flip(xs - med)
    zis = zs[zs <= 0]
    zjs = zs[zs >= 0]
    zjs = zjs[:, None]
    num = zjs + zis
    den = zjs - zis
    if len(zs[zs == 0]):
        z_index = np.flip(np.indices(np.shape(zs))[0])
        zis_idx = z_index[zs <= 0]
        zjs_idx = z_index[zs >= 0]
        zjs_idx = zjs_idx[:, None]
        i_idx = np.ones_like(zjs_idx) * zis_idx
        j_idx = np.ones_like(zis_idx) * zjs_idx
        # Inline gen_matrix_same_monotonic
        k_idx = z_index[zs == 0]
        max_k = np.max(k_idx)
        min_k = np.min(k_idx)
        same_ref = i_idx + j_idx - min_k - max_k
        same = np.where(same_ref == 0, np.zeros_like(same_ref, dtype=np.float64),
                       np.where(same_ref > 0, np.ones_like(same_ref, dtype=np.float64),
                               np.full_like(same_ref, -1.0, dtype=np.float64)))
    else:
        same = np.full_like(den, np.nan, dtype=np.float64)
    res = np.where(den == 0, same, num / den)
    return np.nanmedian(res)

# Cacheable Numba-compiled loop implementations (with literal kernel types)
@njit(cache=True, fastmath=False, nogil=True, parallel=True)
def _medcouple_loop_impl(xs, kernel_type_code, med_centred, start_index):
    """
    Internal cacheable implementation with kernel_type as integer code:
    0 = partial, 1 = full, 2 = monotonic
    """
    xs = np.asarray(xs)
    xs_sorted = np.sort(xs)
    n = len(xs_sorted)
    if n % 2 == 0:
        med = np.float64((xs_sorted[n // 2 - 1] + xs_sorted[n // 2]) / 2.0)
    else:
        med = np.float64(xs_sorted[(n - 1) // 2])

    n_total = len(xs_sorted)
    xis_vals = np.empty(n_total, dtype=np.float64)
    xis_idx = np.empty(n_total, dtype=np.int64)
    n_xis = 0
    for i in range(n_total):
        x = xs_sorted[i]
        if x <= med:
            if med_centred:
                xis_vals[n_xis] = x - med
            else:
                xis_vals[n_xis] = x
            xis_idx[n_xis] = i + start_index
            n_xis += 1
    xis_vals = xis_vals[:n_xis]
    xis_idx = xis_idx[:n_xis]

    xjs_vals = np.empty(n_total, dtype=np.float64)
    xjs_idx = np.empty(n_total, dtype=np.int64)
    n_xjs = 0
    for j in range(n_total):
        x = xs_sorted[j]
        if x >= med:
            if med_centred:
                xjs_vals[n_xjs] = x - med
            else:
                xjs_vals[n_xjs] = x
            xjs_idx[n_xjs] = j + start_index
            n_xjs += 1
    xjs_vals = xjs_vals[:n_xjs]
    xjs_idx = xjs_idx[:n_xjs]

    min_k = np.nan
    max_k = np.nan
    for k in range(n_total):
        x = xs_sorted[k]
        if x == med:
            if np.isnan(min_k):
                min_k = k + start_index
                max_k = k + start_index
            else:
                max_k = k + start_index

    buffer = np.empty(n_xjs * n_xis, dtype=np.float64)

    for idx_j in prange(n_xjs):
        j_pos = n_xjs - 1 - idx_j
        xj = xjs_vals[j_pos]
        j = xjs_idx[j_pos]

        for idx_i in range(n_xis):
            i_pos = n_xis - 1 - idx_i
            xi = xis_vals[i_pos]
            i = xis_idx[i_pos]

            buffer_idx = idx_j * n_xis + idx_i

            if xi == xj:
                # Inline kernel_same logic based on kernel_type_code
                if kernel_type_code == 0:  # partial
                    if i == j:
                        item = 0.0
                    else:
                        item = np.nan
                elif kernel_type_code == 1:  # full
                    item = np.sign(j - i)
                else:  # 2 = monotonic
                    res = i + j - min_k - max_k
                    item = np.sign(res)
            else:
                # Calculate kernel_diff inline
                if med_centred:
                    num = xj + xi
                else:
                    num = (xj - med) - (med - xi)
                den = xj - xi
                item = num / den
            buffer[buffer_idx] = item

    return np.nanmedian(buffer)

# Python wrapper functions that dispatch to the cacheable Numba function
def medcouple_loop_partial_False_0(xs):
    return _medcouple_loop_impl(xs, 0, False, 0)

def medcouple_loop_partial_False_1(xs):
    return _medcouple_loop_impl(xs, 0, False, 1)

def medcouple_loop_partial_True_0(xs):
    return _medcouple_loop_impl(xs, 0, True, 0)

def medcouple_loop_partial_True_1(xs):
    return _medcouple_loop_impl(xs, 0, True, 1)

def medcouple_loop_full_False_0(xs):
    return _medcouple_loop_impl(xs, 1, False, 0)

def medcouple_loop_full_False_1(xs):
    return _medcouple_loop_impl(xs, 1, False, 1)

def medcouple_loop_full_True_0(xs):
    return _medcouple_loop_impl(xs, 1, True, 0)

def medcouple_loop_full_True_1(xs):
    return _medcouple_loop_impl(xs, 1, True, 1)

def medcouple_loop_monotonic_False_0(xs):
    return _medcouple_loop_impl(xs, 2, False, 0)

def medcouple_loop_monotonic_False_1(xs):
    return _medcouple_loop_impl(xs, 2, False, 1)

def medcouple_loop_monotonic_True_0(xs):
    return _medcouple_loop_impl(xs, 2, True, 0)

def medcouple_loop_monotonic_True_1(xs):
    return _medcouple_loop_impl(xs, 2, True, 1)