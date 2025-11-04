from timeit import timeit
from functools import partial
import pandas as pd
import statsmodels
from tqdm import tqdm

import numpy as np
from statsmodels.stats.stattools import medcouple as stms_medcouple

from medcouple_numba import (
    medcouple_matrix_partial,
    medcouple_matrix_full,
    medcouple_matrix_monotonic,
    medcouple_loop_partial_False_0,
    medcouple_loop_partial_False_1,
    medcouple_loop_partial_True_0,
    medcouple_loop_partial_True_1,
    medcouple_loop_full_False_0,
    medcouple_loop_full_False_1,
    medcouple_loop_full_True_0,
    medcouple_loop_full_True_1,
    medcouple_loop_monotonic_False_0,
    medcouple_loop_monotonic_False_1,
    medcouple_loop_monotonic_True_0,
    medcouple_loop_monotonic_True_1,
)


def build_test_dict() -> dict:
    """
    Builds a dictionary of functions to test for calculating the median couple.

    The dictionary will contain the following functions:
    - statsmodels_medcouple: the medcouple function from statsmodels
    - naive_matrix_{gen_matrix_same.__name__}: the naive matrix based medcouple function using the given gen_matrix_same
    - naive_loop_{kernel_same.__name__}_{med_centred}_{start_index}: the naive loop based medcouple function using
        the given kernel_same, med_centred, and start_index

    Returns
    -------
    dict
        A dictionary of functions to test.
    """
    algos = {}
    algos["statsmodels_medcouple"] = lambda x: stms_medcouple(x).flat[0]

    # Matrix-based implementations
    algos["naive_matrix_gen_matrix_same_monotonic"] = medcouple_matrix_monotonic
    algos["naive_matrix_gen_matrix_same_full"] = medcouple_matrix_full
    algos["naive_matrix_gen_matrix_same_partial"] = medcouple_matrix_partial

    # Loop-based implementations
    algos["naive_loop_kernel_same_monotonic_False_0"] = medcouple_loop_monotonic_False_0
    algos["naive_loop_kernel_same_monotonic_False_1"] = medcouple_loop_monotonic_False_1
    algos["naive_loop_kernel_same_monotonic_True_0"] = medcouple_loop_monotonic_True_0
    algos["naive_loop_kernel_same_monotonic_True_1"] = medcouple_loop_monotonic_True_1
    algos["naive_loop_kernel_same_full_False_0"] = medcouple_loop_full_False_0
    algos["naive_loop_kernel_same_full_False_1"] = medcouple_loop_full_False_1
    algos["naive_loop_kernel_same_full_True_0"] = medcouple_loop_full_True_0
    algos["naive_loop_kernel_same_full_True_1"] = medcouple_loop_full_True_1
    algos["naive_loop_kernel_same_partial_False_0"] = medcouple_loop_partial_False_0
    algos["naive_loop_kernel_same_partial_False_1"] = medcouple_loop_partial_False_1
    algos["naive_loop_kernel_same_partial_True_0"] = medcouple_loop_partial_True_0
    algos["naive_loop_kernel_same_partial_True_1"] = medcouple_loop_partial_True_1

    return algos


def run_tests(
    algos: dict, arr: list, test_name: str, num_iterations: int = 10
) -> pd.DataFrame:
    """
    Runs a test of the medcouple implementations on the given array.

    The test will calculate the median of each array using each of the implementations
    and then calculate the mean of the results and mean of the timings of each implementation.
    The results will be returned in a DataFrame sorted by the mean timings.

    Parameters
    ----------
    algos : dict
        A dictionary of functions to test.
    arr : list
        The array to test on.
    test_name : str
        The name of the test.
    num_iterations : int, default=10
        The number of iterations to run each test.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the results and timings of each test.
    """
    results = {}
    timings = {}
    # Ensure array is numpy array with consistent dtype (float64)
    if not isinstance(arr, np.ndarray):
        work_arr = np.array(arr, dtype=np.float64)
    else:
        work_arr = arr.astype(np.float64)

    for name, f in tqdm(algos.items()):
        results[name] = f(work_arr)
        timings[name] = timeit(partial(f, work_arr), number=num_iterations)
    df = pd.concat([pd.Series(results), pd.Series(timings)], axis=1)
    df.columns = [f"results_{test_name}", f"timings_{test_name}"]
    base_result = df.loc["statsmodels_medcouple", f"results_{test_name}"]
    # Use np.isclose for floating-point comparison with tolerance
    df[f"Passed_{test_name}"] = df[f"results_{test_name}"].apply(
        lambda x: np.isclose(x, base_result, rtol=1e-9, atol=1e-12)
    )
    return df


def create_summary(algos_df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a summary DataFrame from the results of the tests.

    The DataFrame will contain five columns:
    - mean_results: the mean of the results of each test
    - mean_timings: the mean of the timings of each test
    - min_timings: the min of the timings of each test
    - max_timings: the max of the timings of each test
    - all_passed: a boolean indicating whether all tests passed for each implementation

    The DataFrame will be sorted by the mean timings in ascending order.

    Parameters
    ----------
    algos_df : pd.DataFrame
        A DataFrame containing the results and timings of each test.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the summary of the tests.
    """
    mean_results = algos_df.filter(regex="results").mean(axis=1).rename("mean_results")
    mean_timings = algos_df.filter(regex="timings").mean(axis=1).rename("mean_timings")
    min_timings = algos_df.filter(regex="timings").min(axis=1).rename("min_timings")
    max_timings = algos_df.filter(regex="timings").max(axis=1).rename("max_timings")
    all_passed = algos_df.filter(regex="Passed").all(axis=1).rename("all_passed")
    df = pd.concat(
        [mean_results, mean_timings, min_timings, max_timings, all_passed], axis=1
    )
    df = df.sort_values("mean_timings", ascending=True)
    return df


def test(test_arrs: list) -> None:
    """
    Runs a test of the medcouple implementations on the given list of arrays.

    The test will calculate the median of each array using each of the implementations
    and then calculate the mean of the results and mean, min, and max of the timings of each implementation.
    The results will be printed in a DataFrame sorted by the mean timings.

    Parameters
    ----------
    test_arrs : list
        A list of arrays to test on.

    Returns
    -------
    None
    """
    algos = build_test_dict()
    algos_df = pd.Series(algos).to_frame(name="algos")
    print(f"Starting test on {len(test_arrs)} arrays")
    for i, arr in enumerate(test_arrs, start=1):
        name = f"arr_{i}"
        print(f"Test array {i} of length {len(arr)}")
        res_df = run_tests(algos, arr, name)
        algos_df = pd.concat([algos_df, res_df], axis=1)

    algos_df.index.name = "Test case"
    summary = create_summary(algos_df)
    print("Summary of the results ordered by mean timings:", end="\n\n")
    print(summary)
    # Comparison of the two algorithms
    print("\nGroup averages:")
    loop_avg = summary[summary.index.str.startswith("naive_loop_")][
        "mean_timings"
    ].mean()
    matrix_avg = summary[summary.index.str.startswith("naive_matrix_")][
        "mean_timings"
    ].mean()
    statsmodels_avg = summary.loc["statsmodels_medcouple", "mean_timings"]
    print(f"  Statsmodels:       {statsmodels_avg:.6f}s")
    print(f"  naive_loop average:  {loop_avg:.6f}s")
    print(f"  naive_matrix average: {matrix_avg:.6f}s")
    if matrix_avg > loop_avg:
        print(f"  Matrix is {matrix_avg / loop_avg:.2f}x slower than loop")
    else:   
        print(f"  Matrix is {loop_avg / matrix_avg:.2f}x faster than loop")
    if loop_avg > statsmodels_avg:
        print(f"  Loop is {loop_avg / statsmodels_avg:.2f}x slower than statsmodels")
    else:
        print(f"  Loop is {statsmodels_avg / loop_avg:.2f}x faster than statsmodels")
    if matrix_avg > statsmodels_avg:
        print(f"  Matrix is {matrix_avg / statsmodels_avg:.2f}x slower than statsmodels")
    else:
        print(f"  Matrix is {statsmodels_avg / matrix_avg:.2f}x faster than statsmodels")

    return None


def main(seed:int=1968) -> None:
    np.random.seed(seed)
    test_arrs = [
        [0, 1, 2, 2, 3],
        [1, 2, 2, 2, 3, 4],
        [1, 2, 2, 2, 2, 3, 4],
        [0.2, 0.17, 0.08, 0.16, 0.88, 0.86, 0.09, 0.54, 0.27, 0.14],
        [1] * 10 + [5] * 3,
        [10.0] * 480
        + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        np.random.poisson(1, size=500),
        np.random.rand(500),
    ]
    test(test_arrs)


if __name__ == "__main__":
    main()
