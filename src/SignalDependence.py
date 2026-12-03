# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 02:00:00 2026

@author: Diego

Pure computation module for measuring the dependence between a lagged signal
and returns. Nothing in here reads or writes to disk, DataFrames go in and
DataFrames come out

Expected input is a long DataFrame with columns
    <date_col> | <group_col> | <signal_col> | <rtn_col> (| <benchmark_col>)

date_col, group_col and rtn_col are set once in __init__ and passed through
to SignalFitter, whose per group lag (_lag_signal) and volatility
normalization (_prep_data) are reused unchanged

Methods (self.methods)
    pearson : linear correlation, vectorized per group, t-stat and p-value
    spearman: rank correlation, vectorized per group, t-stat and p-value
    mi      : sklearn mutual_info_regression (kNN / Kraskov estimator) in
              nats, optional permutation p-value

value_corr puts every method on the same 0 to 1 scale, |rho| for the
correlations and sqrt(1 - exp(-2 * MI)) for mutual information (the
correlation a bivariate normal would need to have that MI)

No look-ahead: the signal and benchmark are lagged within each group, and
with vol_norm the return is divided by its ewm std through t - 1 (vol_lag = 1)
"""

import time
import warnings
import numpy as np
import pandas as pd

from   typing import Dict, List, Tuple, Union
from   scipy.stats import t as t_dist
from   sklearn.feature_selection import mutual_info_regression
from   SignalFitter import SignalFitter

class SignalDependence(SignalFitter):

    def __init__(
            self,
            rtn_col  : str = "px_rtn",
            group_col: str = "ticker",
            date_col : str = "date") -> None:

        super().__init__(
            rtn_col   = rtn_col,
            group_col = group_col,
            date_col  = date_col)

        self.methods = {
            "pearson" : self._measure_pearson,
            "spearman": self._measure_spearman,
            "mi"      : self._measure_mi}

        self.out_cols = [self.group_col, "method", "value", "value_corr", "tstat", "pvalue", "nobs"]

    def _check_methods(self, methods: Tuple[str, ...]) -> None:

        if len(methods) == 0:
            raise ValueError("methods must not be empty")

        unknown = [method for method in methods if method not in self.methods.keys()]
        if len(unknown) > 0:
            raise ValueError("unknown methods {}, must be in {}".format(unknown, list(self.methods.keys())))

    def _prep_dependence(
            self,
            df           : pd.DataFrame,
            signal_col   : str,
            benchmark_col: Union[str, None]           = None,
            lag          : Union[int, Dict[str, int]] = 1,
            benchmark_lag: Union[int, Dict[str, int]] = 1,
            vol_norm     : bool = True,
            vol_window   : int  = 100,
            vol_lag      : int  = 1) -> Tuple[pd.DataFrame, str]:

        '''
        Lags the signal (and benchmark) within group and vol normalizes the
        return through SignalFitter._prep_data. With a benchmark only rows
        where signal, benchmark and return all exist are kept, so both are
        measured on identical days

        Returns the prepped data and the name of the target column
        '''

        df_prep, y_col = self._prep_data(df, signal_col, lag, vol_norm, vol_window, vol_lag)

        if benchmark_col is None:
            return df_prep, y_col

        df_bench = (df
            [[self.date_col, self.group_col, benchmark_col]]
            .assign(**{self.date_col: lambda x: pd.to_datetime(x[self.date_col])})
            .sort_values([self.group_col, self.date_col])
            .reset_index(drop = True))

        df_bench[benchmark_col] = self._lag_signal(df_bench, benchmark_col, benchmark_lag)

        df_out = (df_prep
            .merge(right = df_bench, how = "inner", on = [self.date_col, self.group_col])
            .dropna(subset = [signal_col, benchmark_col, y_col])
            .reset_index(drop = True))

        return df_out, y_col

    def _group_corr(
            self,
            df   : pd.DataFrame,
            x_col: str,
            y_col: str) -> pd.DataFrame:

        '''
        Pearson correlation per group from demeaned cross products, no loop
        over groups. Returns <group_col> | value | nobs
        '''

        groups = df[self.group_col]
        dx     = df[x_col] - df.groupby(self.group_col)[x_col].transform("mean")
        dy     = df[y_col] - df.groupby(self.group_col)[y_col].transform("mean")

        df_sums = (pd.DataFrame({
            self.group_col: groups,
            "sxy"         : dx * dy,
            "sxx"         : dx ** 2,
            "syy"         : dy ** 2})
            .groupby(self.group_col)
            .agg(
                sxy  = ("sxy", "sum"),
                sxx  = ("sxx", "sum"),
                syy  = ("syy", "sum"),
                nobs = ("sxy", "size")))

        df_out = (df_sums
            .assign(value = lambda x: (x.sxy / np.sqrt(x.sxx * x.syy)).replace([np.inf, -np.inf], np.nan))
            .reset_index()
            [[self.group_col, "value", "nobs"]])

        return df_out

    def _corr_tstat(
            self,
            rho : pd.Series,
            nobs: pd.Series) -> Tuple[pd.Series, pd.Series]:

        '''
        t = rho * sqrt(N - 2) / sqrt(1 - rho^2), two sided p-value from the
        t distribution with N - 2 degrees of freedom
        '''

        dof    = (nobs - 2).clip(lower = 1)
        tstat  = (rho * np.sqrt(dof) / np.sqrt(1 - rho ** 2)).replace([np.inf, -np.inf], np.nan)
        pvalue = pd.Series(2 * t_dist.sf(np.abs(tstat), dof), index = rho.index)

        return tstat, pvalue.where(tstat.notna())

    def _measure_corr(
            self,
            df   : pd.DataFrame,
            x_col: str,
            y_col: str) -> pd.DataFrame:

        df_out = self._group_corr(df, x_col, y_col)
        tstat, pvalue = self._corr_tstat(df_out.value, df_out.nobs)

        df_out = df_out.assign(
            value_corr = lambda x: x.value.abs(),
            tstat      = tstat,
            pvalue     = pvalue)

        return df_out

    def _measure_pearson(
            self,
            df   : pd.DataFrame,
            x_col: str,
            y_col: str,
            **kwargs) -> pd.DataFrame:

        return self._measure_corr(df, x_col, y_col).assign(method = "pearson")

    def _measure_spearman(
            self,
            df   : pd.DataFrame,
            x_col: str,
            y_col: str,
            **kwargs) -> pd.DataFrame:

        df_rank = (df
            [[self.group_col]]
            .assign(
                x_rank = df.groupby(self.group_col)[x_col].rank(),
                y_rank = df.groupby(self.group_col)[y_col].rank()))

        return self._measure_corr(df_rank, "x_rank", "y_rank").assign(method = "spearman")

    def _mi(
            self,
            x           : np.ndarray,
            y           : np.ndarray,
            n_neighbors : int = 3,
            random_state: Union[int, None] = None) -> float:

        '''
        sklearn kNN (Kraskov) mutual information estimate in nats. sklearn
        adds a small amount of noise internally, random_state fixes it
        '''

        mi = mutual_info_regression(
            X            = np.asarray(x, dtype = float).reshape(-1, 1),
            y            = np.asarray(y, dtype = float),
            n_neighbors  = n_neighbors,
            random_state = random_state)[0]

        return float(mi)

    def _mi_permutation(
            self,
            x             : np.ndarray,
            y             : np.ndarray,
            observed      : float,
            n_permutations: int,
            n_neighbors   : int = 3,
            random_state  : Union[int, None] = None) -> float:

        '''
        Shuffles the signal n_permutations times and re-estimates MI,
        p = (1 + #null >= observed) / (1 + n_permutations)
        '''

        rng     = np.random.default_rng(random_state)
        null_mi = np.array([
            self._mi(rng.permutation(x), y, n_neighbors, random_state)
            for _ in range(n_permutations)])

        return (1 + np.sum(null_mi >= observed)) / (1 + n_permutations)

    def _mi_to_corr(self, mi: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:

        return np.sqrt(1 - np.exp(-2 * np.maximum(mi, 0)))

    def _measure_mi(
            self,
            df            : pd.DataFrame,
            x_col         : str,
            y_col         : str,
            mi_neighbors  : int = 3,
            n_permutations: int = 0,
            random_state  : Union[int, None] = None,
            **kwargs) -> pd.DataFrame:

        rows = []
        for group, df_tmp in df.groupby(self.group_col):

            x, y = df_tmp[x_col].values, df_tmp[y_col].values

            if len(df_tmp) <= mi_neighbors + 1:
                rows.append({self.group_col: group, "value": np.nan, "pvalue": np.nan, "nobs": len(df_tmp)})
                continue

            mi     = self._mi(x, y, mi_neighbors, random_state)
            pvalue = (
                self._mi_permutation(x, y, mi, n_permutations, mi_neighbors, random_state)
                if n_permutations > 0 else np.nan)

            rows.append({self.group_col: group, "value": mi, "pvalue": pvalue, "nobs": len(df_tmp)})

        df_out = (pd.DataFrame(
            rows)
            .assign(
                value_corr = lambda x: self._mi_to_corr(x.value),
                tstat      = np.nan,
                method     = "mi"))

        return df_out

    def _measure(
            self,
            df            : pd.DataFrame,
            x_col         : str,
            y_col         : str,
            methods       : Tuple[str, ...],
            mi_neighbors  : int,
            n_permutations: int,
            random_state  : Union[int, None]) -> pd.DataFrame:

        df_out = (pd.concat([
            self.methods[method](
                df, x_col, y_col,
                mi_neighbors   = mi_neighbors,
                n_permutations = n_permutations,
                random_state   = random_state)
            for method in methods])
            [self.out_cols]
            .assign(nobs = lambda x: x.nobs.astype(int))
            .reset_index(drop = True))

        return df_out

    def measure_dependence(
            self,
            df            : pd.DataFrame,
            signal_col    : str,
            methods       : Tuple[str, ...] = ("pearson", "spearman", "mi"),
            lag           : Union[int, Dict[str, int]] = 1,
            vol_norm      : bool = True,
            vol_window    : int  = 100,
            vol_lag       : int  = 1,
            mi_neighbors  : int  = 3,
            n_permutations: int  = 0,
            random_state  : Union[int, None] = None) -> pd.DataFrame:

        '''
        Dependence of the lagged signal with the (vol normalized) return per
        group

        Returns <group_col> | method | value | value_corr | tstat | pvalue | nobs
            value     : rho (pearson, spearman) or MI in nats (mi)
            value_corr: |rho| or sqrt(1 - exp(-2 * MI))
            tstat     : correlations only, NaN for mi
            pvalue    : t-test for correlations, permutation for mi when
                        n_permutations > 0 (NaN otherwise)
        '''

        self._check_methods(methods)
        df_prep, y_col = self._prep_dependence(
            df, signal_col, None, lag, 0, vol_norm, vol_window, vol_lag)

        return self._measure(df_prep, signal_col, y_col, methods, mi_neighbors, n_permutations, random_state)

    def compare_to_benchmark(
            self,
            df            : pd.DataFrame,
            signal_col    : str,
            benchmark_col : str,
            methods       : Tuple[str, ...] = ("pearson", "spearman", "mi"),
            lag           : Union[int, Dict[str, int]] = 1,
            benchmark_lag : Union[int, Dict[str, int]] = 1,
            vol_norm      : bool = True,
            vol_window    : int  = 100,
            vol_lag       : int  = 1,
            mi_neighbors  : int  = 3,
            n_permutations: int  = 0,
            random_state  : Union[int, None] = None) -> pd.DataFrame:

        '''
        Measures the signal and a benchmark (e.g. trend) on identical rows and
        compares them, delta = |signal value| - |benchmark value| (for mi the
        values are never negative so delta is the plain difference)

        Returns <group_col> | method | signal_value | benchmark_value | delta |
            signal_value_corr | benchmark_value_corr | signal_pvalue |
            benchmark_pvalue | nobs
        '''

        self._check_methods(methods)
        df_prep, y_col = self._prep_dependence(
            df, signal_col, benchmark_col, lag, benchmark_lag, vol_norm, vol_window, vol_lag)

        keys = [self.group_col, "method"]
        cols = ["value", "value_corr", "pvalue"]

        df_signal = (self
            ._measure(df_prep, signal_col, y_col, methods, mi_neighbors, n_permutations, random_state)
            .rename(columns = {col: "signal_" + col for col in cols}))

        df_bench = (self
            ._measure(df_prep, benchmark_col, y_col, methods, mi_neighbors, n_permutations, random_state)
            .rename(columns = {col: "benchmark_" + col for col in cols})
            [keys + ["benchmark_" + col for col in cols]])

        df_out = (df_signal
            .merge(right = df_bench, how = "inner", on = keys)
            .assign(delta = lambda x: x.signal_value.abs() - x.benchmark_value.abs())
            [keys + [
                "signal_value", "benchmark_value", "delta",
                "signal_value_corr", "benchmark_value_corr",
                "signal_pvalue", "benchmark_pvalue", "nobs"]])

        return df_out

    def summarize_dependence(
            self,
            df_dep: pd.DataFrame,
            by    : Union[List[str], None] = None,
            p_crit: float = 0.05) -> pd.DataFrame:

        '''
        Summarizes the output of measure_dependence or compare_to_benchmark
        across groups, per method (and any extra columns in by that the user
        added to df_dep)

        measure_dependence  : n_groups | mean_value | mean_value_corr | share_sig
        compare_to_benchmark: n_groups | mean_signal | mean_benchmark |
                              mean_signal_corr | mean_benchmark_corr |
                              mean_delta | share_beat | share_signal_sig

        share_sig is NaN when no p-values exist (e.g. mi without permutations)
        '''

        keys = ["method"] + ([] if by is None else list(by))

        def _share_sig(p: pd.Series) -> float:
            return (p.dropna() < p_crit).mean() if p.notna().any() else np.nan

        if "delta" in df_dep.columns:

            df_out = (df_dep
                .groupby(keys)
                .agg(
                    n_groups            = ("delta", "size"),
                    mean_signal         = ("signal_value", "mean"),
                    mean_benchmark      = ("benchmark_value", "mean"),
                    mean_signal_corr    = ("signal_value_corr", "mean"),
                    mean_benchmark_corr = ("benchmark_value_corr", "mean"),
                    mean_delta          = ("delta", "mean"),
                    share_beat          = ("delta", lambda x: (x > 0).mean()),
                    share_signal_sig    = ("signal_pvalue", _share_sig))
                .reset_index())

        else:

            df_out = (df_dep
                .groupby(keys)
                .agg(
                    n_groups        = ("value", "size"),
                    mean_value      = ("value", "mean"),
                    mean_value_corr = ("value_corr", "mean"),
                    share_sig       = ("pvalue", _share_sig))
                .reset_index())

        return df_out

def _simulate_dependence_data(
        n_groups : int   = 5,
        n_obs    : int   = 3_000,
        rho      : float = 0.10,
        bench_rho: float = 0.02,
        seed     : int   = 42) -> pd.DataFrame:

    '''
    signal_t and benchmark_t predict px_rtn_t+1 with correlation rho and
    bench_rho, constant volatility so vol normalization keeps the correlation
    '''

    rng      = np.random.default_rng(seed)
    dates    = pd.bdate_range("2000-01-03", periods = n_obs)
    df_lists = []

    for i in range(n_groups):

        signal    = rng.normal(size = n_obs)
        benchmark = rng.normal(size = n_obs)
        noise     = rng.normal(size = n_obs)

        future = (
            rho * signal + bench_rho * benchmark +
            np.sqrt(1 - rho ** 2 - bench_rho ** 2) * noise)

        px_rtn = 0.01 * np.concatenate([[rng.normal()], future[:-1]])

        df_lists.append(pd.DataFrame({
            "date"     : dates,
            "ticker"   : "tick{}".format(i),
            "signal"   : signal,
            "benchmark": benchmark,
            "px_rtn"   : px_rtn}))

    return pd.concat(df_lists).reset_index(drop = True)

def _check(name: str, condition: bool) -> bool:

    print("{:<64} {}".format(name, "PASS" if condition else "FAIL"))
    return bool(condition)

def main() -> None:

    warnings.simplefilter("ignore", category = UserWarning)

    rho, n_obs = 0.10, 3_000
    df         = _simulate_dependence_data(rho = rho, n_obs = n_obs)
    dep        = SignalDependence(rtn_col = "px_rtn")
    results    = []

    print("Testing SignalDependence on simulated data\n")

    df_lag1 = dep.measure_dependence(df, "signal", methods = ("pearson",), vol_norm = False)
    se      = (1 - rho ** 2) / np.sqrt(n_obs)
    results.append(_check("Pearson lag 1 recovers true rho within 4 SE", (np.abs(df_lag1.value - rho) < 4 * se).all()))

    df_lag0 = dep.measure_dependence(df, "signal", methods = ("pearson",), lag = 0, vol_norm = False)
    results.append(_check("Pearson lag 0 is close to zero", (df_lag0.value.abs() < 4 / np.sqrt(n_obs)).all()))

    df_prep, _ = dep._prep_dependence(df, "signal", "benchmark", lag = 1, benchmark_lag = 1, vol_norm = False)
    lag_ok     = True
    for ticker, df_orig in df.groupby("ticker"):

        df_orig = df_orig.sort_values("date").reset_index(drop = True)
        df_new  = df_prep.loc[lambda x: x.ticker == ticker].reset_index(drop = True)

        lag_ok = lag_ok and (len(df_new) == len(df_orig) - 1)
        lag_ok = lag_ok and (df_new.date.iloc[0] == df_orig.date.iloc[1])
        lag_ok = lag_ok and np.allclose(df_new.signal.values, df_orig.signal.values[:-1])
        lag_ok = lag_ok and np.allclose(df_new.benchmark.values, df_orig.benchmark.values[:-1])

    results.append(_check("Signal and benchmark lag within group only", lag_ok))

    df_pd = (df_prep
        .groupby("ticker")
        [["signal", "px_rtn"]]
        .corr()
        .xs("signal", level = 1)
        .px_rtn)

    df_vec = dep._group_corr(df_prep, "signal", "px_rtn").set_index("ticker").value
    results.append(_check("Vectorized Pearson matches pandas corr", np.allclose(df_vec.loc[df_pd.index].values, df_pd.values)))

    df_mono = df.assign(signal = lambda x: np.exp(x.signal))
    sp_raw  = dep.measure_dependence(df, "signal", methods = ("spearman", "pearson"), vol_norm = False)
    sp_mono = dep.measure_dependence(df_mono, "signal", methods = ("spearman", "pearson"), vol_norm = False)
    sp_same = np.allclose(sp_raw.query("method == 'spearman'").value.values, sp_mono.query("method == 'spearman'").value.values)
    pe_diff = not np.allclose(sp_raw.query("method == 'pearson'").value.values, sp_mono.query("method == 'pearson'").value.values)
    results.append(_check("Spearman invariant to monotone transform, Pearson not", sp_same and pe_diff))

    from scipy.stats import pearsonr
    df_t0  = df_prep.loc[lambda x: x.ticker == "tick0"]
    p_ref  = pearsonr(df_t0.signal, df_t0.px_rtn).pvalue
    p_mine = df_lag1.set_index("ticker").loc["tick0", "pvalue"]
    results.append(_check("Pearson p-value matches scipy pearsonr", np.isclose(p_ref, p_mine)))

    df_cmp  = dep.compare_to_benchmark(df, "signal", "benchmark", methods = ("pearson",), vol_norm = False)
    df_swap = dep.compare_to_benchmark(df, "benchmark", "signal", methods = ("pearson",), vol_norm = False)
    results.append(_check("Strong signal vs weak benchmark gives delta > 0", (df_cmp.delta > 0).all()))
    results.append(_check("Weak signal vs strong benchmark gives delta < 0", (df_swap.delta < 0).all()))

    df_nan    = df.assign(benchmark = lambda x: np.where(np.arange(len(x)) % 10 == 0, np.nan, x.benchmark))
    df_cmpnan = dep.compare_to_benchmark(df_nan, "signal", "benchmark", methods = ("pearson",), vol_norm = False)
    results.append(_check("Benchmark NaNs drop the same rows for both measures", (df_cmpnan.nobs < df_cmp.nobs).all()))

    df_vprep, _ = dep._prep_dependence(df, "signal", vol_norm = True, vol_window = 100, vol_lag = 1)
    vol_check   = (df
        .loc[lambda x: x.ticker == "tick0"]
        .set_index("date")
        .px_rtn
        .ewm(span = 100, adjust = False)
        .std()
        .shift(1))

    df_v0 = df_vprep.loc[lambda x: x.ticker == "tick0"].set_index("date")
    results.append(_check("vol_norm divides by the lagged ewm std", np.allclose(df_v0.rtn_vol.values, vol_check.loc[df_v0.index].values)))

    rng    = np.random.default_rng(7)
    n_mi   = 4_000
    x_g    = rng.normal(size = n_mi)
    y_g    = 0.5 * x_g + np.sqrt(1 - 0.5 ** 2) * rng.normal(size = n_mi)
    mi_g   = dep._mi(x_g, y_g, random_state = 0)
    mi_th  = -0.5 * np.log(1 - 0.5 ** 2)
    results.append(_check("MI on Gaussian data matches -0.5 ln(1 - rho^2)", abs(mi_g - mi_th) < 0.03))
    results.append(_check("MI value_corr recovers rho on Gaussian data", abs(dep._mi_to_corr(mi_g) - 0.5) < 0.05))

    x_i   = rng.normal(size = 2_000)
    y_i   = rng.normal(size = 2_000)
    mi_i  = dep._mi(x_i, y_i, random_state = 0)
    p_i   = dep._mi_permutation(x_i, y_i, mi_i, n_permutations = 50, random_state = 0)
    results.append(_check("MI under independence is near zero and not significant", (mi_i < 0.02) and (p_i > 0.05)))

    x_n   = rng.normal(size = 2_000)
    y_n   = x_n ** 2 + 0.5 * rng.normal(size = 2_000)
    mi_n  = dep._mi(x_n, y_n, random_state = 0)
    p_n   = dep._mi_permutation(x_n, y_n, mi_n, n_permutations = 50, random_state = 0)
    rho_n = np.corrcoef(x_n, y_n)[0, 1]
    results.append(_check("Non-linear: Pearson near zero, MI positive and significant", (abs(rho_n) < 0.1) and (mi_n > 0.1) and (p_n < 0.05)))

    mi_a = dep.measure_dependence(df, "signal", methods = ("mi",), vol_norm = False, random_state = 1)
    mi_b = dep.measure_dependence(df, "signal", methods = ("mi",), vol_norm = False, random_state = 1)
    results.append(_check("Same random_state gives identical MI", np.allclose(mi_a.value.values, mi_b.value.values)))
    results.append(_check("MI rows have NaN tstat and pvalue without permutations", mi_a.tstat.isna().all() and mi_a.pvalue.isna().all()))

    try:
        dep.measure_dependence(df, "signal", methods = ("not_a_method",))
        bad_ok = False
    except ValueError:
        bad_ok = True

    results.append(_check("Unknown method raises ValueError", bad_ok))

    df_all   = dep.compare_to_benchmark(df, "signal", "benchmark", vol_norm = False, random_state = 0)
    df_sum_c = dep.summarize_dependence(df_all)
    df_sum_m = dep.summarize_dependence(dep.measure_dependence(df, "signal", vol_norm = False, random_state = 0))
    sum_ok   = (
        (set(df_sum_c.method) == {"pearson", "spearman", "mi"}) and
        df_sum_c.share_beat.between(0, 1).all() and
        df_sum_m.query("method == 'mi'").share_sig.isna().all() and
        df_sum_m.query("method == 'pearson'").share_sig.between(0, 1).all())

    results.append(_check("summarize_dependence for both output types", sum_ok))

    df_big = _simulate_dependence_data(n_groups = 52, n_obs = 6_000, seed = 3)
    start  = time.time()
    dep.compare_to_benchmark(df_big, "signal", "benchmark", methods = ("pearson", "spearman"), vol_norm = True)
    t_corr = time.time() - start

    start  = time.time()
    dep.compare_to_benchmark(df_big, "signal", "benchmark", methods = ("mi",), vol_norm = True, random_state = 0)
    t_mi   = time.time() - start

    print("\nTiming (52 groups x 6,000 rows, signal and benchmark)")
    print("    pearson + spearman: {:.2f}s".format(t_corr))
    print("    mi (no permutations): {:.2f}s".format(t_mi))

    print("\n{} / {} checks passed".format(sum(results), len(results)))

if __name__ == "__main__": main()
