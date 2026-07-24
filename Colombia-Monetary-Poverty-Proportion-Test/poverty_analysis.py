"""
Reusable helpers for the one-sample monetary-poverty proportion test.
=====================================================================

Research question
-----------------
    Is the proportion of Colombian people in monetary poverty equal to the
    official poverty rate reported by DANE?

Design
------
    For each person the outcome is binary:

        Not poor = 0
        Poor     = 1

    so the monetary-poverty incidence is a population proportion ``p``.  DANE
    publishes an *official* national poverty rate, which we treat as the fixed
    population benchmark ``p0``.  We then take a well-defined **sample** of
    Colombians (a geographic domain such as the 13 main cities and their
    metropolitan areas) and ask whether that sample's poverty proportion equals
    the official national rate.

        H0: p = p0   (sample poverty proportion equals the official DANE rate)
        H1: p != p0  (it differs)                two-sided, alpha = 0.05

    Test statistic (large-sample / score z-test for one proportion):

                 p_hat - p0
        z = --------------------- ,     p_hat = x / n
             sqrt( p0(1-p0) / n )

    Reject H0 at level alpha when the two-sided p-value 2*P(Z >= |z|) < alpha.
    An exact binomial test is reported as a cross-check.

Data (DANE, "Incidencia de la Pobreza Monetaria", 2012-2025)
------------------------------------------------------------
    Two CSVs, ``;``-separated, one row per geographic domain:

    * ``..._porcentaje_...csv`` -> poverty **incidence rate** (%), decimal comma.
    * ``..._miles_...csv``      -> number of **poor people** in thousands,
      European thousands separator ('.'), e.g. "17.938" -> 17,938 thousand.

    The domain population base is recovered as ``poor / (rate/100)``.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint


DEFAULT_BENCHMARK_DOMAIN = "Nacional"
DEFAULT_YEAR = 2025
ALPHA = 0.05


# --------------------------------------------------------------------------- #
# Parsing / loading
# --------------------------------------------------------------------------- #
def _pct_to_float(cell: str) -> float:
    """'41,0' -> 41.0 (percentage with a decimal comma)."""
    return float(str(cell).strip().replace(",", "."))


def _thousands_to_int(cell: str) -> int:
    """'17.938' -> 17938 ; '4649' -> 4649  (value is a count in *thousands*)."""
    return int(str(cell).strip().replace(".", "").replace(" ", ""))


def load_data(pct_path: str, miles_path: str) -> pd.DataFrame:
    """Return a tidy long DataFrame with one row per (domain, year).

    Columns
    -------
    domain, year, rate_pct, poor_thousands, population_thousands,
    poor_persons, population_persons, p_hat
    """
    # dtype=str keeps the original text so the European thousands separator
    # ('.') is never misread as a decimal point (e.g. "4704" must stay 4704,
    # not become the float 4704.0 whose string form loses the separator logic).
    pct = pd.read_csv(pct_path, sep=";", encoding="utf-8-sig", dtype=str)
    miles = pd.read_csv(miles_path, sep=";", encoding="utf-8-sig", dtype=str)

    pct = pct.rename(columns={pct.columns[0]: "domain"})
    miles = miles.rename(columns={miles.columns[0]: "domain"})

    year_cols = [c for c in pct.columns if c != "domain"]

    pct_long = pct.melt(id_vars="domain", value_vars=year_cols,
                        var_name="year", value_name="rate_pct")
    miles_long = miles.melt(id_vars="domain", value_vars=year_cols,
                            var_name="year", value_name="poor_thousands")

    pct_long["rate_pct"] = pct_long["rate_pct"].map(_pct_to_float)
    miles_long["poor_thousands"] = miles_long["poor_thousands"].map(_thousands_to_int)

    df = pct_long.merge(miles_long, on=["domain", "year"])
    df["year"] = df["year"].astype(int)

    # Recover the population base of each domain from poor count and rate.
    df["population_thousands"] = df["poor_thousands"] / (df["rate_pct"] / 100.0)
    df["poor_persons"] = (df["poor_thousands"] * 1_000).round().astype(int)
    df["population_persons"] = (df["population_thousands"] * 1_000).round().astype(int)
    df["p_hat"] = df["poor_persons"] / df["population_persons"]

    return df.sort_values(["domain", "year"]).reset_index(drop=True)


def official_rate(df: pd.DataFrame, year: int = DEFAULT_YEAR,
                  domain: str = DEFAULT_BENCHMARK_DOMAIN) -> float:
    """The official DANE poverty rate (as a proportion) used as the benchmark p0."""
    row = df[(df["domain"] == domain) & (df["year"] == year)]
    if row.empty:
        raise ValueError(f"No row for domain={domain!r}, year={year}")
    return float(row["rate_pct"].iloc[0]) / 100.0


# --------------------------------------------------------------------------- #
# The test
# --------------------------------------------------------------------------- #
@dataclass
class PropTestResult:
    label: str
    n: int
    x: int
    p_hat: float
    p0: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float
    exact_p_value: float
    reject: bool


def one_sample_proportion_test(x: int, n: int, p0: float, label: str = "",
                               alpha: float = ALPHA,
                               alternative: str = "two-sided") -> PropTestResult:
    """Classic one-sample z-test for a proportion (score SE under H0)."""
    p_hat = x / n

    # z-test using the H0 standard error (prop_var=p0): the textbook statistic.
    z, p_value = proportions_ztest(count=x, nobs=n, value=p0,
                                   alternative=alternative, prop_var=p0)

    # Companion two-sided Wilson confidence interval for p.
    ci_low, ci_high = proportion_confint(x, n, alpha=alpha, method="wilson")

    exact = stats.binomtest(x, n, p=p0, alternative="two-sided")

    return PropTestResult(
        label=label, n=int(n), x=int(x), p_hat=float(p_hat), p0=float(p0),
        z=float(z), p_value=float(p_value),
        ci_low=float(ci_low), ci_high=float(ci_high),
        exact_p_value=float(exact.pvalue),
        reject=bool(p_value < alpha),
    )


def test_all_domains(df: pd.DataFrame, year: int = DEFAULT_YEAR,
                     benchmark_domain: str = DEFAULT_BENCHMARK_DOMAIN,
                     alpha: float = ALPHA) -> pd.DataFrame:
    """Run the two-sided test for every sampled domain vs the official benchmark."""
    p0 = official_rate(df, year=year, domain=benchmark_domain)
    rows = []
    year_df = df[df["year"] == year]
    for _, r in year_df.iterrows():
        res = one_sample_proportion_test(
            x=int(r["poor_persons"]), n=int(r["population_persons"]),
            p0=p0, label=r["domain"], alpha=alpha)
        d = asdict(res)
        d["is_benchmark"] = (r["domain"] == benchmark_domain)
        rows.append(d)
    cols = ["label", "is_benchmark", "x", "n", "p_hat", "p0",
            "z", "p_value", "exact_p_value", "ci_low", "ci_high", "reject"]
    return pd.DataFrame(rows)[cols]
