"""
One-sample proportion test
===========================

Research question
-----------------
    Is the proportion of informal workers in Colombia greater than 50%?

Design
------
    The outcome for each employed person is binary:
        Formal worker   = 0
        Informal worker = 1
    so the informality rate is a population proportion p, and the question is a
    one-sided, one-sample test about that proportion.

        H0: p = 0.50   (informality is at most half of the employed population)
        Ha: p > 0.50   (informality is the majority)

    Test statistic (large-sample normal / Wald-score z-test):

                 p_hat - p0
        z = --------------------- ,     with p0 = 0.50
             sqrt( p0(1-p0) / n )

    We reject H0 at level alpha if the one-sided p-value = P(Z >= z) < alpha.
    An exact binomial test is reported as a cross-check.

Data
----
    DANE "Total nacional" monthly series (population employed / formal / informal),
    Jan-2021 .. May-2026. Values in the file are in *thousands* of persons and use
    the European thousands separator ('.'), e.g. "19.106" -> 19,106 thousand.
"""

from __future__ import annotations

import os
# keep matplotlib's cache inside the project (default ~/.matplotlib is not writable);
# must be set BEFORE matplotlib is imported.
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"),
)

from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CSV_PATH = (
    "/Users/walter/Library/Mobile Documents/com~apple~CloudDocs/"
    "UnicoWalterAndres/DataSets/colombia_labor_market_by_formal_informal.csv"
)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

P0 = 0.50          # hypothesized proportion
ALPHA = 0.05       # significance level
ALT = "larger"     # one-sided alternative: Ha: p > p0


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
MONTHS_ES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
             "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def _to_thousands(cell: str) -> float | None:
    """Convert a raw cell like ' \\t7.692 ' into a number of thousands (7692)."""
    cell = cell.strip().replace("\t", "").replace(" ", "")
    if not cell:
        return None
    # '.' is a thousands separator in this file -> remove it.
    cell = cell.replace(".", "")
    try:
        return float(cell)
    except ValueError:
        return None


def load_series(path: str):
    """Return tidy arrays: labels, total, formal, informal (all in *persons*)."""
    with open(path, "r", encoding="utf-8-sig") as fh:
        lines = fh.read().splitlines()

    def row(name: str) -> list[float | None]:
        for ln in lines:
            if ln.split(";")[0].strip().lower().startswith(name.lower()):
                return [_to_thousands(c) for c in ln.split(";")[1:]]
        raise ValueError(f"Row '{name}' not found")

    total_row = row("Poblaci")     # "Población ocupada"
    formal_row = row("Formal")
    informal_row = row("Informal")

    # Build month/year labels. Years start at 2021 and advance every 12 columns.
    labels, total, formal, informal = [], [], [], []
    for i, (t, f, inf) in enumerate(zip(total_row, formal_row, informal_row)):
        if inf is None or f is None:
            continue
        year = 2021 + i // 12
        month = MONTHS_ES[i % 12]
        labels.append(f"{month}-{year}")
        # values are in thousands -> convert to persons
        total.append((t if t is not None else f + inf) * 1000.0)
        formal.append(f * 1000.0)
        informal.append(inf * 1000.0)

    return (labels,
            np.array(total),
            np.array(formal),
            np.array(informal))


# --------------------------------------------------------------------------- #
# The test
# --------------------------------------------------------------------------- #
@dataclass
class PropTestResult:
    label: str
    n: int
    x: int
    p_hat: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float
    reject: bool


def one_sample_proportion_test(x: int, n: int, label: str,
                               p0: float = P0, alpha: float = ALPHA,
                               alternative: str = ALT) -> PropTestResult:
    """One-sample z-test for a proportion (score-based standard error under H0)."""
    p_hat = x / n

    # statsmodels z-test using the H0 standard error (prop_var=p0) -> the classic
    # textbook one-sample proportion z-test.
    z, p_value = proportions_ztest(count=x, nobs=n, value=p0,
                                   alternative=alternative, prop_var=p0)

    # One-sided (lower) Wald confidence bound is the natural companion of Ha: p>p0.
    ci_low, ci_high = proportion_confint(x, n, alpha=2 * alpha, method="wilson")

    return PropTestResult(
        label=label, n=int(n), x=int(x), p_hat=p_hat,
        z=float(z), p_value=float(p_value),
        ci_low=float(ci_low), ci_high=float(ci_high),
        reject=bool(p_value < alpha),
    )


def print_result(r: PropTestResult, p0: float = P0, alpha: float = ALPHA):
    exact = stats.binomtest(r.x, r.n, p=p0, alternative="greater")
    print(f"\n=== One-sample proportion test — {r.label} ===")
    print(f"  H0: p = {p0:.2f}   vs   Ha: p > {p0:.2f}   (alpha = {alpha})")
    print(f"  Informal (successes) x = {r.x:,}")
    print(f"  Employed (trials)    n = {r.n:,}")
    print(f"  Sample proportion  p_hat = {r.p_hat:.4f}  ({100*r.p_hat:.2f}%)")
    print(f"  z statistic              = {r.z:,.2f}")
    print(f"  one-sided p-value        = {r.p_value:.3e}")
    print(f"  {100*(1-2*alpha):.0f}% two-sided Wilson CI = "
          f"[{r.ci_low:.4f}, {r.ci_high:.4f}]")
    print(f"  exact binomial p-value   = {exact.pvalue:.3e}")
    verdict = "REJECT H0" if r.reject else "fail to reject H0"
    print(f"  Decision: {verdict} "
          f"-> informality {'IS' if r.reject else 'is NOT'} "
          f"significantly greater than {100*p0:.0f}%.")


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def make_plot(labels, informal, total, out_path: str):
    rate = informal / total
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(x, 100 * rate, color="#c0392b", lw=2, label="Informality rate")
    ax.axhline(50, color="#2c3e50", ls="--", lw=1.5, label="H0: p = 50%")
    ax.fill_between(x, 50, 100 * rate, where=(rate >= 0.5),
                    color="#c0392b", alpha=0.12)

    ax.set_title("Colombia — Monthly informal-employment rate vs 50% threshold",
                 fontsize=13, weight="bold")
    ax.set_ylabel("% of employed population that is informal")
    step = 3
    ax.set_xticks(x[::step])
    ax.set_xticklabels(labels[::step], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(45, 65)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"\nPlot saved to: {out_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    labels, total, formal, informal = load_series(CSV_PATH)

    print("#" * 70)
    print("  IS THE PROPORTION OF INFORMAL WORKERS IN COLOMBIA > 50%?")
    print("  One-sample proportion z-test")
    print("#" * 70)
    print(f"\nPeriod: {labels[0]} .. {labels[-1]}  ({len(labels)} months)")

    # ---- Primary test: latest available month -------------------------------
    i = len(labels) - 1
    latest = one_sample_proportion_test(
        x=int(round(informal[i])), n=int(round(total[i])),
        label=f"latest month ({labels[i]})")
    print_result(latest)

    # ---- Robustness: pooled over the whole period ---------------------------
    pooled = one_sample_proportion_test(
        x=int(round(informal.sum())), n=int(round(total.sum())),
        label="pooled over all months")
    print_result(pooled)

    # ---- How often is the monthly rate above 50%? ---------------------------
    rate = informal / total
    n_above = int((rate > 0.5).sum())
    print(f"\nMonths with informality > 50%: {n_above} / {len(rate)} "
          f"(min={100*rate.min():.2f}%, mean={100*rate.mean():.2f}%, "
          f"max={100*rate.max():.2f}%)")

    # ---- Caveat -------------------------------------------------------------
    print(
        "\nNote: these are DANE population-level estimates (millions of persons),\n"
        "so n is huge and the z-test is extremely powerful — any true departure\n"
        "from 50% is flagged as significant. The substantive finding is that the\n"
        "informality rate sits well above 50% in every month observed."
    )

    make_plot(labels, informal, total, os.path.join(OUT_DIR, "informality_rate.png"))


if __name__ == "__main__":
    main()
