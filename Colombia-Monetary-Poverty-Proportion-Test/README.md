# One-sample proportion test — Monetary poverty in Colombia

**Research question**

> Is the proportion of Colombian people in monetary poverty **equal** to the official poverty rate reported by DANE?

Each person is a binary outcome (`not poor = 0`, `poor = 1`), so the monetary-poverty
incidence is a population proportion `p`. DANE publishes an *official* national poverty
rate, which we treat as the fixed population benchmark `p0`. We take a well-defined
**sample** of Colombians (a geographic domain) and test whether its poverty proportion
equals the official national rate — a **one-sample population proportion test**.

```
H0: p = p0      (sample poverty proportion equals the official DANE rate)
H1: p != p0     (it differs)                    two-sided, alpha = 0.05
```

Test statistic (large-sample score z-test):

```
z = (p_hat - p0) / sqrt( p0 (1 - p0) / n ) ,   p_hat = x / n
```

Reject `H0` when the two-sided p-value `2 * P(Z >= |z|) < alpha`. An exact binomial test
is reported as a cross-check.

## Data

DANE, *Incidencia de la Pobreza Monetaria — Grandes Dominios* (2012–2025). Two
`;`-separated files (one row per geographic domain), included in `data/`:

| File | Content |
|------|---------|
| `data/pobreza_monetaria_porcentaje_2012_2025.csv` | poverty **incidence rate** (%), decimal comma (`41,0`) |
| `data/pobreza_monetaria_miles_2012_2025.csv` | number of **poor people** in *thousands*, European thousands separator (`17.938` = 17,938 thousand) |

The **population base** of each domain is recovered as `poor / (rate/100)`, so poverty
incidence can be written as a proportion `x / n` of an integer number of people. The
recovered national base is ≈ 51.6 million (matches Colombia's population — a sanity check).

- **Benchmark** `p0` = official DANE **national** rate for 2025 = **28.0%**.
- **Primary sample** = `13 ciudades y A.M.` (the 13 main cities and metro areas).
- Robustness: the test is repeated for every domain.

## Files

| File | Description |
|------|-------------|
| `poverty_proportion_test.ipynb` | Main notebook — narrative, test, table, plot (with executed outputs) |
| `poverty_analysis.py` | Reusable data-loading and test helpers imported by the notebook |
| `poverty_proportion.png` | Domain poverty proportions vs the national benchmark |
| `data/` | The two source DANE CSVs |

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
jupyter notebook poverty_proportion_test.ipynb
# or re-execute headless:
jupyter nbconvert --to notebook --execute --inplace poverty_proportion_test.ipynb
```

## Result (2025)

| Domain (sample)                     | p_hat | p0    | z       | p-value | Decision  |
|-------------------------------------|-------|-------|---------|---------|-----------|
| 13 ciudades y A.M.                  | 20.6% | 28.0% | −787.6  | ~0      | Reject H0 |
| Cabeceras                           | 24.6% | 28.0% | −477.9  | ~0      | Reject H0 |
| Otras cabeceras                     | 30.1% | 28.0% | +192.4  | ~0      | Reject H0 |
| Centros poblados y rural disperso   | 39.5% | 28.0% | +878.7  | ~0      | Reject H0 |
| Nacional (benchmark)                | 28.0% | 28.0% | ~0      | ~1      | Fail to reject |

**Answer: No.** For the primary sample and for every domain, we **reject `H0`**: no
sampled subpopulation's monetary-poverty proportion equals the official national rate of
28.0%. Urban Colombia (big cities, `Cabeceras`) is significantly *less* poor; rural
Colombia (`Centros poblados y rural disperso`) is significantly *poorer*.

> **Caveat — huge `n`.** These are population-level DANE estimates (`n` in the tens of
> millions), so the z-test is extremely powerful and flags even tiny departures from `p0`
> as significant. The significance here reflects genuine structural gaps (urban vs rural),
> not sampling noise. The `Nacional` row equals `p0` by construction and correctly does
> not reject.

See `poverty_proportion.png` for the visual summary.
