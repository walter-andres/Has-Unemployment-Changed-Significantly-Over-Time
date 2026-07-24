# One-sample proportion test — Informal employment in Colombia

**Question:** Is the proportion of informal workers in Colombia greater than 50%?

Each employed person is a binary outcome (`Formal = 0`, `Informal = 1`), so the
informality rate is a population proportion `p`. We test it with a **one-sample
proportion z-test**.

```
H0: p = 0.50      (informality is at most half)
Ha: p > 0.50      (informality is the majority)         one-sided, alpha = 0.05
```

Test statistic:

```
z = (p_hat - p0) / sqrt( p0 (1 - p0) / n ) ,   p0 = 0.50
```

Reject `H0` when the one-sided p-value `P(Z >= z) < alpha`. An exact binomial
test is reported as a cross-check.

## Data

DANE "Total nacional" monthly series (employed / formal / informal),
Jan-2021 .. May-2026. Values are in thousands of persons and use the European
thousands separator (`19.106` = 19,106 thousand); the script parses this
automatically.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python proportion_test.py
```

## Result

| Test                | p_hat  | z       | p-value | Decision       |
|---------------------|--------|---------|---------|----------------|
| Latest (May-2026)   | 54.28% | 424.6   | ~0      | Reject H0      |
| Pooled (all months) | 56.83% | 5227.8  | ~0      | Reject H0      |

The informality rate is above 50% in **all 65 months** (min 54.19%, mean 56.91%,
max 61.57%). We reject `H0`: the proportion of informal workers in Colombia is
**significantly greater than 50%**.

> Caveat: these are population-level estimates (n in the millions), so the z-test
> is extremely powerful and flags any true departure from 50%. The substantive
> takeaway is that informality is consistently the majority of employment.

See `informality_rate.png` for the monthly rate vs the 50% threshold.
