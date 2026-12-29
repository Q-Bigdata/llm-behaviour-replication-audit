
# Census sampling rule (fixed before screening results were inspected)
import numpy as np, pandas as pd
SEED = 20261018
def draw_census(included: pd.DataFrame, cap=120, n_target=100, seed=SEED):
    """If included <= cap take all; else proportional stratified random sample by primary_domain."""
    if len(included) <= cap:
        return included.copy().assign(census_rule="all_included_n<=120")
    rng = np.random.default_rng(seed)
    shares = included.primary_domain.value_counts(normalize=True)
    alloc = (shares * n_target).round().astype(int)
    while alloc.sum() != n_target:  # largest-remainder adjustment
        diff = n_target - alloc.sum(); rem = (shares * n_target) - alloc
        k = rem.idxmax() if diff > 0 else rem.idxmin(); alloc[k] += 1 if diff > 0 else -1
    parts = [g.iloc[rng.choice(len(g), alloc[d], replace=False)] for d, g in included.groupby("primary_domain")]
    return pd.concat(parts).assign(census_rule="stratified_proportional_seed20261018")
