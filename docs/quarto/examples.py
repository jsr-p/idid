# %% [markdown]
# ---
# format: gfm
# title: Examples
# ---

# %% [markdown]
# This page collects a few slightly less standard use cases that build on the
# main workflow from the quickstart and aggregation pages.
#
# %% [markdown]
# ## Custom Group Aggregation
#
# You can aggregate cohorts into custom groups by passing a `custom_map` to
# `agg_latt(..., method="cohort_custom")`.

# %%
# | echo: false
import numpy as np

np.random.seed(2)

# %%
# | echo: true
import idid

df = idid.sim_stag_panel(
    n=10_000,
    T=5,
    E_cohorts=[0, 2, 3, 4, 5],
)

res = idid.estimate(
    df,
    cohort="E",
    time="t",
    outcome="Y_t",
    treatment="D_t",
    unit="id",
    covariates=["X"],
    control="never",
    method="dr",
    balanced=True,
    verbose=False,
)

custom_map = {
    2: "2-3",
    3: "2-3",
    4: "4-5",
    5: "4-5",
}

agg = idid.agg_latt(
    res,
    method="cohort_custom",
    agg_kwargs={"custom_map": custom_map},
)
agg.summary()

# %% [markdown]
# Compare that to:

# %%
# | echo: true

agg = idid.agg_latt(res, method="cohort")
agg.summary()

# %% [markdown]
# ---
#
# ## Group Difference Aggregation
#
# To estimate differences between two groups, estimate the cohort-time LATTs
# within each group and then call `group_diff_idid`.
# The true difference between the groups equals $1/2$ for all $(e, t)$.

# %%
# | echo: false
np.random.seed(27)


# %%
# | echo: true

import polars as pl

from idid.aggregate import group_diff_idid
from idid.plotting import plot_agg, plot_evolution_groups, summarize_evolution

df = idid.sim_stag_panel(
    n=20_000,
    T=4,
    E_cohorts=[0, 2, 3, 4],
    confounded=True,
    with_group=True,
)
print(df.head())

# %%
# | echo: true

gp0 = summarize_evolution(df.filter(pl.col("F").eq(0)))
gp1 = summarize_evolution(df.filter(pl.col("F").eq(1)))
fig, ax = plot_evolution_groups(
    gp0,
    gp1,
    include_bands=True,
)

# %%
# | echo: true

ests = {}
for f in [0, 1]:
    res = idid.estimate(
        df.filter(pl.col("F").eq(f)).with_columns(
            id=pl.lit("M" if f == 0 else "F") + pl.col("id").cast(pl.Utf8),
        ),
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dr",
        balanced=True,
        verbose=False,
    )
    ests[f] = res

diff = group_diff_idid(ests[1], ests[0])

print(diff.estimates)
diff.summary()

# %% [markdown]
# Aggregated dynamic effects:

# %%
# | echo: true

agg = idid.agg_latt(diff, method="dynamic")
agg.summary()

# %%
# | echo: true

fig, ax = plot_agg([agg])

# %%
# | echo: true

agg_diff = idid.agg_latt(diff, method="dynamic", boot=True)
agg_diff.summary()

# %% [markdown]
# Compare that to:

# %%
# | echo: true

agg0 = idid.agg_latt(ests[0], method="dynamic", boot=True)
agg0.summary()

# %%
# | echo: true

agg1 = idid.agg_latt(ests[1], method="dynamic", boot=True)
agg1.summary()

# %% [markdown]
# We can plot the three aggregated objects:

# %%
# | echo: true

fig, ax = plot_agg(
    [agg0, agg1, agg_diff],
    labels=[
        "F = 0",
        "F = 1",
        "Group Difference",
    ],
)

# %% [markdown]
# ---
#
# ## Introspection of estimates
#
# The implementation allows for inspection of specific $LATT(e, t)$ estimates.
# After calling `idid.estimate`, the cell-level results are stored in the
# `latts` dictionary of the returned object. This is useful when you want to
# inspect one particular effect and see which treated and control observations
# entered that comparison.

# %%
# | echo: true
from idid._types import FailedLATT
from idid.estimators import get_controls

res = idid.estimate(
    idid.sim_stag_panel(
        n=10_000,
        T=5,
        E_cohorts=[2, 3, 4, 5],
    ),
    cohort="E",
    time="t",
    outcome="Y_t",
    treatment="D_t",
    unit="id",
    covariates=["X"],
    control="notyet",
    method="dr",
    balanced=True,
    verbose=False,
)

e = 2
t = 3
latt = res.latts[(e, t)]
if isinstance(latt, FailedLATT):
    raise ValueError("Failed LATT estimation")

print(latt)

# %% [markdown]
# Each `LATT` object stores the underlying unit-period ids used for that
# comparison. In the `ids` data frame, `E = 1` denotes treated observations and
# `E = 0` denotes controls.

# %%
# | echo: true

print(latt.ids.head())
print(latt.ids["E"].value_counts())

# %% [markdown]
# A small helper returns the control units for a given `LATT` object and
# `IDidResult`.

# %%
# | echo: true
controls = get_controls(latt, res).sort("id")
print(controls.head())

# %%
# | echo: true

print(f"#Controls = {controls.shape[0]}")
print(controls[res.dp.e_col].value_counts().sort(res.dp.e_col))

# %% [markdown]
# I.e. the not-yet-exposed controls for $\hat{LATT}(2, 3)$ are evenly
# distributed across the cohorts $E \in \{4, 5\}$.
