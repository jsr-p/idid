"""
Constructs outcome evolution plot of paper.
"""

import numpy as np

from idid.plotting import plot_evolution_panel_rc, summarize_evolution
from idid.sim import sim_stag_panel, sim_stag_rc

np.random.seed(2026)
n = 10_000
E_cohorts = [0, 2, 3, 4, 5]
T = max(E_cohorts)
df_panel = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts, confounded=True)
gp_panel = summarize_evolution(df_panel)

# RC
df_rc = sim_stag_rc(n=n, T=T, E_cohorts=E_cohorts, confounded=True)
gp_rc = summarize_evolution(df_rc)


plot_evolution_panel_rc(
    gp_panel,
    gp_rc,
    fig_path="output/evolution.pdf",
    include_bands=True,
)
