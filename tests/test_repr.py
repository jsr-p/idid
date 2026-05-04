import idid
from idid.sim import sim_stag_panel


def test_result_repr_is_compact_and_printable():
    n = 500
    E_cohorts = [0, 2, 3, 4]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)

    res = idid.estimate(
        df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        control="never",
        covariates=["X"],
        method="dr",
        balanced=True,
        verbose=False,
    )
    agg = idid.agg_latt(res, method="dynamic", complier_weighted=True)

    res_repr = repr(res)
    agg_repr = repr(agg)

    assert "IDidResult" in res_repr
    assert "DataFrame" in res_repr
    assert "ndarray" in res_repr

    assert "AggLattResult" in agg_repr
    assert "DataFrame" in agg_repr
    assert "overall_latt=" in agg_repr
