import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, LogisticRegression

import idid
from idid.aggregate import group_diff_idid
from idid._types import FailedLATT
from idid.dmlidid import (
    latt_dml_panel,
    latt_dml_rc,
)
from idid.dridid import (
    ParamsPanel,
    ParamsRc,
    latt_dr_panel,
    latt_dr_panel_csa,
    latt_dr_rc,
    latt_dr_rc_csa,
)
from idid.estimators import (
    CohortTimePair,
    _get_params_period,
    estimate,
    latt_et_panel,
    latt_et_rc,
)
from idid.sim import (
    sim_stag_panel,
    sim_stag_rc,
    sim_toy_binary_rc,
)
from idid.utils import pull


def test_group_diff():
    balanced = False
    seed = 0
    method = "dr"
    control = "never"
    n = 10_000
    E_cohorts = [0, 2, 3, 4]
    T = 4
    np.random.seed(seed)
    estimates = []
    df = sim_stag_panel(
        n=n,
        T=T,
        E_cohorts=E_cohorts,
        confounded=True,
        onesided=True,
        with_group=True,
        include_extras=True,
    )
    covariates = ["X"]
    ests = dict()
    for f in [0, 1]:
        res = idid.estimate(
            df.filter(pl.col("F").eq(f)),
            cohort="E",
            time="t",
            outcome="Y_t",
            treatment="D_t",
            covariates=covariates,
            unit="id",
            control=control,
            method=method,
            balanced=balanced,
            verbose=False,
        )
        ests[f] = res
    print(group_diff_idid(ests[1], ests[0]).estimates)


def test_dml(capsys):
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    dml_kwargs = {
        "nfolds": 2,
        "m_m": LinearRegression(),
        "g_m": LogisticRegression(),
        "p_m": LogisticRegression(),
    }
    for balanced, sim_fn in [
        (True, sim_stag_panel),
        (False, sim_stag_rc),
    ]:
        df = sim_fn(n=n, T=T, E_cohorts=E_cohorts)
        res = idid.estimate(
            df,
            cohort="E",
            time="t",
            outcome="Y_t",
            treatment="D_t",
            unit="id",
            control="never",
            covariates=["X"],
            method="dml",
            dml_kwargs=dml_kwargs,
            balanced=balanced,
            verbose=False,
        )

        assert res.estimates.height > 0
        assert res.estimates["latt"].is_nan().not_().all()
        assert np.isfinite(res.IFs).all()
        assert np.isfinite(res.IFs_aet).all()
        extras = [
            latt.extra
            for latt in res.latts.values()
            if getattr(latt, "extra", None) is not None
        ]
        assert extras
        assert extras[0]["nfolds"] == 2
        assert extras[0]["m_m"] == "LinearRegression"
        assert extras[0]["g_m"] == "LogisticRegression"
        assert extras[0]["p_m"] == "LogisticRegression"

        res.summary()
        out = capsys.readouterr().out
        assert "Estimation Method: Double Machine Learning" in out
        assert "DML nuisance models:" in out
        assert "DML cross-fitting folds: 2" in out


def test_dml_ratio_if_identity_panel_and_rc():
    dml_kwargs = {
        "nfolds": 2,
        "m_m": LinearRegression(),
        "g_m": LogisticRegression(),
        "p_m": LogisticRegression(),
    }
    pr = CohortTimePair(e=2, t=3, pt=1)

    panel_df = sim_stag_panel(n=5_000, T=5, E_cohorts=[0, 2, 3, 4, 5])
    panel_params, _ = _get_params_period(
        pr=pr,
        data=panel_df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dml",
        balanced=True,
        verbose=False,
    )
    assert isinstance(panel_params, ParamsPanel)
    out_panel = latt_dml_panel(
        X=panel_params.X,
        E=panel_params.E,
        dY=panel_params.dY,
        D0=panel_params.D0,
        D1=panel_params.D1,
        **dml_kwargs,
    )
    panel_if = (
        out_panel.IF_num - out_panel.latt * out_panel.IF_den
    ) / out_panel.den
    assert np.allclose(out_panel.IF, panel_if)
    assert np.isclose(
        out_panel.se,
        np.sqrt(np.mean(np.square(out_panel.IF)) / out_panel.IF.shape[0]),
    )

    rc_df = sim_stag_rc(n=5_000, T=5, E_cohorts=[0, 2, 3, 4, 5])
    rc_params, _ = _get_params_period(
        pr=pr,
        data=rc_df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dml",
        balanced=False,
        verbose=False,
    )
    assert isinstance(rc_params, ParamsRc)
    out_rc = latt_dml_rc(
        X=rc_params.X,
        E=rc_params.E,
        T=rc_params.T,
        Y=rc_params.Y,
        D=rc_params.D,
        **dml_kwargs,
    )
    rc_if = (out_rc.IF_num - out_rc.latt * out_rc.IF_den) / out_rc.den
    assert np.allclose(out_rc.IF, rc_if)
    assert np.isclose(
        out_rc.se,
        np.sqrt(np.mean(np.square(out_rc.IF)) / out_rc.IF.shape[0]),
    )


def test_dml_rc_dgp2_no_spurious_se_explosion():
    df = sim_toy_binary_rc(
        n=10_000,
        tau=1.0,
        kappa=1.0,
        seed=17,
        ps_on="linear",
        or_on="nonlinear",
        lam=0.5,
    )
    pr = CohortTimePair(e=2, t=2, pt=1)
    params, _ = _get_params_period(
        pr=pr,
        data=df,
        cohort="E",
        time="t",
        outcome="Y",
        treatment="D",
        unit="id",
        covariates=["Z1", "Z2"],
        control="never",
        method="dml",
        balanced=False,
        verbose=False,
    )
    assert isinstance(params, ParamsRc)
    out = latt_dml_rc(
        X=params.X,
        E=params.E,
        T=params.T,
        Y=params.Y,
        D=params.D,
        nfolds=5,
        m_m=LinearRegression(),
        g_m=LogisticRegression(),
        p_m=LogisticRegression(),
    )

    wrong_if = (out.IF_den - out.latt * out.IF_num) / out.num
    wrong_se = np.sqrt(np.mean(np.square(wrong_if)) / wrong_if.shape[0])

    assert out.se < wrong_se
    # This draw used to be about 1.03 with the backward ratio IF.
    assert wrong_se > 1.0


def test_estimate_never_control_requires_zero_cohort():
    df = sim_stag_panel(
        n=500,
        T=4,
        E_cohorts=[0, 2, 3, 4],
    ).filter(pl.col("E") > 0)

    with pytest.raises(
        ValueError,
        match="control='never'.*coded as 0",
    ):
        idid.estimate(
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


def test_estimate_with_renamed_public_columns_and_aggregation():
    df = sim_stag_panel(
        n=2_000,
        T=5,
        E_cohorts=[0, 2, 3, 4, 5],
    ).rename(
        {
            "E": "cohort",
            "t": "time",
            "Y_t": "outcome",
            "D_t": "treatment",
            "id": "unit",
        }
    )

    res = idid.estimate(
        df,
        cohort="cohort",
        time="time",
        outcome="outcome",
        treatment="treatment",
        unit="unit",
        covariates=["X"],
        control="never",
        method="dr",
        balanced=True,
        verbose=False,
    )

    assert res.estimates.height > 0
    assert res.estimates["latt"].is_nan().not_().all()

    agg = idid.agg_latt(res, method="dynamic")
    assert agg.estimates.height > 0
    assert agg.estimates["latt"].is_nan().not_().all()


def test_latt_et_panel_valueerror_returns_failedlatt(monkeypatch):
    df = sim_stag_panel(
        n=500,
        T=5,
        E_cohorts=[0, 2, 3, 4, 5],
    )
    pr = CohortTimePair(e=2, t=3, pt=1)
    res = estimate(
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

    def boom(*args, **kwargs):
        raise ValueError("panel boom")

    monkeypatch.setattr(idid.estimators.dridid, "latt_dr_panel", boom)
    out = latt_et_panel(res.dp, pr, method="dr")

    assert isinstance(out, FailedLATT)
    assert out.g == pr.e
    assert out.t == pr.t
    assert out.reason == "panel boom"


def test_latt_et_rc_valueerror_returns_failedlatt(monkeypatch):
    df = sim_stag_rc(
        n=500,
        T=5,
        E_cohorts=[0, 2, 3, 4, 5],
    )
    pr = CohortTimePair(e=2, t=3, pt=1)
    res = estimate(
        df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dr",
        balanced=False,
        verbose=False,
    )

    def boom(*args, **kwargs):
        raise ValueError("rc boom")

    monkeypatch.setattr(idid.estimators.dridid, "latt_dr_rc", boom)
    out = latt_et_rc(res.dp, pr, method="dr")

    assert isinstance(out, FailedLATT)
    assert out.g == pr.e
    assert out.t == pr.t
    assert out.reason == "rc boom"


def test_rc_dr_accepts_poisson_nuisance_estimator():
    from dataclasses import dataclass

    @dataclass
    class PredRes:
        pred: np.ndarray

    def poisson_oreg(X, Y, b, weights=None):
        y = np.asarray(Y).ravel()
        mask = np.asarray(b).ravel().astype(bool)
        freq_weights = None
        if weights is not None:
            freq_weights = np.asarray(weights).ravel()[mask]
        fit = sm.GLM(
            y[mask],
            X[mask],
            family=sm.families.Poisson(),
            freq_weights=freq_weights,
        ).fit()
        pred = fit.predict(X).reshape(-1, 1)
        return PredRes(pred=pred)

    df = sim_stag_rc(
        n=2_000,
        T=5,
        E_cohorts=[0, 2, 3, 4, 5],
    ).with_columns(
        outcome_count=pl.col("Y_t")
        .sub(pl.col("Y_t").min())
        .round()
        .cast(pl.Int64)
    )

    res = estimate(
        df,
        cohort="E",
        time="t",
        outcome="outcome_count",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dr",
        balanced=False,
        verbose=False,
        num_kwargs={"ns_est": poisson_oreg},
    )

    assert res.estimates.height > 0
    assert res.estimates["latt"].is_nan().not_().all()
    assert res.estimates["se"].is_nan().not_().all()


def test_idid_dml():
    """DR estimator gives same estimates as DML estimator with nfolds=1.

    Likewise, DML estimator with nfolds=1 is the estimating equation estimator.
    """
    from idid.nuisance_estimators import OLS, FastLogit

    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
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
        method="dml",
        dml_kwargs={
            "nfolds": 1,
            "m_m": OLS(),
            "g_m": FastLogit(),
            "p_m": FastLogit(),
        },
        balanced=True,
        verbose=False,
    )
    print(res.estimates)
    res2 = idid.estimate(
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
        den_kwargs={
            "ns_est": idid.nuisance_estimators.logit_oreg,
            "use_levels": True,
        },
    )

    assert np.allclose(
        pull(res.estimates, "latt"),
        pull(res2.estimates, "latt"),
    )


def test_latt_dr_panel_full_matches_latt_dr_panel():
    df = sim_stag_panel(n=5_000, T=5, E_cohorts=[0, 2, 3, 4, 5])
    pr = CohortTimePair(e=2, t=3, pt=1)
    params, _ = _get_params_period(
        pr=pr,
        data=df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dr",
        balanced=True,
        den_kwargs={
            "ns_est": idid.nuisance_estimators.logit_oreg,
            "use_levels": True,
        },
        verbose=False,
    )
    assert isinstance(params, ParamsPanel)

    out = latt_dr_panel_csa(
        params,
        den_kwargs={
            "ns_est": idid.nuisance_estimators.logit_oreg,
            "use_levels": True,
        },
    )
    out_full = latt_dr_panel(
        params,
        den_kwargs={
            "ns_est": idid.nuisance_estimators.logit_oreg,
            "use_levels": True,
        },
    )

    assert np.allclose(out.latt, out_full.latt)
    assert np.allclose(out.se, out_full.se)
    assert np.allclose(out.num, out_full.num)
    assert np.allclose(out.den, out_full.den)
    assert np.allclose(out.IF, out_full.IF)
    assert np.allclose(out.IF_num, out_full.IF_num)
    assert np.allclose(out.IF_den, out_full.IF_den)


def test_latt_dr_rc_full_matches_latt_dr_rc():
    df = sim_stag_rc(n=5_000, T=5, E_cohorts=[0, 2, 3, 4, 5])
    pr = CohortTimePair(e=2, t=3, pt=1)
    params, _ = _get_params_period(
        pr=pr,
        data=df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        covariates=["X"],
        control="never",
        method="dr",
        balanced=False,
        verbose=False,
    )
    assert isinstance(params, ParamsRc)

    out = latt_dr_rc_csa(params)
    out_full = latt_dr_rc(params)

    assert np.allclose(out.latt, out_full.latt)
    assert np.allclose(out.se, out_full.se)
    assert np.allclose(out.num, out_full.num)
    assert np.allclose(out.den, out_full.den)
    assert np.allclose(out.IF, out_full.IF)
    assert np.allclose(out.IF_num, out_full.IF_num)
    assert np.allclose(out.IF_den, out_full.IF_den)


def test_align_latts_ifge():
    """Alignment helper should drop cohorts with no remaining estimates."""
    T = 8
    df = idid.sim_stag_rc(
        n=5_000,
        T=T,
        E_cohorts=[0, 2, 3, 4, 5, 6],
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
        balanced=False,
        verbose=False,
    )
    res.estimates = (
        res.estimates.with_columns(
            # set {LATT(e, t) = nan | E = t}
            pl.when(pl.col("E") == pl.col("t"))
            .then(np.nan)
            .otherwise(pl.col("latt"))
            .alias("latt")
        )
        .with_columns(
            # set latt estimates to nan for E = 2
            pl.when(pl.col("E") == 2)
            .then(np.nan)
            .otherwise(pl.col("latt"))
            .alias("latt")
        )
        .with_columns(
            # set denom estiamte to nan (3, 4)
            pl.when(pl.col("E") == 3, pl.col("t").eq(4))
            .then(np.nan)
            .otherwise(pl.col("denom"))
            .alias("denom")
        )
    )

    from idid.aggregate import (
        Events,
        agg_pars_from_res,
        _ifs_agg_from_ap,
    )

    ap = agg_pars_from_res(res)
    ifs_agg = _ifs_agg_from_ap(ap)
    remaining = sorted(ap.latts["E"].unique().to_list())
    assert 2 not in remaining
    assert ifs_agg.ev.tolist() == [0, *remaining]
    assert ifs_agg.gpc["E"].to_list() == ifs_agg.ev.tolist()
    assert np.allclose(ifs_agg.pe.sum(), ifs_agg.gpc["pg"].sum())

    for l in [0, 1, 2]:
        ifa = ifs_agg.if_group_event(Events.dynamic(T, l=l))
        assert np.allclose(ifa.probs.sum(), 1)

    for t in [3, 4, 5]:
        ifa = ifs_agg.if_group_event(Events.calendar(t))
        assert np.allclose(ifa.probs.sum(), 1)

    ifa = ifs_agg.if_group_event(Events.group())
    assert np.allclose(ifa.probs.sum(), 1)
