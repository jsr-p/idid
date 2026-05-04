"""
Tests for src/idid/aggregate.py
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import csa
import numpy as np
import polars as pl
import pytest
from csa.csa_ import wif_cp, wif_csa

import idid
from idid import aggregate as agg_mod
from idid import estimators
from idid import estimators as est_mod
from idid.aggregate import (
    Cols,
    Events,
    IDidResult,
    IFsAgg,
    _cprobs_m,
    cprobs_csa,
    get_filter_nan_atts,
    if_product_rule,
    if_product_rule_inp,
    if_quotient_rule,
    if_weights_fraction,
)
from idid.estimators import latt_simple, se_if_np
from idid.sim import sim_stag_panel
from idid.utils import pull


def test():
    """reg, dr reduces to simple miyjai with no covariates"""
    T = 2
    n = 5_000
    E_cohorts = [0, 2]
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)
    pars, dp = estimators._get_params_period(
        pr := estimators.CohortTimePair(e=2, t=2, pt=1),
        df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        control="never",
        covariates=None,
        method="dr",
        balanced=True,
        verbose=False,
    )
    out = latt_simple(dp, pars, pr)
    out2 = idid.estimate(
        df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        control="never",
        covariates=None,
        method="dr",
        balanced=True,
        verbose=False,
    )
    out3 = idid.estimate(
        df,
        cohort="E",
        time="t",
        outcome="Y_t",
        treatment="D_t",
        unit="id",
        control="never",
        covariates=None,
        method="reg",
        balanced=True,
        verbose=False,
    )
    assert np.allclose(out.se, out2.estimates["se"].item())
    assert np.allclose(out.se, out3.estimates["se"].item())
    assert np.allclose(out2.estimates["se"].item(), out3.estimates["se"].item())

    assert np.allclose(out.latt, out2.estimates["latt"].item())
    assert np.allclose(out.latt, out3.estimates["latt"].item())
    assert np.allclose(
        out2.estimates["latt"].item(), out3.estimates["latt"].item()
    )

    assert np.allclose(out.den, out2.estimates["denom"].item())
    assert np.allclose(out.den, out3.estimates["denom"].item())
    assert np.allclose(
        out2.estimates["denom"].item(), out3.estimates["denom"].item()
    )

    assert np.allclose(out.IF.ravel(), out2.IFs.ravel())
    assert np.allclose(out.IF.ravel(), out3.IFs.ravel())
    assert np.allclose(out2.IFs.ravel(), out3.IFs.ravel())

    assert np.allclose(out.IF_den.ravel(), out2.IFs_aet.ravel())
    assert np.allclose(out.IF_den.ravel(), out3.IFs_aet.ravel())
    assert np.allclose(out2.IFs_aet.ravel(), out3.IFs_aet.ravel())


def test_group_probs():
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)

    # Test group probs: P(E = e | E <= T)
    gp = agg_mod.group_probs(df, "E", "id").sort("E")
    pg2 = agg_mod.group_probs(df.filter(pl.col("E").gt(0)), "E", "id")
    pg_f = gp.filter(pl.col("E").gt(0)).with_columns(
        # renormalize
        pl.col("pg").truediv(pl.col("pg").sum())
    )
    joined = pg2.join(
        pg_f,
        on="E",
        how="inner",
        suffix="_f",
    ).sort("E")

    assert joined.height == pg2.height == pg_f.height
    assert np.allclose(joined["pg"], joined["pg_f"])
    assert np.allclose(joined["count"], joined["count_f"])


def test_relative_group_probs():
    """
    test for if of group probabilities; P(E = e | E + l <= T).

    group probs including and excluding never-exposed.
    """

    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)
    g_col = "E"
    i_col = "id"
    t_col = "t"

    # group probs
    gp = agg_mod.group_probs(df, "E", "id").sort("E")
    gp2 = (
        df.select("E", "t")
        .unique()
        .join(gp.select("E", "pg"), how="left", on="E")
        .with_columns(K=pl.col(t_col).sub(pl.col(g_col)))
        .sort("E", "t")
        .filter(pl.col("t").ge(pl.col("E")))
    )
    pg2 = pull(gp2, "pg")
    g2 = pull(gp2, g_col)
    tv2 = pull(gp2, t_col)
    kv2 = pull(gp2, "K")
    """
    pge: P(E = e | E + l <= T)
    pgt: P(E = e | E <= t)
    pg: P(E = e)
    """
    cprobs = _cprobs_m(
        df.filter(
            pl.col("E").gt(0),
            pl.col("t").ge(pl.col("E")),
        ),
        gp,
        g_col=g_col,
        t_col=t_col,
    ).sort("E")
    K = pull(cprobs, "K")
    pge = pull(cprobs, "pge")
    pgt = pull(cprobs, "pgt")
    p = pull(cprobs, "pg")
    tc = pull(cprobs, "t")

    def norm_sum(col: str, filter: pl.Expr) -> pl.DataFrame:
        return cprobs.filter(filter).select(
            pl.col(col).truediv(pl.col(col).sum())
        )

    # relative horizon probs from subsetting
    for i, k in enumerate(sorted(set(K))):
        w = K == k
        pge_n = p[w] / p[w].sum()
        assert np.allclose(pge[w], pge_n)

        # from group probs with never-exposed
        w2 = (kv2 == k) & (g2 > 0)
        pgl_n = pg2[w2] / pg2[w2].sum()
        assert np.allclose(pgl_n, pge_n), k

    # calendar probs from subsetting
    for i, t in enumerate(sorted(set(tc))):
        w = tc == t
        pge_n = p[w] / p[w].sum()
        assert np.allclose(pgt[w], pge_n)
        assert np.allclose(
            pgt[w],
            norm_sum("pgt", pl.col("t").eq(t)).to_series().to_numpy(),
        )

        # from group probs with never-exposed
        w2 = (tv2 == t) & (g2 > 0)
        pgl_n = pg2[w2] / pg2[w2].sum()
        assert np.allclose(pgl_n, pge_n), t


def test_if_group_probs():
    """
    test for if of group probabilities; P(E = e | E <= T)
    """
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)
    g_col = "E"
    i_col = "id"

    # group probs
    gp = agg_mod.group_probs(df, "E", "id").sort("E")
    pg = pull(gp, "pg")
    g = pull(gp, g_col)
    w = g > 0
    gcol = df.select()
    units = est_mod.get_units(df, i_col, g_col)
    gcol = pull(units, g_col, keep_dims=True)

    # IF(P(E = e))
    iE = 1 * (gcol == g)
    ifp = iE - pg.reshape(1, -1)

    # IF(P(E = e | E <= T))
    ## approach 1: conditional expectation
    pet = pg[w].sum()  # P(E <= T)
    es = g[w].reshape(1, -1)
    pgn = (pg[w] / pet).reshape(1, -1)  # {P(E = e | E <= T) | e > 0}
    iE = gcol == es  # 1{E = e}
    iET = gcol > 0  # 1{E <= T}
    ifcp = (1 / pet) * iET * (iE - pgn)

    ## approach 2: ratio rule
    if_pet = ifp[:, w].sum(axis=1, keepdims=True)  # IF(P(E <= T))
    ifcp2 = (1 / pet) * (ifp[:, w] - pgn * if_pet)

    assert np.allclose(ifcp, ifcp2)

    # from csa code
    # `pg` array of all groups probs (also for E = 0); likewise for g
    ifcp3 = wif_csa(gcol, g, pg, g > 0)
    assert np.allclose(ifcp, ifcp3)

    # test general fn
    ifs_agg = IFsAgg(
        df=df,
        cols=Cols(
            cohort="E",
            time="t",
            treatment="D_t",
            outcome="Y_t",
            unit="id",
        ),
    )

    if_pt2 = ifs_agg.if_group_event(lambda ev: ev > 0).if_ge
    assert np.allclose(ifcp2, if_pt2)


def test_if_classes():

    cols = Cols(
        cohort="E",
        time="t",
        treatment="D_t",
        outcome="Y_t",
        unit="id",
    )

    assert cols.e == cols.cohort
    assert cols.t == cols.time
    assert cols.d == cols.treatment
    assert cols.y == cols.outcome
    assert cols.i == cols.unit

    df = sim_stag_panel(n=500, T=4, E_cohorts=[0, 2, 3, 4])
    ifs = IFsAgg(df=df, cols=cols)
    assert {"E", "pg", "count"}.issubset(set(ifs.gpc.columns))
    assert {"E", "id"}.issubset(set(ifs.units.columns))


def test_if_calendar():
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)

    cols = Cols(
        cohort="E",
        time="t",
        treatment="D_t",
        outcome="Y_t",
        unit="id",
    )
    ifs_agg = IFsAgg(df=df, cols=cols)

    gp = _cprobs_m(
        df.filter(
            pl.col("E").gt(0),
            pl.col("t").ge(pl.col("E")),
        ),
        ifs_agg.gpc,
        g_col=cols.e,
        t_col=cols.t,
    )

    ev = pull(gp, cols.e)
    tv = pull(gp, cols.t)
    pt = pull(gp, "pgt")
    pe = pull(gp, "pg")
    Ei = pull(ifs_agg.units, cols.e, keep_dims=True)

    if_pe = ifs_agg.if_group_probs()
    evc = pull(ifs_agg.gpc, cols.e)
    pec = pull(ifs_agg.gpc, "pg")

    for i, t in enumerate(sorted(set(tv))):
        w = (tv == t) & (ev <= t)
        ptw = pt[w]
        assert np.allclose(ptw.sum(), 1)
        if_w = wif_csa(Ei, ev, pe, which=w)

        # IF(P(E = e |E <= t))
        wc = (evc <= t) & (evc > 0)  # (E <= t) [and implictly (E < ∞)]
        if_pet = if_pe[:, wc].sum(axis=1, keepdims=True)  # IF(P(E <= t))
        _pecw = pec[wc].reshape(1, -1)
        pet = _pecw.sum()
        pecw = _pecw / pet  # rescale to P(E = e | E <= t)
        if_pt = (1 / pet) * (if_pe[:, wc] - pecw * if_pet)

        # both ways of computing it are the same
        assert np.allclose(if_pt, if_w)

        # test general fn
        if_pt2 = ifs_agg.if_group_event(lambda ev: (ev <= t) & (ev > 0)).if_ge
        assert np.allclose(if_pt, if_pt2)


def test_if_dynamic():
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)

    cols = Cols(
        cohort="E",
        time="t",
        treatment="D_t",
        outcome="Y_t",
        unit="id",
    )
    ifs_agg = IFsAgg(df=df, cols=cols)

    gp = _cprobs_m(
        df.filter(
            pl.col("E").gt(0),
            pl.col("t").ge(pl.col("E")),
        ),
        ifs_agg.gpc,
        g_col=cols.e,
        t_col=cols.t,
    )

    ev = pull(gp, cols.e)
    tv = pull(gp, cols.t)
    pel = pull(gp, "pge")  # P(E = e | E + l <= T)
    pe = pull(gp, "pg")
    K = pull(gp, "K")
    Ei = pull(ifs_agg.units, cols.e, keep_dims=True)

    if_pe = ifs_agg.if_group_probs()
    evc = pull(ifs_agg.gpc, cols.e)
    pec = pull(ifs_agg.gpc, "pg")

    T = tv.max()

    # relative horizon probs from subsetting
    for i, k in enumerate(sorted(set(K))):
        w = K == k
        pelw = pel[w]
        assert np.allclose(pelw.sum(), 1)
        i_c = np.max(ev[w] == Ei, axis=1, keepdims=True)
        if_w = wif_cp(Ei, ev, pe, pel, w, i_c=i_c)
        if_w2 = wif_csa(Ei, ev, pe, w)

        # IF(P(E = e |E + l <= T))
        wc = (evc + k <= T) & (evc > 0)  # (E + l <= T) [and hence (E < ∞)]
        if_pet = if_pe[:, wc].sum(axis=1, keepdims=True)  # IF(P(E + l <= T))
        _pecw = pec[wc].reshape(1, -1)
        pet = _pecw.sum()
        pecw = _pecw / pet  # rescale to P(E = e | E + l <= T)
        if_pt = (1 / pet) * (if_pe[:, wc] - pecw * if_pet)

        # all ways of computing it are the same
        assert np.allclose(if_pt, if_w)
        assert np.allclose(if_w, if_w2)

        if_pt2 = ifs_agg.if_group_event(
            lambda ev: (ev <= T - k) & (ev > 0)
        ).if_ge
        assert np.allclose(if_pt, if_pt2)


def _prep_csap(res: IDidResult):
    r"""Aggregated effects IDiD.

    complier_weighted:
        - if true weight by the relative complier share of given (e, t) cell
        - if false then reduces to similar weighting as in CSA
    """
    dp = res.dp
    g_col = dp.e_col
    t_col = dp.t_col
    n = dp.n

    IFs = res.IFs
    IFs_aet = res.IFs_aet

    atts = res.estimates
    dp = res.dp
    notna = get_filter_nan_atts(atts)
    atts = atts.filter(notna).with_columns(
        K=pl.col(dp.t_col) - pl.col(dp.e_col)
    )
    res = deepcopy(res)  # hacky fix
    res.estimates = atts
    gp = cprobs_csa(res)
    csap = csa.CsaParams(
        att=pull(atts, "latt"),
        gp=gp,
        # select unique id, cohort pairs
        df=res.units,
        n=res.n,
        if_att=IFs[:, notna],
        i_col=dp.i_col,
        g_col=dp.e_col,
        t_col=dp.t_col,
        y_col=dp.y_col,
        control=dp.control,
        method=dp.method,
    )
    return csap


def _prep_ap(res: IDidResult) -> agg_mod.IDidAggParams:
    return agg_mod.agg_pars_from_res(res)


def _sim_agg_inputs(
    n: int = 5_000,
) -> tuple[pl.DataFrame, IDidResult, agg_mod.IDidAggParams, int]:
    np.random.seed(2024)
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
        method="dr",
        balanced=True,
        verbose=False,
    )
    return df, res, _prep_ap(res), T


def _manual_event_agg(ap: agg_mod.IDidAggParams, event, m_est: np.ndarray):
    ifs_agg = IFsAgg(df=ap.res.dp.data_orig, cols=agg_mod._cols_from_dp(ap.dp))
    ifa = ifs_agg.if_group_event(event)
    Ev = pull(ap.latts, ap.dp.e_col)
    assert np.all(ifa.ev == Ev[m_est])

    latts = pull(ap.latts, "latt")[m_est]
    aets = pull(ap.latts, "denom")[m_est]
    if_aet = ap.IFs_aet[:, m_est]
    if_latts = ap.IFs_latt[:, m_est]

    aetcp = aets * ifa.probs
    w = aetcp / (w_den := aetcp.sum())
    if_aetcp = if_product_rule(aets, ifa.probs, if_aet, ifa.if_ge)
    if_weights = if_weights_fraction(weights=w, w_denom=w_den, IF_num=if_aetcp)
    IF = if_product_rule(w, latts, if_weights, if_latts).sum(
        axis=1,
        keepdims=True,
    )
    return float((w * latts).sum()), float(se_if_np(IF)), IF


def _manual_sel_agg(ap: agg_mod.IDidAggParams):
    ifs_agg = IFsAgg(df=ap.res.dp.data_orig, cols=agg_mod._cols_from_dp(ap.dp))
    ifa = ifs_agg.if_group_event(Events.group())
    Ev = pull(ap.latts, ap.dp.e_col)
    tv = pull(ap.latts, ap.dp.t_col)
    aets_all = pull(ap.latts, "denom")
    latts_all = pull(ap.latts, "latt")

    eff_sel = {}
    w_aet = {}
    if_ws = {}
    for e in sorted(set(Ev)):
        m = (Ev == e) & (tv >= e)
        aets = aets_all[m]
        latts = latts_all[m]
        w = aets / (w_den := aets.sum())
        eff_sel[e] = float((w * latts).sum())
        w_aet[e] = w
        if_ws[e] = if_quotient_rule(
            aets,
            w_den,
            ap.IFs_aet[:, m],
            ap.IFs_aet[:, m].sum(axis=1, keepdims=True),
        )

    w_all = np.column_stack(
        [ifa.rep_prob(e, w_aet[e].shape[0]) * w_aet[e] for e in if_ws]
    )
    m_all = (Ev > 0) & (tv >= Ev)
    latts = latts_all[m_all]
    if_latts = ap.IFs_latt[:, m_all]

    if_w_sel = np.column_stack(
        [
            if_product_rule(
                ifa.prob_cohort(e),
                w_aet[e],
                ifa.if_pe_cohort(e),
                if_ws[e],
            )
            for e in if_ws
        ]
    )
    IF = if_product_rule(w_all, latts, if_w_sel, if_latts).sum(
        axis=1,
        keepdims=True,
    )
    est = float(sum(ifa.prob_cohort(e).item() * eff_sel[e] for e in if_ws))
    return est, float(se_if_np(IF)), IF


@dataclass
class AggTestObjs:
    df: pl.DataFrame
    ifs_agg: IFsAgg
    res: IDidResult
    ap: agg_mod.IDidAggParams
    csap: csa.CsaParams
    T: int


def _get_agg_test_objs() -> AggTestObjs:
    np.random.seed(2025)
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)
    ifs_agg = IFsAgg(
        df=df,
        cols=Cols(
            cohort="E",
            time="t",
            treatment="D_t",
            outcome="Y_t",
            unit="id",
        ),
    )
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
    ap = agg_mod.agg_pars_from_res(res)
    csap = _prep_csap(res)
    return AggTestObjs(
        df=df,
        ifs_agg=ifs_agg,
        res=res,
        ap=ap,
        csap=csap,
        T=T,
    )


def test_if_basic_horizon():
    """
    Test weightings against csa implementation.
    """
    objs = _get_agg_test_objs()
    ifs_agg = objs.ifs_agg
    res = objs.res
    ap = objs.ap
    csap = objs.csap
    T = objs.T
    events = Events()

    r"""
        # Check Dynamic matches CSA implementation
    csa: 
        θ_{es}(l) = P(E = e | E + l <= T)
    idid: 
        θ_{es}^{IV}(l)
        := P(E = e | E + l <= T) [AET(e, t) / Σ_{e ∈ \mathcal{E}} AET(e, t)]
    """
    out_csa = csa.dynamic_csa(csap)
    ifs_csa = out_csa.IFs_weight
    latts_all = pull(ap.latts, "latt")
    K = pull(ap.latts, "K")
    K_max = K.max().item() + 1
    ests = []
    ifs = np.zeros((ap.dp.n, K_max))
    for l in range(K_max):
        iga = ifs_agg.if_group_event(events.dynamic(T, l))
        if_ge = iga.if_ge
        assert np.allclose(if_ge, ifs_csa[l])
        w = iga.probs
        m = K == l
        latts = latts_all[m]
        est = w @ latts
        est_csa = out_csa.estimates.filter(pl.col("k").eq(l))["att"].item()
        assert np.allclose(est, est_csa)
        ests.append(est)
        # IF(w LATT(e, t)) = IF(w) LATT(e, t) + w IF(LATT(e, t))
        ifs[:, l] = if_product_rule_inp(w, latts, if_ge, res.IFs[:, m])

        aeb = agg_mod._agg_event_basic(ap, ifs_agg, events.dynamic(T, l), m)
        assert np.allclose(aeb.latt, est)
        assert np.allclose(aeb.se, se_if_np(ifs[:, l]))
        assert np.allclose(ifs[:, l], aeb.IF)
    se = se_if_np(ifs.mean(axis=1)).item()
    assert np.allclose(np.mean(ests), out_csa.overall_att)
    assert np.allclose(se, out_csa.overall_se)


def test_if_basic_calendar():
    r"""
    Check Calendar matches CSA implementation:
    csa:
        θ_{c(t)} = P(E = e | E <= t)
    idid:
        θ_{c(t)}^{IV}
        := P(E = e | E <= t) [AET(e, t) / Σ_{e ∈ \mathcal{E}} AET(e, t)]
    note:
        θ_{c(t)} != θ_{c(t)}^{IV}
    """
    objs = _get_agg_test_objs()
    ifs_agg = objs.ifs_agg
    res = objs.res
    ap = objs.ap
    csap = objs.csap
    events = Events()

    T = objs.T
    out_csa = csa.calendar_csa(csap)
    ifs_csa = out_csa.IFs_weight
    latts_all = pull(ap.latts, "latt")
    tv = pull(ap.latts, ap.dp.t_col)
    Ev = pull(ap.latts, ap.dp.e_col)
    ests = []
    t_vals = list(range(2, T + 1))
    ifs = np.zeros((ap.dp.n, len(t_vals)))
    tv = pull(ap.latts, ap.dp.t_col)
    for i, t in enumerate(t_vals):
        iga = ifs_agg.if_group_event(events.calendar(t))
        if_ge = iga.if_ge
        assert np.allclose(if_ge, ifs_csa[t])
        w = iga.probs
        m = tv == t
        latts = latts_all[m]
        est = w @ latts
        est_csa = out_csa.estimates.filter(pl.col("t").eq(t))["att"].item()
        assert np.allclose(est, est_csa)
        ests.append(est)
        ifs[:, i] = if_product_rule_inp(w, latts, if_ge, res.IFs[:, m])
        aeb = agg_mod._agg_event_basic(ap, ifs_agg, events.calendar(t), tv == t)
        assert np.allclose(aeb.latt, est)
        assert np.allclose(aeb.se, se_if_np(ifs[:, i]))
        assert np.allclose(ifs[:, i], aeb.IF)

    se = se_if_np(ifs.mean(axis=1)).item()
    assert np.allclose(np.mean(ests), out_csa.overall_att)
    assert np.allclose(se, out_csa.overall_se)
    assert np.allclose(ifs[:, 0].sum(), 0)


def test_agg_dynamic_nw_matches_csa():
    objs = _get_agg_test_objs()
    out = agg_mod.agg_dynamic_nw(objs.ap)
    out_csa = csa.dynamic_csa(objs.csap)

    assert np.allclose(out.estimates["l"], out_csa.estimates["k"])
    assert np.allclose(out.estimates["latt"], out_csa.estimates["att"])
    assert np.allclose(out.estimates["se"], out_csa.estimates["se"])
    assert np.allclose(out.IF, out_csa.IF)
    assert np.allclose(out.IF_overall.ravel(), out_csa.IF_overall.ravel())
    assert np.allclose(out.overall_latt, out_csa.overall_att)
    assert np.allclose(out.overall_se, out_csa.overall_se)

    for k, if_weight in out.IFs_weight.items():
        assert np.allclose(if_weight, out_csa.IFs_weight[k])


def test_agg_dynamic_balanced():

    objs = _get_agg_test_objs()
    ap = objs.ap
    out = agg_mod.agg_dynamic_nw(objs.ap)
    out_csa = csa.dynamic_csa(objs.csap)
    out_bal = agg_mod.agg_dynamic_bal_nw(objs.ap)
    out = agg_mod.agg_dynamic_nw(objs.ap)


def test_agg_dynamic_bal_matches_event_formula():
    objs = _get_agg_test_objs()
    ap = objs.ap
    out = agg_mod.agg_dynamic_bal(ap)
    ifs_agg = agg_mod._ifs_agg_from_ap(ap)
    events = Events()
    tv = pull(ap.latts, ap.dp.t_col)
    Ev = pull(ap.latts, ap.dp.e_col)
    lv = tv - Ev
    T = int(tv.max())
    lp = ap.extra.get("lprime", 3)
    ifge = ifs_agg.if_group_event(events.dynamic(T, int(lp)))

    for i, k in enumerate(out.estimates["l"]):
        m_est = (lv == k) & (Ev <= T - lp)
        out_event = agg_mod._agg_event_bal(ap, ifge, m_est)
        row = out.estimates.filter(pl.col("l").eq(k))
        assert row.height == 1
        assert np.allclose(row["latt"].item(), out_event.latt)
        assert np.allclose(row["se"].item(), out_event.se)
        assert np.allclose(out.IF[:, [i]], out_event.IF)

    assert np.allclose(out.overall_latt, out.estimates["latt"].mean())
    assert np.allclose(out.overall_se, se_if_np(out.IF.mean(axis=1)))
    assert np.allclose(out.extra["balanced_cohorts"], ifge.ev)


def test_agg_latt_dynamic_bal_dispatches_complier_weighted():
    objs = _get_agg_test_objs()
    out = agg_mod.agg_latt(
        objs.res,
        method="dynamic_bal",
        complier_weighted=True,
    )
    ref = agg_mod.agg_dynamic_bal(objs.ap)

    assert np.allclose(out.estimates["latt"], ref.estimates["latt"])
    assert np.allclose(out.estimates["se"], ref.estimates["se"])
    assert np.allclose(out.IF, ref.IF)
    assert np.allclose(out.IF_overall, ref.IF_overall)
    assert np.allclose(
        out.extra["balanced_cohorts"], ref.extra["balanced_cohorts"]
    )


def test_agg_dynamic_bal_empty_cohorts():
    objs = _get_agg_test_objs()
    objs.ap.extra["lprime"] = 999

    with pytest.warns(RuntimeWarning, match="No cohorts satisfy"):
        out = agg_mod.agg_dynamic_bal(objs.ap)

    assert out.estimates.height == 0
    assert out.IF.shape == (objs.ap.dp.n, 0)
    assert np.isnan(out.overall_latt)
    assert np.isnan(out.overall_se)
    assert out.extra["balanced_cohorts"].size == 0
    assert out.extra["lprime"] == 999


def test_agg_dynamic_balanced_empty_cohorts():
    objs = _get_agg_test_objs()
    objs.ap.extra["lprime"] = 999

    with pytest.warns(RuntimeWarning, match="No cohorts satisfy"):
        out = agg_mod.agg_dynamic_bal_nw(objs.ap)

    assert out.estimates.height == 0
    assert out.IF.shape == (objs.ap.dp.n, 0)
    assert np.isnan(out.overall_latt)
    assert np.isnan(out.overall_se)
    assert out.extra["balanced_cohorts"].size == 0
    assert out.extra["lprime"] == 999


def test_agg_latt_passes_agg_kwargs():
    objs = _get_agg_test_objs()

    with pytest.warns(RuntimeWarning, match="No cohorts satisfy"):
        out = agg_mod.agg_latt(
            objs.res,
            method="dynamic_bal",
            complier_weighted=False,
            lprime=999,
        )

    assert out.estimates.height == 0
    assert out.extra["lprime"] == 999
    assert out.extra["balanced_cohorts"].size == 0

    with pytest.warns(RuntimeWarning, match="No cohorts satisfy"):
        out2 = agg_mod.agg_latt(
            objs.res,
            method="dynamic_bal",
            complier_weighted=False,
            agg_kwargs={"lprime": 999},
        )

    assert out2.estimates.height == 0
    assert out2.extra["lprime"] == 999
    assert out2.extra["balanced_cohorts"].size == 0


def test_agg_calendar_nw_matches_csa():
    objs = _get_agg_test_objs()
    out = agg_mod.agg_calendar_nw(objs.ap)
    out_csa = csa.calendar_csa(objs.csap)
    t_col = objs.ap.dp.t_col

    assert np.allclose(out.estimates[t_col], out_csa.estimates[t_col])
    assert np.allclose(out.estimates["latt"], out_csa.estimates["att"])
    assert np.allclose(out.estimates["se"], out_csa.estimates["se"])
    assert np.allclose(out.IF, out_csa.IF)
    assert np.allclose(out.IF_overall.ravel(), out_csa.IF_overall.ravel())
    assert np.allclose(out.overall_latt, out_csa.overall_att)
    assert np.allclose(out.overall_se, out_csa.overall_se)

    for t, if_weight in out.IFs_weight.items():
        assert np.allclose(if_weight, out_csa.IFs_weight[t])


def test_if_basic_cumulative_calendar():
    r"""
    Cumulative calendar effects.

    The cumulative calendar effects are just the calendar effects summed.
    """
    objs = _get_agg_test_objs()
    ifs_agg = objs.ifs_agg
    res = objs.res
    ap = objs.ap
    events = Events()

    T = objs.T
    latts_all = pull(ap.latts, "latt")
    tv = pull(ap.latts, ap.dp.t_col)
    ests = []
    t_vals = list(range(2, T + 1))
    ifs = np.zeros((ap.dp.n, len(t_vals)))
    tv = pull(ap.latts, ap.dp.t_col)
    for i, t in enumerate(t_vals):
        iga = ifs_agg.if_group_event(events.calendar(t))
        if_ge = iga.if_ge
        w = iga.probs
        m = tv == t
        latts = latts_all[m]
        est = w @ latts
        ests.append(est)
        ifs[:, i] = if_product_rule_inp(w, latts, if_ge, res.IFs[:, m])

    weights = defaultdict(list)
    ifss = defaultdict(list)
    lattss = defaultdict(list)
    t_vals = np.array(t_vals)
    for i, t in enumerate(t_vals):  # {2, 3, ..., T}
        for tl in t_vals[t_vals <= t]:  # {2, 3, ..., t}
            # P(E = e | E <= t)
            iga = ifs_agg.if_group_event(events.calendar(tl))
            w = iga.probs
            if_ge = iga.if_ge
            m = tv == tl
            latts = latts_all[m]
            est = w @ latts
            weights[t].append(w)
            lattss[t].append(latts)
            ifss[t].append(if_product_rule_inp(w, latts, if_ge, res.IFs[:, m]))

    # nw agg object
    out = agg_mod.agg_calendar_nw(objs.ap)
    out_cumu = agg_mod.agg_calendar_cumu_nw(objs.ap)
    atts_cal = pull(out.estimates, "latt")

    for i, t in enumerate(t_vals):
        # cumulative effect from summing calendar effects
        se = se_if_np(ifs[:, : i + 1].sum(axis=1)).item()
        est = np.sum(ests[: i + 1])

        # cumulative effect from the inefficient loop
        ws = weights[t]
        ls = lattss[t]
        est2 = np.sum([w @ l for w, l in zip(ws, ls)])
        se2 = se_if_np(np.column_stack(ifss[t]).sum(axis=1))

        # they are the same
        assert np.allclose(est, est2)
        assert np.allclose(se, se2)

        se3 = se_if_np(out.IF[:, : i + 1].sum(axis=1)).item()
        est3 = np.sum(atts_cal[: i + 1])
        assert np.allclose(est, est3)
        assert np.allclose(se, se3)

        row = out_cumu.estimates.filter(pl.col(ap.dp.t_col).eq(t))
        assert row.height == 1
        assert np.allclose(row["latt"].item(), est)
        assert np.allclose(row["se"].item(), se)
        assert np.allclose(out_cumu.IF[:, i], ifs[:, : i + 1].sum(axis=1))

    assert np.allclose(out_cumu.overall_latt, out_cumu.estimates["latt"].mean())
    assert np.allclose(
        out_cumu.overall_se,
        se_if_np(out_cumu.IF.mean(axis=1)),
    )


def test_agg_calendar_cumu_matches_calendar_sums():
    objs = _get_agg_test_objs()
    cal = agg_mod.agg_calendar(objs.ap)
    cumu = agg_mod.agg_calendar_cumu(objs.ap)
    t_col = objs.ap.dp.t_col

    assert np.allclose(cumu.estimates[t_col], cal.estimates[t_col])
    assert np.allclose(
        pull(cumu.estimates, "latt"),
        np.cumsum(pull(cal.estimates, "latt")),
    )
    assert np.allclose(cumu.IF, np.cumsum(cal.IF, axis=1))
    assert np.allclose(
        pull(cumu.estimates, "se"),
        [se_if_np(cumu.IF[:, i]) for i in range(cumu.IF.shape[1])],
    )
    assert np.allclose(cumu.overall_latt, cumu.estimates["latt"].mean())
    assert np.allclose(cumu.overall_se, se_if_np(cumu.IF.mean(axis=1)))


def test_if_basic_group():
    r"""
    1. Compute individual
        θ_{sel(\tilde{e})} = 1{t >= e} 1{e = \tilde{e}} / (T - e + 1)
    2. Aggregate them into θ_{sel}
    """
    objs = _get_agg_test_objs()
    ifs_agg = objs.ifs_agg
    res = objs.res
    ap = objs.ap
    csap = objs.csap
    events = Events()

    out_csa = csa.group_csa(csap)
    latts_all = pull(ap.latts, "latt")
    Ev = pull(ap.latts, ap.dp.e_col)
    tv = pull(ap.latts, ap.dp.t_col)
    ests = []
    ests_tot = []
    Evs = sorted(set(Ev))
    ifs = np.zeros((ap.dp.n, len(Evs)))
    ifs_tot = np.zeros((ap.dp.n, len(Evs)))
    tv = pull(ap.latts, ap.dp.t_col)
    for i, e in enumerate(Evs):
        m = (Ev == e) & (tv >= e)  # post-horizon
        cp = np.ones_like(Ev) / sum(m)  # uniform over postperiods
        cp_tot = np.ones_like(Ev)
        w = cp[m]

        latts = latts_all[m]
        est = w @ latts  # θ_{sel(\tilde{e})}
        est_csa = out_csa.estimates.filter(pl.col("E").eq(e))["att"].item()
        assert np.allclose(est, est_csa)
        ests.append(est)

        ifs_latt = res.IFs[:, m]
        ifs[:, i] = ifs_latt @ w

        assert np.allclose(ifs[:, i], out_csa.IF[:, i])

        # total effect each cohort
        w_tot = cp_tot[m]
        est_tot = w_tot @ latts
        ifs_tot[:, i] = ifs_latt @ w_tot
        ests_tot.append(est_tot)

    # Compute θ_{sel}
    iga = ifs_agg.if_group_event(events.group())
    w = iga.probs
    res_ests = np.array(ests)
    est_all = w @ res_ests  # Σ_{e <= T} P(E = e | E <= T) θ_{sel(e)}
    if_s = if_product_rule_inp(w, res_ests, iga.if_ge, ifs)

    se = se_if_np(if_s).item()
    assert np.allclose(est_all, out_csa.overall_att)
    assert np.allclose(se, out_csa.overall_se)


def test_agg_cohort_nw_matches_csa():
    objs = _get_agg_test_objs()
    out = agg_mod.agg_cohort_nw(objs.ap)
    out_csa = csa.group_csa(objs.csap)
    e_col = objs.ap.dp.e_col

    assert np.allclose(out.estimates[e_col], out_csa.estimates[e_col])
    assert np.allclose(out.estimates["latt"], out_csa.estimates["att"])
    assert np.allclose(out.estimates["se"], out_csa.estimates["se"])
    assert np.allclose(out.IF, out_csa.IF)
    assert np.allclose(out.IF_overall.ravel(), out_csa.IF_overall.ravel())
    assert np.allclose(out.overall_latt, out_csa.overall_att)
    assert np.allclose(out.overall_se, out_csa.overall_se)


from csa import CsaParams, AggTeResult
from idid.utils import pl_ci


def simple_csa_fix(csap: CsaParams) -> tuple[AggTeResult, dict]:
    """Compute the overall aggregate effect.

    Returns:
    """
    g = pull(csap.gp, csap.g_col)
    t = pull(csap.gp, csap.t_col)
    gcol = pull(csap.df, csap.g_col, keep_dims=True)
    att = csap.att
    IF_att = csap.if_att
    pg = pull(csap.gp, "pg")

    we = g <= t
    w = pg[we] / pg[we].sum()
    est = (att[we] * w).sum()
    IF_w = wif_csa(gcol, g, pg, which=we)
    IF_s = IF_att[:, we] @ w + IF_w @ att[we]
    se = se_if_np(IF_s)
    return AggTeResult(
        estimates=pl.DataFrame(
            {"effect": "overall", "att": est, "se": se}
        ).with_columns(pl_ci("att")),
        overall_att=est,
        overall_se=se,
        IF=IF_s,
        IF_overall=IF_s,
        params=csap,
        method="simple",
        IFs_weight=dict(single=IF_w),
    ), {"w": w, "if_att": IF_att[:, we]}


def test_if_basic_simple():
    r"""
    Check simple overall matches CSA implementation:
    csa:
        θ_W^{O} = P(E = e | E <= T) / Σ_{e} Σ_{t >= e} P(E = e | E <= T)
    idid:
        θ_W^{O, IV} = P(E = e | E <= T) / Σ_{e} Σ_{t >= e} P(E = e | E <= T)
    note: θ_W^{O, IV} = θ_W^{O}; they are the same.
    """
    objs = _get_agg_test_objs()
    ifs_agg = objs.ifs_agg
    res = objs.res
    ap = objs.ap
    csap = objs.csap
    T = objs.T
    estimates = res.estimates
    atts = pull(estimates, "latt")
    csap = _prep_csap(res)

    def expand_cohort_weights(ige):
        Ev = pull(estimates, "E")
        tv = pull(estimates, "t")
        post = tv >= Ev
        ev_to_col = dict(zip(ige.ev.tolist(), range(len(ige.ev))))
        cols = np.array([ev_to_col[e] for e in Ev[post]])
        p_cell = ige.probs[cols]
        weights = p_cell / p_cell.sum()
        return (
            post,
            p_cell,
            weights,
            ige.if_ge[:, cols],
            atts[post],
            res.IFs[:, post],
        )

    events = Events()
    ige_cond = ifs_agg.if_group_event(events.group())
    assert np.allclose(ige_cond.probs.sum(), 1)

    _, p_cell, w, if_w, atts_w, ifs_latt = expand_cohort_weights(ige_cond)
    if_W_o = agg_mod.if_quotient_rule(
        p_cell, p_cell.sum(), if_w, if_w.sum(axis=1, keepdims=True)
    )
    est = w @ atts_w
    if_we = agg_mod.if_product_rule_inp(w, atts_w, if_W_o, ifs_latt)
    se = se_if_np(if_we)

    # Same weights from unconditional P(E=e), then conditioning by ratio rule.
    exposed = ifs_agg.ev > 0
    ige_uncond = agg_mod.IFGroupEvent(
        if_ge=ifs_agg.if_pe[:, exposed],
        probs=ifs_agg.pe[exposed],
        ev=ifs_agg.ev[exposed],
    )
    _, p_cell2, w2, if_w2, atts_w2, ifs_latt2 = expand_cohort_weights(
        ige_uncond
    )
    if_W_o2 = agg_mod.if_quotient_rule(
        p_cell2, p_cell2.sum(), if_w2, if_w2.sum(axis=1, keepdims=True)
    )
    est2 = w2 @ atts_w2
    if_we2 = agg_mod.if_product_rule_inp(w2, atts_w2, if_W_o2, ifs_latt2)
    se2 = se_if_np(if_we2)

    assert np.allclose(se, se2)
    assert np.allclose(est, est2)
    assert np.allclose(if_W_o, if_W_o2)
    assert np.allclose(w, w2)
    assert np.allclose(atts_w, atts_w2)
    assert np.allclose(ifs_latt, ifs_latt2)

    # matrix product or not
    assert np.allclose(
        agg_mod.if_product_rule(w, atts_w, if_W_o, ifs_latt).sum(axis=1),
        if_we,
    )

    out_csa2, extra = simple_csa_fix(csap)
    out_csa = csa.simple_csa(csap)

    assert np.allclose(out_csa.IF, out_csa2.IF)
    assert np.allclose(
        out_csa.IFs_weight["single"].var(0),
        out_csa2.IFs_weight["single"].var(0),
    )

    assert np.allclose(out_csa2.IFs_weight["single"].var(0), if_W_o.var(0))
    assert np.allclose(w, extra["w"])
    assert np.allclose(atts_w, out_csa2.params.att)
    assert np.allclose(extra["if_att"], ifs_latt)
    assert np.allclose(if_we, if_W_o @ atts_w + ifs_latt @ w)
    assert np.allclose(out_csa.IFs_weight["single"], if_W_o)
    assert np.allclose(out_csa.IF.var(), if_we.var())
    assert np.allclose(
        out_csa2.IFs_weight["single"].var(0),
        out_csa.IFs_weight["single"].var(axis=0),
    )
    assert np.allclose(est, out_csa.estimates["att"].item())
    assert np.allclose(se, out_csa2.estimates["se"].item())
    assert np.allclose(se, out_csa.estimates["se"].item())

    #  NOTE: important; IFs should always be aligned to the ids.
    assert np.allclose(ifs_agg.units["id"], out_csa.params.df["id"])


def test_agg_simple_matches_csa():
    objs = _get_agg_test_objs()
    out = agg_mod.agg_simple(objs.ap)
    out_csa = csa.simple_csa(objs.csap)

    assert np.allclose(out.estimates["latt"], out_csa.estimates["att"])
    assert np.allclose(out.estimates["se"], out_csa.estimates["se"])
    assert np.allclose(out.IF.ravel(), out_csa.IF.ravel())
    assert np.allclose(out.IF_overall.ravel(), out_csa.IF_overall.ravel())
    assert np.allclose(out.overall_latt, out_csa.overall_att)
    assert np.allclose(out.overall_se, out_csa.overall_se)
    assert np.allclose(
        out.IFs_weight["single"],
        out_csa.IFs_weight["single"],
    )


def test_denom_agg():
    """
    P(E = e | E <= T) [AET(e, t) / Σ_{t >= e} AET(e, t)]
    """

    np.random.seed(2025)
    n = 10_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)
    cols = Cols(
        cohort="E",
        time="t",
        treatment="D_t",
        outcome="Y_t",
        unit="id",
    )
    ifs_agg = IFsAgg(df=df, cols=cols)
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

    estimates = res.estimates
    dens = pull(estimates, "denom")
    atts = pull(estimates, "latt")
    events = Events()
    Ev = pull(estimates, "E")
    tv = pull(estimates, "t")
    lv = pull(estimates.with_columns(K=pl.col(cols.t) - pl.col(cols.e)), "K")

    def compute_denom_agg(event, m_est: np.ndarray) -> tuple[float, float]:
        ifa = ifs_agg.if_group_event(event)
        assert np.all(ifa.ev == Ev[m_est])  # if_aggs matches res.estimates

        w_cprobs = ifa.probs
        assert np.allclose(w_cprobs.sum(), 1)

        latts = atts[m_est]
        aets = dens[m_est]
        w_aets = aets / (w_den := aets.sum())
        if_aet = res.IFs_aet[:, m_est]
        if_latts = res.IFs[:, m_est]

        # can compute either way
        if_aet_frac = if_quotient_rule(
            aets,
            aets.sum(),
            if_aet,
            if_aet.sum(axis=1, keepdims=True),
        )
        if_aet_frac2 = if_weights_fraction(
            weights=w_aets,
            w_denom=w_den,
            IF_num=if_aet,
        )
        assert np.allclose(if_aet_frac, if_aet_frac2)

        # if of weights by product rule
        if_weights = if_product_rule(
            w_cprobs,
            w_aets,
            ifa.if_ge,
            if_aet_frac,
        )
        # if of weighted estimand by product rule, again
        if_w_estimand = if_product_rule(
            w_cprobs * w_aets,
            latts,
            if_weights,
            if_latts,
        )
        est = (w_cprobs * w_aets * latts).sum()
        se = se_if_np(if_w_estimand.sum(axis=1))
        return est, se

    # weights not summing to one.
    est_cal, se_cal = compute_denom_agg(events.calendar(t=3), tv == 3)
    est_dyn, se_dyn = compute_denom_agg(events.dynamic(T, l=2), lv == 2)

    print(f"calendar: {est_cal=:.3f}; {se_cal=:.3f}")
    print(f"dynamic : {est_dyn=:.3f}; {se_dyn=:.3f}")

    # assert np.allclose(est_dyn.round(1), 0.5)
    # assert np.allclose(est_cal.round(1), 0.5)

    def compute_denom_agg_new(event, m_est: np.ndarray) -> tuple[float, float]:
        """
        Make weights normalized like:
            P(E = e | E <= T) AET(e, t)
            / Σ_{t >= e} P(E = e | E <= T) AET(e, t)]  (*)
        Then computes the IF of that.
        Product rule on: P(E = e | E <= T) AET(e, t).
        Then ratio rule on whole expression in (*).
        """

        ifa = ifs_agg.if_group_event(event)
        assert np.all(ifa.ev == Ev[m_est])  # if_aggs matches res.estimates

        w_cprobs = ifa.probs
        assert np.allclose(w_cprobs.sum(), 1)

        latts = atts[m_est]
        aets = dens[m_est]
        if_aet = res.IFs_aet[:, m_est]
        if_latts = res.IFs[:, m_est]
        if_gp = ifa.if_ge
        aetcp = aets * w_cprobs
        w_aetcp = aetcp / (w_den := aetcp.sum())

        # IF(P(E = e | E <= T) AET(e, t))
        if_aetcp = if_product_rule(aets, w_cprobs, if_aet, if_gp)

        # can compute either way
        if_weights = if_quotient_rule(
            aetcp,
            aetcp.sum(),
            if_aetcp,
            if_aetcp.sum(axis=1, keepdims=True),
        )
        if_weights2 = if_weights_fraction(
            weights=w_aetcp,
            w_denom=w_den,
            IF_num=if_aetcp,
        )
        assert np.allclose(if_weights, if_weights2)

        # if of weighted estimand by product rule, again
        if_w_estimand = if_product_rule(
            w_aetcp,
            latts,
            if_weights,
            if_latts,
        )
        est = (w_aetcp * latts).sum()
        se = se_if_np(if_w_estimand.sum(axis=1))
        return est, se

    est_cal, se_cal = compute_denom_agg_new(events.calendar(t=3), tv == 3)
    est_dyn, se_dyn = compute_denom_agg_new(events.dynamic(T, l=2), lv == 2)

    print(f"calendar: {est_cal=:.3f}; {se_cal=:.3f}")
    print(f"dynamic : {est_dyn=:.3f}; {se_dyn=:.3f}")

    assert np.allclose(est_dyn.round(), 1)
    assert np.allclose(est_cal.round(), 1)


def test_agg_simple():
    """
    - pick out the θ_{sel(\tilde{e})}^{O} code
    - define weights for all as
        WAET(e) := [AET(e, t) / Σ_{t >= e} AET(e, t)]
       w := P(E = e | E <= T) x WAET(e)
    - compure overall effect by
      est = w * LATT
    - apply product rule to weights to get standard error of est
    """
    np.random.seed(2025)
    n = 5_000
    E_cohorts = [0, 2, 3, 4, 5]
    T = max(E_cohorts) + 1
    df = sim_stag_panel(n=n, T=T, E_cohorts=E_cohorts)
    ifs_agg = IFsAgg(
        df=df,
        cols=Cols(
            cohort="E",
            time="t",
            treatment="D_t",
            outcome="Y_t",
            unit="id",
        ),
    )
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

    estimates = res.estimates
    aets_all = pull(estimates, "denom")
    latts_all = pull(estimates, "latt")
    Ev = pull(estimates, "E")
    tv = pull(estimates, "t")
    IFs_aet_all = res.IFs_aet
    ifs_latt_all = res.IFs

    # P(E = e | E <= T) probabilities and IFs
    events = Events()
    ifa = ifs_agg.if_group_event(events.group())

    eff_sel = dict()
    w_aet = dict()
    if_ws = dict()
    for e in sorted(set(Ev)):
        m_g = Ev == e
        m_t = tv >= e
        m = m_g & m_t
        aets = aets_all[m]
        latts = latts_all[m]
        w = aets / (w_den := aets.sum())  # {w(e, t) | t = e, ..., T}
        eff_sel[e] = (w * latts).sum().item()
        w_aet[e] = w
        if_aet = IFs_aet_all[:, m]  # IF AET

        if_w = if_quotient_rule(
            aets,
            w_den,
            if_aet,
            if_aet.sum(axis=1, keepdims=True),
        )
        if_ws[e] = if_w

        # check broadcasting works
        if_w_sel_e = if_product_rule(
            ifa.prob_cohort(e),
            w_aet[e],
            ifa.if_pe_cohort(e),
            if_ws[e],
        )
        if_w_sel_e2 = if_product_rule(
            ifa.prob_cohort(e),
            w_aet[e],
            ifa.rep_if(e, len(w_aet[e])),
            if_ws[e],
        )
        assert np.allclose(if_w_sel_e, if_w_sel_e2)

    w_all = np.column_stack(
        [ifa.rep_prob(e, w_aet[e].shape[0]) * w_aet[e] for e in if_ws]
    )
    assert np.allclose(
        # weights should sum to one:
        # Σ_{t, e} P(E = e | E <= T) x [AET(e, t) / Σ_{t >= e} AET(e, t)]
        w_all.sum(),
        1,
    )

    # Can compute them in similar way; assuming sorted by (E, t).
    ## 1. way: P(E = e | E <= T) * θ_{sel(e)}^{O} for each e
    est = np.sum([ifa.probs[ifa.e_to_id[e]] * eff_sel[e] for e in if_ws])
    m_all = (Ev > 0) & (tv >= Ev)
    latts = latts_all[m_all]
    if_latts = ifs_latt_all[:, m_all]
    ## 2. way: [P(E = e | E <= T) x WAET(e)] * LATT(e, t) for each e
    est2 = np.sum(w_all * latts)
    assert np.allclose(est, est2)

    def _if_w_sel_e(e):
        return if_product_rule(
            ifa.prob_cohort(e),
            w_aet[e],
            ifa.if_pe_cohort(e),
            if_ws[e],
        )

    # IF([P(E = e | E <= T) x WAET(e)]) for all (e, t) ∈ I
    if_w_sel = np.column_stack([_if_w_sel_e(e) for e in if_ws])
    # w := {P(E = e | E <= T) x WAET(e) | (e, _) ∈ I };
    # apply product rule on weights, estimates and their ifs.
    if_sel = if_product_rule(
        w_all,
        latts,
        if_w_sel,
        if_latts,
    )

    se = se_if_np(if_sel.sum(axis=1))
    print(f"calendar: {est=:.3f}; {se=:.3f}")

    assert np.allclose(est.round(), 1)
    assert np.allclose(se.round(2), 0.15)


def test_agg_sel_matches_reference_formula():
    _, _, ap, _ = _sim_agg_inputs()
    out = agg_mod.agg_sel(ap)
    est, se, IF = _manual_sel_agg(ap)

    assert np.allclose(out.overall_latt, est)
    assert np.allclose(out.overall_se, se)
    assert np.allclose(out.IF_overall, IF)


def test_agg_dynamic_matches_event_formula():
    _, _, ap, T = _sim_agg_inputs()
    out = agg_mod.agg_dynamic(ap)
    Ev = pull(ap.latts, ap.dp.e_col)
    tv = pull(ap.latts, ap.dp.t_col)
    lv = tv - Ev
    for k in out.estimates.select(pl.col("l")).to_series():
        est, se, IF = _manual_event_agg(ap, Events.dynamic(T, k), lv == k)
        row = out.estimates.filter(pl.col("l").eq(k))
        col_idx = out.estimates.select("l").to_series().to_list().index(k)

        assert row.height == 1
        assert np.allclose(row["latt"].item(), est)
        assert np.allclose(row["se"].item(), se)
        assert np.allclose(out.IF[:, [col_idx]], IF)


def test_agg_calendar_matches_event_formula():
    _, _, ap, _ = _sim_agg_inputs()
    out = agg_mod.agg_calendar(ap)
    tv = pull(ap.latts, ap.dp.t_col)
    for t in out.estimates.select(pl.col("t")).to_series():
        est, se, IF = _manual_event_agg(ap, Events.calendar(t), tv == t)
        row = out.estimates.filter(pl.col(ap.dp.t_col).eq(t))
        col_idx = (
            out.estimates.select(ap.dp.t_col).to_series().to_list().index(t)
        )

        assert row.height == 1
        assert np.allclose(row["latt"].item(), est)
        assert np.allclose(row["se"].item(), se)
        assert np.allclose(out.IF[:, [col_idx]], IF)


def test_all_agg():
    objs = _get_agg_test_objs()
    csa_fns = {
        "simple": csa.simple_csa,
        "cohort": csa.group_csa,
        "calendar": csa.calendar_csa,
        "dynamic": csa.dynamic_csa,
    }

    for method in ["simple", "cohort", "calendar", "dynamic"]:
        out = agg_mod.agg_latt(
            objs.res,
            method=method,
            complier_weighted=False,
        )
        out_csa = csa_fns[method](objs.csap)

        assert np.allclose(out.estimates["latt"], out_csa.estimates["att"])
        assert np.allclose(out.estimates["se"], out_csa.estimates["se"])
        assert np.allclose(out.IF.ravel(), out_csa.IF.ravel())
        assert np.allclose(out.IF_overall.ravel(), out_csa.IF_overall.ravel())
        assert np.allclose(out.overall_latt, out_csa.overall_att)
        assert np.allclose(out.overall_se, out_csa.overall_se)


def test_all_weights():
    objs = _get_agg_test_objs()
    ap = objs.ap
    ifs_agg = objs.ifs_agg
    events = Events()
    tv = pull(ap.latts, ap.dp.t_col)
    Ev = pull(ap.latts, ap.dp.e_col)
    lv = tv - Ev
    T = int(tv.max())
    lp = ap.extra.get("lprime", 3)

    weights = []

    for k in agg_mod.sorted_unqs(lv):
        weights.append(
            agg_mod._agg_event(
                ap,
                ifs_agg,
                events.dynamic(T, int(k)),
                lv == k,
            ).w
        )
        weights.append(
            agg_mod._agg_event_basic(
                ap,
                ifs_agg,
                events.dynamic(T, int(k)),
                lv == k,
            ).w
        )

    for t in agg_mod.sorted_unqs(tv):
        weights.append(
            agg_mod._agg_event(
                ap,
                ifs_agg,
                events.calendar(int(t)),
                tv == t,
            ).w
        )
        weights.append(
            agg_mod._agg_event_basic(
                ap,
                ifs_agg,
                events.calendar(int(t)),
                tv == t,
            ).w
        )

    ifge = ifs_agg.if_group_event(events.dynamic(T, int(lp)))
    for k in agg_mod.sorted_unqs(lv):
        if k > lp:
            continue
        m_est = (lv == k) & (Ev <= T - lp)
        weights.append(agg_mod._agg_event_bal(ap, ifge, m_est).w)
        weights.append(agg_mod._agg_event_bal_basic(ap, ifge, m_est).w)

    for w in weights:
        assert np.allclose(w.sum(), 1)

    cumulative_calendar_weight_sum = sum(
        agg_mod._agg_event_basic(
            ap,
            ifs_agg,
            events.calendar(int(t)),
            tv == t,
        ).w.sum()
        for t in agg_mod.sorted_unqs(tv)
    )
    assert np.allclose(cumulative_calendar_weight_sum, T - 1)


def test_agg_latt_plot(tmp_path):
    objs = _get_agg_test_objs()
    out = agg_mod.agg_latt(objs.res, method="dynamic")
    fig_path = tmp_path / "dynamic_plot.png"

    fig, ax = out.plot(fig_path=str(fig_path))

    assert fig_path.exists()
    assert fig_path.stat().st_size > 0
    assert ax.get_xlabel() == "Event time"


def test_plot_agg_multiple(tmp_path):
    from idid.plotting import plot_agg

    objs = _get_agg_test_objs()
    out = agg_mod.agg_latt(objs.res, method="dynamic")
    out_boot = agg_mod.agg_latt(objs.res, method="dynamic", boot=True, B=99)
    fig_path = tmp_path / "dynamic_comparison.png"

    fig, ax = plot_agg([out, out_boot], fig_path=str(fig_path))

    assert fig_path.exists()
    assert fig_path.stat().st_size > 0
    assert ax.get_xlabel() == "Event time"
    legend = ax.get_legend()
    assert legend is not None
    assert len(legend.texts) == 2


def test_plot_agg_simple(tmp_path):
    from idid.plotting import plot_agg

    objs = _get_agg_test_objs()
    out = agg_mod.agg_latt(objs.res, method="simple")
    fig_path = tmp_path / "simple_plot.png"

    fig, ax = plot_agg([out], fig_path=str(fig_path))

    assert fig_path.exists()
    assert fig_path.stat().st_size > 0
    assert ax.get_xticklabels()[0].get_text() == "overall"


def test_agg_sel_custom():
    from copy import deepcopy

    _, res, ap, _ = _sim_agg_inputs()
    custom_map = {
        2: "2-3",
        3: "2-3",
        4: "4-5",
        5: "4-5",
    }
    ap.extra["custom_map"] = custom_map
    out = agg_mod.agg_sel_custom(ap)
    out_api = idid.agg_latt(
        res,
        method="cohort_custom",
        agg_kwargs={"custom_map": custom_map},
    )

    ap_manual = deepcopy(ap)
    ap_manual.latts = ap_manual.latts.with_columns(
        pl.col("E").replace({2: 1, 3: 1, 4: 2, 5: 2})
    )
    ap_manual.dp.data_orig = ap_manual.dp.data_orig.with_columns(
        pl.col("E").replace({2: 1, 3: 1, 4: 2, 5: 2})
    )
    est, se, IF = _manual_sel_agg(ap_manual)

    assert np.allclose(out.overall_latt, est)
    assert np.allclose(out.overall_se, se)
    assert np.allclose(out.IF_overall, IF)
    assert out.method == "cohort_custom"
    assert out.estimates["cohort"].to_list() == ["2-3", "4-5"]
    assert np.allclose(out_api.overall_latt, out.overall_latt)
    assert np.allclose(out_api.overall_se, out.overall_se)
    assert np.allclose(out_api.IF_overall, out.IF_overall)
    assert np.allclose(
        pull(out_api.estimates, "latt"), pull(out.estimates, "latt")
    )
    assert np.allclose(pull(out_api.estimates, "se"), pull(out.estimates, "se"))
    assert (
        out_api.estimates["cohort"].to_list()
        == out.estimates["cohort"].to_list()
    )
