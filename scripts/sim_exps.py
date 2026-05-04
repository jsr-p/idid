"""
Conducts simulation experiment of the paper.

Simulation Experiment 1: Double Robustness
Simulation Experiment 2: Staggered exposure and control groups
Simulation Experiment 3: One-sided compliance and staggered exposure
"""

import itertools
import json
import os
from pathlib import Path
from typing import Any, Literal, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path("output/.mplconfig")))

import csa
import numpy as np
import polars as pl
import seaborn as sns
import tabx
import tqdm
import typer
from matplotlib import pyplot as plt
from tqdm import trange

import idid
from idid.aggregate import group_diff_idid
from idid.estimators import Control, Method, estimate
from idid.sim import (
    aet,
    ate,
    latet,
    sim_stag_panel,
    sim_stag_rc,
    sim_toy_binary_panel,
    sim_toy_binary_rc,
)
from idid.utils import _print_summary, pull, pulls

app = typer.Typer(add_completion=False)
METHODS_ALL: tuple[Method, ...] = (
    "reg",
    "dr",
    "ipw",
    "std_ipw",
    "dml",
)


def set_paper_plot_theme(
    *,
    xtick_labelsize: int = 9,
    usetex: bool = True,
) -> None:
    sns.set_theme(
        style="ticks",
        context="paper",
        rc={
            "text.usetex": usetex,
            "font.family": "serif",
            "font.serif": [
                "Computer Modern Roman",
                "CMU Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": xtick_labelsize,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.title_fontsize": 10,
        },
    )


# NOTE: --- Simulation experiment 1 ---


def full_naming(dgp: int):
    match dgp:
        case 1:
            return "DGP1: OR Correct, PS Correct"
        case 2:
            return "DGP2: OR Correct, PS Incorrect"
        case 3:
            return "DGP3: OR Incorrect, PS Correct"
        case 4:
            return "DGP4: OR Incorrect, PS Incorrect"


def _summarize_draw_estimates(
    df: pl.DataFrame, methods: Sequence[str], n: int
) -> pl.DataFrame:
    rows = []
    for method in methods:
        sdf = df.filter(pl.col("method").eq(method))
        vals = sdf["latt"].to_numpy()
        ses = sdf["se"].to_numpy()
        truth = sdf["latet_true"].to_numpy()
        bias = vals - truth
        rows.append(
            {
                "method": method,
                "Av. Bias": float(bias.mean()),
                "Med. Bias": float(np.median(bias)),
                "RMSE": float(np.sqrt(np.mean(bias**2))),
                "Asy. V": float(np.mean(n * (ses**2))),
                "Cover": float(np.mean(np.abs(vals - truth) <= 1.96 * ses)),
                "CIL": float(np.mean(2 * 1.96 * ses)),
            }
        )
    return pl.DataFrame(rows)


def _toy_combo_name(or_on: str, ps_on: str) -> str:
    lookup = {
        ("linear", "linear"): "dgp1",
        ("linear", "nonlinear"): "dgp2",
        ("nonlinear", "linear"): "dgp3",
        ("nonlinear", "nonlinear"): "dgp4",
    }
    return lookup[(ps_on, or_on)]


psor = Literal["linear", "nonlinear"]
PsOrPair = tuple[psor, psor]


def _toy_combo_name_pair(dgp: int) -> PsOrPair:
    lookup: dict[PsOrPair, str] = {
        ("linear", "linear"): "dgp1",
        ("linear", "nonlinear"): "dgp2",
        ("nonlinear", "linear"): "dgp3",
        ("nonlinear", "nonlinear"): "dgp4",
    }
    return {v: k for k, v in lookup.items()}[f"dgp{dgp}"]


def _toy_combo_name_rev(dgp: int) -> dict[str, psor]:
    lookup: dict[PsOrPair, str] = {
        ("linear", "linear"): "dgp1",
        ("linear", "nonlinear"): "dgp2",
        ("nonlinear", "linear"): "dgp3",
        ("nonlinear", "nonlinear"): "dgp4",
    }
    ps_on, os_on = {v: k for k, v in lookup.items()}[f"dgp{dgp}"]
    return {"ps_on": ps_on, "os_on": os_on}


def _run_toy_binary_exp(
    n: int,
    reps: int,
    seed: int,
    balanced: bool,
    lam: float = 0.5,
    methods: Sequence[Method] | None = None,
    combos: Sequence[PsOrPair] | None = None,
) -> dict[str, pl.DataFrame]:
    from idid.sim import ate

    combos = list(
        combos
        or [
            # iterates as ps_on, or_on
            ("linear", "linear"),
            ("linear", "nonlinear"),
            ("nonlinear", "linear"),
            ("nonlinear", "nonlinear"),
        ]
    )
    sim_fn = sim_toy_binary_panel if balanced else sim_toy_binary_rc
    out: dict[str, pl.DataFrame] = {}

    methods = list(methods or METHODS_ALL)

    if not balanced:
        outcome = "Y"
        treatment = "D"
    else:
        outcome = "Y_t"
        treatment = "D_t"

    for ps_on, or_on in combos:
        rows: list[dict[str, float | str]] = []
        for b in tqdm.trange(
            reps, desc=f"{'panel' if balanced else 'rc'} {ps_on}/{or_on}"
        ):
            kwargs: dict[str, Any] = dict(
                n=n,
                tau=1.0,
                kappa=1.0,
                seed=seed + b,
                ps_on=ps_on,
                or_on=or_on,
            )
            if not balanced:
                kwargs["lam"] = lam
            df = sim_fn(**kwargs)
            latet_true, aet_true, ate_true = df.select(
                latet(), aet(), ate()
            ).row(0)
            for method in methods:
                res = estimate(
                    df,
                    cohort="E",
                    time="t",
                    outcome=outcome,
                    treatment=treatment,
                    unit="id",
                    covariates=["Z1", "Z2"],
                    control="never",
                    method=method,
                    balanced=balanced,
                    verbose=False,
                )
                est = res.estimates.row(0, named=True)
                rows.append(
                    {
                        "method": method,
                        "latt": float(est["latt"]),
                        "se": float(est["se"]),
                        "num": float(est["num"]),
                        "denom": float(est["denom"]),
                        "latet_true": float(latet_true),
                        "aet_true": float(aet_true),
                        "ate_true": float(ate_true),
                    }
                )
        out[_toy_combo_name(or_on, ps_on)] = _summarize_draw_estimates(
            pl.DataFrame(rows),
            n=n,
            methods=methods,
        )
    return out


def effbound_panel(
    n: int = 100_000,
    dgp: int = 1,
):
    (ps_on, os_on) = _toy_combo_name_pair(dgp)
    df = (
        sim_toy_binary_panel(n=n, extra=True, ps_on=ps_on, or_on=os_on)
        .with_columns(
            dm=pl.col("m").diff().over("id"),
            dg=pl.col("g").diff().over("id"),
            dY=pl.col("Y_t").diff().over("id"),
            dD=pl.col("D_t").diff().over("id"),
            E=pl.col("E").eq(2).cast(pl.Int8),
        )
        .filter(pl.col("t").eq(2))
    )
    dm, dg, dY, dD, p, E = pulls(df, ["dm", "dg", "dY", "dD", "pE", "E"])
    rho = E.mean()
    w_t = E / rho
    C = 1 - E
    w_c = C * p / (1 - p)
    w_c = w_c / w_c.mean()
    psi_a = (w_t - w_c) * (dD - dg)
    psi_b = (w_t - w_c) * (dY - dm)
    tau = 1
    tau_den = psi_a.mean()
    varphi = (1 / tau_den) * (psi_a - tau * psi_b)
    var = np.mean(np.square(varphi))
    return var


def effbound_rc(
    n: int = 100_000,
    dgp: int = 1,
):
    (ps_on, os_on) = _toy_combo_name_pair(dgp)
    df = sim_toy_binary_rc(
        n=n, extra=True, ps_on=ps_on, or_on=os_on
    ).with_columns(
        E=pl.col("E").eq(2).cast(pl.Int8),
        T=pl.col("T").eq(2).cast(pl.Int8),
    )
    Y, D, p, E, T = pulls(df, ["Y", "D", "pE", "E", "T"])

    # weights
    rho = E.mean()
    w_t_pre = (E * (1 - T)).astype(float)
    w_t_post = (E * T).astype(float)
    w_t_pre /= w_t_pre.mean()
    w_t_post /= w_t_post.mean()
    # w_{0, t}^{rc}
    w_c_pre = p * (1 - E) * (1 - T) / (1 - p)
    w_c_post = p * (1 - E) * T / (1 - p)
    w_c_pre /= w_c_pre.mean()
    w_c_post /= w_c_post.mean()

    w_t = w_t_post - w_t_pre
    w_c = w_c_post - w_c_pre
    w_t_p = E / rho  # treated weights panel

    def sel(e: int, t: int):
        return (E == e) & (T == t)

    # mean functions
    (
        m_t_pre,
        m_t_post,
        m_c_pre,
        m_c_post,
        g_t_pre,
        g_t_post,
        g_c_pre,
        g_c_post,
    ) = pulls(
        df,
        [
            "m_t_pre",
            "m_t_post",
            "m_c_pre",
            "m_c_post",
            "g_t_pre",
            "g_t_post",
            "g_c_pre",
            "g_c_post",
        ],
    )

    # joint mean functions
    m_t = T * m_t_post + (1 - T) * m_t_pre
    m_c = T * m_c_post + (1 - T) * m_c_pre
    g_t = T * g_t_post + (1 - T) * g_t_pre
    g_c = T * g_c_post + (1 - T) * g_c_pre

    psi_a1 = w_t * (Y - m_t) - w_c * (Y - m_c)
    psi_a2 = w_t_p * (m_t_post - m_t_pre - (m_c_post - m_c_pre))
    psi_a = psi_a1 + psi_a2

    psi_b1 = w_t * (D - g_t) - w_c * (D - g_c)
    psi_b2 = w_t_p * (g_t_post - g_t_pre - (g_c_post - g_c_pre))
    psi_b = psi_b1 + psi_b2

    num = psi_a.mean()
    den = psi_b.mean()
    tau = num / den
    tau_den = psi_a.mean()
    varphi = (1 / tau_den) * (psi_b - tau * psi_a)
    var = np.mean(np.square(varphi))
    return var


@app.command()
def exp1(
    n: int = 10_000,
    reps: int = 249,
    seed: int = 0,
    lam: float = 0.5,
    suffix: str = "",
    method: list[str] | None = typer.Option(None),
):
    raw_methods = method or list(METHODS_ALL)
    invalid = sorted(set(raw_methods) - set(METHODS_ALL))
    if invalid:
        raise typer.BadParameter(
            f"Invalid method(s): {', '.join(invalid)}. "
            f"Choose from: {', '.join(METHODS_ALL)}"
        )
    methods: list[Method] = list(raw_methods)  # type: ignore[assignment]
    print(f"Runing with: {n=}; {seed=}; {reps=}; {lam=}; {methods=}")
    print("Running panel experiments")
    panel = _run_toy_binary_exp(
        n=n,
        reps=reps,
        seed=seed,
        balanced=True,
        methods=methods,
    )
    for dgp, out in panel.items():
        print(f"Panel {dgp}:")
        _print_summary(out)
        out.write_csv(
            f"data/table_simple_panel_{dgp}_n{n}_reps{reps}{suffix}.csv"
        )
    print("Running RC experiments")
    rc = _run_toy_binary_exp(
        n=n,
        reps=reps,
        seed=seed,
        balanced=False,
        lam=lam,
        methods=methods,
    )
    for dgp, out in rc.items():
        print(f"RC {dgp}:")
        _print_summary(out)
        out.write_csv(f"data/table_simple_rc_{dgp}_n{n}_reps{reps}{suffix}.csv")


@app.command()
def exp1_effbounds():
    # Efficiency bounds
    res = {}

    for i in range(1, 5):
        print(f"DGP = {i}")

        panel = effbound_panel(n=250_000, dgp=i)
        rc = effbound_rc(n=250_000, dgp=i)
        print(f"Efficiency bound (rc): {rc:.2f}")
        print(f"Efficiency bound (panel): {panel:.2f}")

        res[i] = {
            "panel": panel,
            "rc": rc,
        }

    out = Path("output/effbounds.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w") as f:
        json.dump(res, f, indent=2)


@app.command()
def proc_exp1(
    n: int = 10_000,
    reps: int = 249,
):

    estimators = [
        "dr",
        "dml",
        "reg",
        "ipw",
        "std_ipw",
    ]

    with Path("output/effbounds.json").open("r") as f:
        effbounds = json.load(f)

    def _build_table(kind: str) -> tabx.Table:
        dfs = {
            i: pl.read_csv(
                f"data/table_simple_{kind}_dgp{i}_n{n}_reps{reps}.csv"
            )
            .filter(pl.col("method").is_in(estimators))
            .with_columns(pl.col("method").cast(pl.Enum(estimators)))
            .sort(pl.col("method"))
            for i in range(1, 5)
        }

        # DGP 2: OR correct, PS incorrect
        # DGP 3: OR incorrect, PS correct
        dfs[2], dfs[3] = dfs[3], dfs[2]

        def _get_tab(dgp: int) -> tabx.Table:
            df = dfs[dgp].with_columns(
                pl.selectors.float().round(3),
                pl.col("method").replace_strict(
                    {
                        "reg": (
                            r"$\hat{\tau}^{reg, p}_{e, t}$"
                            if kind == "panel"
                            else r"$\hat{\tau}^{reg, rc}_{e, t}$"
                        ),
                        "ipw": (
                            r"$\hat{\tau}^{ipw, p}_{e, t}$"
                            if kind == "panel"
                            else r"$\hat{\tau}^{ipw, rc}_{e, t}$"
                        ),
                        "std_ipw": (
                            r"$\hat{\tau}^{ipws, p}_{e, t}$"
                            if kind == "panel"
                            else r"$\hat{\tau}^{ipws, rc}_{e, t}$"
                        ),
                        "dr": (
                            r"$\hat{\tau}^{dr, p}_{e, t}$"
                            if kind == "panel"
                            else r"$\hat{\tau}^{dr, rc}_{e, t}$"
                        ),
                        "dml": (
                            r"$\hat{\tau}^{dml, p}_{e, t}$"
                            if kind == "panel"
                            else r"$\hat{\tau}^{dml, rc}_{e, t}$"
                        ),
                    }
                ),
            )
            label = f"Semiparametric efficiency bound: {effbounds[str(dgp)][kind]:.2f}"
            tab = tabx.simple_table(
                values=df.rows(), column_names=[""] + df.columns[1:]
            )
            mcr = tabx.multicolumn_row(
                full_naming(dgp), 6, pad_before=1, colspec="l"
            ) / tabx.multicolumn_row(label, 6, pad_before=1, colspec="l")
            header = mcr / tabx.Cmidrule(2, 7)
            tab = tab.insert_row(tabx.Midrule(), 1)
            return header / tab

        tab1 = _get_tab(1)
        tab2 = _get_tab(2)[:, 1:]
        tab3 = _get_tab(3)
        tab4 = _get_tab(4)[:, 1:]
        et = tabx.empty_table(tab1.nrows, 1)
        tab_upper = (tab1 | et) | tab2
        tab_lower = (tab3 | et) | tab4
        er = tabx.empty_table(1, tab_upper.ncols)
        return tab_upper / er / tab_lower

    panel_tab = _build_table("panel")
    rc_tab = _build_table("rc")
    panel_tab.save("output/table_simple_panel.tex")
    rc_tab.save("output/table_simple_rc.tex")
    print(panel_tab.compile("output/table_simple_panel.pdf"))
    print(rc_tab.compile("output/table_simple_rc.pdf"))


# NOTE: --- Simulation experiment 2 ---
@app.command()
def sim2(
    balanced: bool = False,
    n: int = 10_000,
    T: int = 4,
    B: int = 99,
    seed: int = 0,
    confounded: bool = True,
    method: Method = "dr",
    use_levels: bool = False,
    ns_est: str = "oreg",
    control: Control = "never",
    group: bool = False,
    max_l: int = 2,
):
    idid_rows = []
    agg_rows = []
    covariates = ["X"]
    test_rows = []
    E_cohorts = (E_treat := list(range(2, T + 1)))
    if control == "never":
        E_cohorts = [0] + E_cohorts
    else:
        # E_cohorts = [0] + E_cohorts
        E_cohorts = E_cohorts

    for b in trange(B):
        np.random.seed(seed + b)
        if balanced:
            df = sim_stag_panel(
                n=n,
                T=T,
                E_cohorts=E_cohorts,
                confounded=confounded,
            )
        else:
            df = sim_stag_rc(
                n=n,
                T=T,
                E_cohorts=E_cohorts,
                confounded=confounded,
            )

        idid_res = idid.estimate(
            df,
            cohort="E",
            time="t",
            outcome="Y_t",
            treatment="D_t",
            unit="id",
            control=control,
            covariates=covariates,
            method="dr",
            balanced=balanced,
            verbose=False,
        )
        resd = idid.agg_latt(idid_res, method="dynamic", max_l=max_l)
        idid_rows.append(idid_res.estimates.with_columns(b=pl.lit(b)))
        agg_rows.append(resd.estimates.with_columns(b=pl.lit(b)))

        # multplier bootstrap
        resdb = idid.agg_latt(
            idid_res, method="dynamic", boot=True, max_l=max_l
        )
        test_rows.append(
            {
                "simultaneous": resdb.estimates.select(
                    pl.col("lower").le(1).and_(pl.col("upper").ge(1)).all()
                ).item(),
                "pointwise": resd.estimates.select(
                    pl.col("lower").le(1).and_(pl.col("upper").ge(1)).all()
                ).item(),
            }
        )

    out = pl.concat(idid_rows)
    outagg = pl.concat(agg_rows)
    outtest = pl.DataFrame(test_rows).with_columns(pl.all().cast(pl.Int8))
    with pl.Config(tbl_rows=100, tbl_cols=20):
        print(
            ididr := out.group_by("E", "t")
            .agg(
                *[
                    pl.col(c).mean()
                    for c in [
                        "latt",
                        # "se",
                        "num",
                        "denom",
                    ]
                ],
                att_std=pl.col("latt").std(),
            )
            .sort("E", "t")
            .with_columns(pl.selectors.float().round(3))
        )
        print("Dynamic effects average:")
        print(outagg.group_by("l").agg(pl.col("latt").mean()).sort("l"))
        print("Test all dynamic horizon:")
        print(outtest.select(pl.all().mean()))

    kind = "panel" if balanced else "rc"
    out.write_csv(f"data/sim_full_{kind}_{control}_n{n}_b{B}.csv")
    outagg.write_csv(f"data/agg_sim_full_{kind}_{control}_n{n}_b{B}.csv")
    outtest.write_csv(f"data/agg_sim_full_tests_{kind}_{control}_n{n}_b{B}.csv")


@app.command()
def sim2_diff(
    balanced: bool = False,
    n: int = 10_000,
    T: int = 4,
    B: int = 99,
    seed: int = 0,
    confounded: bool = True,
    method: Method = "dr",
    use_levels: bool = True,
    ns_est: str = "logit",
    control: Control = "never",
    max_l: int = 2,
):
    agg_rows = []
    test_rows = []
    covariates = ["X"]
    E_cohorts = (E_treat := list(range(2, T + 1)))
    if control == "never":
        E_cohorts = [0] + E_cohorts
    else:
        # E_cohorts = [0] + E_cohorts
        E_cohorts = E_cohorts

    if ns_est == "logit" and not use_levels:
        raise ValueError(
            "Have to use levels when using Logit for Δ_{t-e+1} D_{t}"
            "i.e. model P(D_{t} | X) and P(D_{e - 1} | X) separately."
        )

    for b in trange(B):
        np.random.seed(seed + b)
        if balanced:
            df = sim_stag_panel(
                n=n,
                T=T,
                E_cohorts=E_cohorts,
                confounded=confounded,
                with_group=True,
            )
        else:
            df = sim_stag_rc(
                n=n,
                T=T,
                E_cohorts=E_cohorts,
                confounded=confounded,
                with_group=True,
            )

        ests = dict()
        for f in [0, 1]:
            res = idid.estimate(
                df.filter(
                    pl.col("F").eq(f),
                ).with_columns(
                    id=pl.lit("M" if f == 0 else "F")
                    + pl.col("id").cast(pl.Utf8),
                ),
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
            resd = idid.agg_latt(res, method="dynamic", max_l=max_l)
            agg_rows.append(
                resd.estimates.with_columns(b=pl.lit(b), F=pl.lit(f))
            )

        resd_diff = idid.agg_latt(
            group_diff_idid(ests[1], ests[0]),
            method="dynamic",
            boot=False,
            max_l=max_l,
        )
        resdb_diff = idid.agg_latt(
            group_diff_idid(ests[1], ests[0]),
            method="dynamic",
            boot=True,
            max_l=max_l,
        )
        agg_rows.append(
            resd_diff.estimates.with_columns(b=pl.lit(b), F=pl.lit(2))
        )
        test_rows.append(
            {
                "b": b,
                "F": 2,
                "simultaneous": resdb_diff.estimates.select(
                    pl.col("lower")
                    .le(-0.5)
                    .and_(pl.col("upper").ge(-0.5))
                    .all()
                ).item(),
                "pointwise": resd_diff.estimates.select(
                    pl.col("lower")
                    .le(-0.5)
                    .and_(pl.col("upper").ge(-0.5))
                    .all()
                ).item(),
            }
        )

    outagg = pl.concat(agg_rows)
    outtest = pl.DataFrame(test_rows).with_columns(
        pl.col("simultaneous", "pointwise").cast(pl.Int8)
    )
    with pl.Config(tbl_rows=100, tbl_cols=20):
        print(
            ididr := outagg.group_by("F", "l")
            .agg(
                *[pl.col(c).mean() for c in ["latt"]],
                att_std=pl.col("latt").std(),
            )
            .with_columns(pl.selectors.float().round(3))
            .sort("F", "l")
        )
        print("Test all dynamic horizon:")
        print(
            outtest.group_by("F").agg(
                pl.col("simultaneous", "pointwise").mean()
            )
        )

    kind = "panel" if balanced else "rc"
    outagg.write_csv(f"data/agg_group_sim_full_{kind}_{control}_n{n}_b{B}.csv")
    outtest.write_csv(
        f"data/agg_group_sim_full_tests_{kind}_{control}_n{n}_b{B}.csv"
    )


@app.command()
def proc_exp2(
    n: int = 10_000,
    B: int = 99,
):
    from pathlib import Path

    import polars as pl

    dfs = []
    for kind, control in itertools.product(
        ["panel", "rc"], ["never", "notyet"]
    ):
        path = Path(f"data/sim_full_{kind}_{control}_n{n}_b{B}.csv")
        dfs.append(
            pl.read_csv(path)
            .with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
            .filter(pl.col("E").le(4), pl.col("t").le(4))
        )

    df = (
        pl.concat(dfs)
        .select(["E", "t", "latt", "kind", "control"])
        .with_columns(cell=pl.format("({}, {})", pl.col("E"), pl.col("t")))
    )
    with pl.Config(tbl_rows=100, tbl_cols=10):
        print(
            df.group_by("E", "t", "kind", "control")
            .agg(
                pl.col("latt").min().alias("min"),
                pl.col("latt").max().alias("max"),
            )
            .with_columns(pl.selectors.float().round(3))
        )

    # fixed cell ordering
    cell_order = (
        df.select("E", "t", "cell")
        .unique()
        .sort(["E", "t"])
        .get_column("cell")
        .to_list()
    )

    set_paper_plot_theme(xtick_labelsize=7)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=False)
    axes = axes.ravel()

    panels = [
        ("panel", "never", "Panel, never-exposed", "A"),
        ("panel", "notyet", "Panel, not-yet-exposed", "B"),
        ("rc", "never", "Repeated cross-sections, never-exposed", "C"),
        ("rc", "notyet", "Repeated cross-sections, not-yet-exposed", "D"),
    ]

    for ax, (kind, control, title, panel_label) in zip(
        axes, panels, strict=True
    ):
        ss = (
            df.filter(
                pl.col("kind") == kind,
                pl.col("control") == control,
            )
            .with_columns(pl.col("cell").cast(pl.Enum(cell_order)))
            .to_pandas()
        )
        sns.violinplot(
            data=ss,
            x="cell",
            y="latt",
            order=cell_order,
            inner="quartile",
            cut=0,
            linewidth=0.8,
            color="#56B4E9",
            saturation=0.9,
            ax=ax,
        )
        ax.axhline(
            1.0,
            linestyle=(0, (4, 2)),
            linewidth=0.8,
            color="0.25",
            zorder=0,
        )
        ax.axhline(0, linewidth=0.5, color="0.85", zorder=0)

        ax.set_title(title, pad=4)
        ax.text(
            -0.08,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        lo, hi = np.quantile(ss["latt"], [0.01, 0.99])
        pad = 0.05 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(False)
        sns.despine(ax=ax, offset=3, trim=True)

    axes[0].set_ylabel("Estimate")
    axes[2].set_ylabel("Estimate")
    axes[1].set_ylabel("")
    axes[3].set_ylabel("")

    fig.legend(
        handles=[
            plt.Line2D(
                [0],
                [0],
                color="#56B4E9",
                linewidth=5,
                label="Estimates",
            ),
            plt.Line2D(
                [0],
                [0],
                color="0.25",
                linestyle=(0, (4, 2)),
                linewidth=0.8,
                label="True value = 1",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.4,
    )

    fig.supxlabel(r"$(E,t)$", y=0.08, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2, h_pad=1.4)

    out = f"output/sim2_dr_violin_n{n}_b{B}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print(out)


@app.command()
def proc_exp2_agg(
    n: int = 10_000,
    B: int = 99,
):
    from pathlib import Path

    import polars as pl

    dfs = []
    for kind, control in itertools.product(
        ["panel", "rc"], ["never", "notyet"]
    ):
        path = Path(f"data/agg_sim_full_{kind}_{control}_n{n}_b{B}.csv")
        dfs.append(
            pl.read_csv(path).with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
        )
    df = (
        pl.concat(dfs)
        .select(["l", "latt", "kind", "control"])
        .filter(
            # NOTE:
            # filter out k = 3 effect; not present in the case of nye controls
            pl.col("l").le(2)
        )
    )
    with pl.Config(tbl_rows=100, tbl_cols=10):
        print(
            df.group_by("l", "kind", "control")
            .agg(
                pl.col("latt").min().alias("min"),
                pl.col("latt").max().alias("max"),
            )
            .with_columns(pl.selectors.float().round(3))
        )

    k_order = df.select("l").unique().sort("l").get_column("l").to_list()
    pdf = df.with_columns(
        pl.col("kind").replace_strict(
            {"panel": "Panel", "rc": "Repeated cross-sections"}
        ),
        pl.col("control").replace_strict(
            {"never": "Never-exposed", "notyet": "Not-yet-exposed"}
        ),
        pl.format("$l={}$", pl.col("l")).alias("case"),
    ).to_pandas()

    set_paper_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharey=False)
    palette = {"Never-exposed": "#0072B2", "Not-yet-exposed": "#D55E00"}
    titles = [("Panel", "A"), ("Repeated cross-sections", "B")]
    k_order_labels = [f"$l={k}$" for k in k_order]

    for ax, (title, panel_label) in zip(axes, titles, strict=True):
        ss = pdf[pdf["kind"] == title]
        sns.violinplot(
            data=ss,
            x="case",
            y="latt",
            hue="control",
            order=k_order_labels,
            hue_order=list(palette),
            inner="quartile",
            cut=0,
            linewidth=0.8,
            palette=palette,
            saturation=0.9,
            ax=ax,
        )
        ax.axhline(
            1.0,
            linestyle=(0, (4, 2)),
            linewidth=0.8,
            color="0.25",
            zorder=0,
        )
        ax.axhline(0, linewidth=0.5, color="0.85", zorder=0)
        ax.set_title(title, pad=4)
        ax.text(
            -0.08,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax.set_xlabel("")
        ax.set_ylabel("Estimate" if ax is axes[0] else "")
        lo, hi = np.quantile(ss["latt"], [0.01, 0.99])
        pad = 0.05 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(False)
        sns.despine(ax=ax, offset=3, trim=True)
        if ax.legend_ is not None:
            ax.legend_.remove()

    fig.legend(
        handles=[
            plt.Line2D(
                [0],
                [0],
                color=palette["Never-exposed"],
                linewidth=5,
                label="Never-exposed",
            ),
            plt.Line2D(
                [0],
                [0],
                color=palette["Not-yet-exposed"],
                linewidth=5,
                label="Not-yet-exposed",
            ),
            plt.Line2D(
                [0],
                [0],
                color="0.25",
                linestyle=(0, (4, 2)),
                linewidth=0.8,
                label="True value = 1",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.4,
    )

    fig.supxlabel("Event time", y=0.08, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.3)
    out = Path(f"output/sim2_dr_agg_violin_n{n}_b{B}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


@app.command()
def proc_exp2_group(
    n: int = 10_000,
    B: int = 99,
):
    from pathlib import Path

    import polars as pl

    dfs: list[pl.DataFrame] = []
    tests: list[pl.DataFrame] = []
    for kind, control in itertools.product(
        ["panel", "rc"], ["never", "notyet"]
    ):
        dfs.append(
            pl.read_csv(
                f"data/agg_group_sim_full_{kind}_{control}_n{n}_b{B}.csv"
            ).with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
        )
        tests.append(
            pl.read_csv(
                Path(
                    f"data/agg_group_sim_full_tests_{kind}_{control}_n{n}_b{B}.csv"
                )
            ).with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
        )
    df = (
        pl.concat(dfs)
        .select(["l", "F", "latt", "kind", "control"])
        .filter(
            # filter out k = 3 effect; not present in the case of nye controls
            pl.col("l").le(2)
        )
    )
    with pl.Config(tbl_rows=100, tbl_cols=10):
        print(
            df.group_by("l", "F", "kind", "control")
            .agg(
                pl.col("latt").min().alias("min"),
                pl.col("latt").median().alias("median"),
                pl.col("latt").mean().alias("mean"),
                pl.col("latt").max().alias("max"),
            )
            .with_columns(pl.selectors.float().round(3))
        )

    _pdf = df.with_columns(
        pl.col("kind").replace_strict(
            {"panel": "Panel", "rc": "Repeated cross-sections"}
        ),
        pl.col("F")
        .replace_strict(
            {
                0: "$F = 0$",
                1: "$F = 1$",
                2: "Difference",
            }
        )
        .alias("F_label"),
        pl.format("$l={}$", pl.col("l")).alias("case"),
    )

    pdf = _pdf.to_pandas()

    set_paper_plot_theme()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=False)
    axes = axes.ravel()
    palette = {
        "$F = 0$": "#0072B2",
        "$F = 1$": "#009E73",
        "Difference": "#D55E00",
    }
    case_order = [
        f"$l={k}$" for k in sorted(df.get_column("l").unique().to_list())
    ]
    panels = [
        ("Panel", "never", "Panel, never-exposed", "A"),
        ("Panel", "notyet", "Panel, not-yet-exposed", "B"),
        (
            "Repeated cross-sections",
            "never",
            "Repeated cross-sections, never-exposed",
            "C",
        ),
        (
            "Repeated cross-sections",
            "notyet",
            "Repeated cross-sections, not-yet-exposed",
            "D",
        ),
    ]

    true_vals = {
        "$F = 0$": 1.0,
        "$F = 1$": 0.5,
        "Difference": -0.5,
    }
    for ax, (kind, control, title, panel_label) in zip(
        axes, panels, strict=True
    ):
        ss = pdf[(pdf["kind"] == kind) & (pdf["control"] == control)]
        sns.violinplot(
            data=ss,
            x="case",
            y="latt",
            hue="F_label",
            order=case_order,
            hue_order=list(palette),
            inner="quartile",
            cut=0,
            linewidth=0.8,
            palette=palette,
            saturation=0.9,
            ax=ax,
        )
        ax.set_title(title, pad=4)
        ax.text(
            -0.08,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax.set_xlabel("")
        ax.set_ylabel("Estimate" if ax in (axes[0], axes[2]) else "")
        for label, val in true_vals.items():
            ax.axhline(
                val,
                linestyle=(0, (4, 2)),
                linewidth=0.8,
                color=palette[label],
                alpha=0.75,
                zorder=0,
            )
        ax.axhline(0, linewidth=0.5, color="0.85", zorder=0)
        ax.grid(False)
        ax.tick_params(axis="x", labelrotation=0)
        lo, hi = np.quantile(ss["latt"], [0.01, 0.99])
        pad = 0.05 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        sns.despine(ax=ax, offset=3, trim=True)
        if ax.legend_ is not None:
            ax.legend_.remove()

    fig.legend(
        handles=[
            plt.Line2D([0], [0], color=palette[label], linewidth=5, label=label)
            for label in palette
        ]
        + [
            plt.Line2D(
                [0],
                [0],
                color="0.25",
                linestyle=(0, (4, 2)),
                linewidth=0.8,
                label="Dashed lines: true values",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.4,
    )

    fig.supxlabel("Event time", y=0.08, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2, h_pad=1.4)
    out = Path(f"output/sim2_dr_group_violin_n{n}_b{B}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


@app.command()
def proc_exp2_tests(
    n: int = 10_000,
    n_group: int = 20_000,
    B: int = 499,
):
    tests = []
    for kind, control in itertools.product(
        ["panel", "rc"], ["never", "notyet"]
    ):
        tests.append(
            pl.read_csv(
                Path(f"data/agg_sim_full_tests_{kind}_{control}_n{n}_b{B}.csv")
            ).with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
        )
    # tests
    df_tests = pl.concat(tests)
    gp = df_tests.group_by("kind", "control").agg(pl.all().mean())
    gp = (
        gp.pivot(
            "kind",
            values=["simultaneous", "pointwise"],
            index=["control"],
        )
        .select(
            "control",
            "pointwise_panel",
            "simultaneous_panel",
            "pointwise_rc",
            "simultaneous_rc",
        )
        .with_columns(pl.selectors.float().round(3))
    )
    tab_full = tabx.simple_table(
        gp.with_columns(
            pl.col("control")
            .replace_strict(
                {"never": "Never-exposed", "notyet": "Not-yet-exposed"}
            )
            .cast(pl.Enum(["Never-exposed", "Not-yet-exposed"])),
        )
        .sort("control")
        .rows(),
        column_names=[""] + ["Pointwise", "Simultaneous"] * 2,
        col_maps=tabx.ColMap(
            {
                (2, 3): "Panel",
                (4, 5): "Repeated Cross-Sections",
            }
        ),
    )
    tab_full.compile(f"output/coverage_agg_n{n}_b{B}.pdf")

    # Group
    tests: list[pl.DataFrame] = []
    for kind, control in itertools.product(
        ["panel", "rc"], ["never", "notyet"]
    ):
        tests.append(
            pl.read_csv(
                Path(
                    f"data/agg_group_sim_full_tests_{kind}_{control}_n{n_group}_b{B}.csv"
                )
            ).with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
        )
    df_tests = pl.concat(tests)
    gp = df_tests.group_by("kind", "control").agg(pl.all().mean())
    gp = (
        gp.pivot(
            "kind",
            values=["simultaneous", "pointwise"],
            index=["control"],
        )
        .select(
            "control",
            "pointwise_panel",
            "simultaneous_panel",
            "pointwise_rc",
            "simultaneous_rc",
        )
        .with_columns(pl.selectors.float().round(3))
    )
    tab = tabx.simple_table(
        gp.with_columns(
            pl.col("control")
            .replace_strict(
                {"never": "Never-exposed", "notyet": "Not-yet-exposed"}
            )
            .cast(pl.Enum(["Never-exposed", "Not-yet-exposed"])),
        )
        .sort("control")
        .rows(),
        column_names=[""] + ["Pointwise", "Simultaneous"] * 2,
        col_maps=tabx.ColMap(
            {
                (2, 3): "Panel",
                (4, 5): "Repeated Cross-Sections",
            }
        ),
    )
    tab.compile(f"output/coverage_group_n{n}_b{B}.pdf")

    tab_all = (
        tab_full
        /
        # tabx.empty_table(nrows=1, ncols=tab_full.shape[1])
        tabx.Midrule()
        / tab[3:]
    )
    mr1 = tabx.multirow_column("Pooled", 2, pad_before=3)
    mr = mr1 / tabx.multirow_column("Group", 2, pad_before=1)
    (mr | tab_all).compile("output/coverage_all.pdf")


@app.command()
def proc_exp2_group_table(
    n: int = 10_000,
    B: int = 99,
):

    import polars as pl

    dfs: list[pl.DataFrame] = []
    for kind, control in itertools.product(
        ["panel", "rc"], ["never", "notyet"]
    ):
        dfs.append(
            pl.read_csv(
                f"data/agg_group_sim_full_{kind}_{control}_n{n}_b{B}.csv"
            ).with_columns(
                kind=pl.lit(kind),
                control=pl.lit(control),
            )
        )
    df = (
        pl.concat(dfs)
        .select(["l", "F", "latt", "kind", "control"])
        .filter(
            # filter out k = 3 effect; not present in the case of nye controls
            pl.col("l").le(2)
        )
    )

    _pdf = df.with_columns(
        pl.col("kind").replace_strict(
            {"panel": "Panel", "rc": "Repeated cross-sections"}
        ),
        pl.col("F")
        .replace_strict(
            {
                0: "Group 0",
                1: "Group 1",
                2: "Difference Group 1 - Group 0",
            }
        )
        .alias("F_label"),
        pl.format("k={}", pl.col("l")).alias("case"),
    )

    stat_cols = ["mean", "sd", "median", "p05", "p25", "p75", "p95"]
    stat_labels = {
        "mean": "Mean",
        "sd": "SD",
        "median": "Median",
        "p05": "5\\%",
        "p25": "25\\%",
        "p75": "75\\%",
        "p95": "95\\%",
    }
    stat_order = {name: i for i, name in enumerate(stat_cols)}
    group_order = {
        "Group 0": 0,
        "Group 1": 1,
        "Difference Group 1 - Group 0": 2,
    }
    gp = (
        _pdf.group_by("F_label", "kind", "l", "control")
        .agg(
            pl.col("latt").mean().alias("mean"),
            pl.col("latt").std().alias("sd"),
            pl.col("latt").median().alias("median"),
            pl.col("latt").quantile(0.05).alias("p05"),
            pl.col("latt").quantile(0.25).alias("p25"),
            pl.col("latt").quantile(0.75).alias("p75"),
            pl.col("latt").quantile(0.95).alias("p95"),
        )
        .unpivot(
            index=["kind", "control", "l", "F_label"],
            on=stat_cols,
            variable_name="stat",
            value_name="value",
        )
        .with_columns(
            pl.col("stat").replace_strict(stat_labels).alias("stat_label"),
            pl.col("stat").replace_strict(stat_order).alias("stat_order"),
            pl.col("F_label").replace_strict(group_order).alias("group_order"),
        )
    )

    def _get_gp(control: str, kind: str):
        return (
            gp.filter(pl.col("control").eq(control), pl.col("kind").eq(kind))
            .pivot(
                on="F_label",
                index=["l", "stat_label", "stat_order"],
                values="value",
            )
            .sort("l", "stat_order")
            .select(
                "l",
                "stat_label",
                "Group 0",
                "Group 1",
                "Difference Group 1 - Group 0",
            )
            .rename({"Difference Group 1 - Group 0": "Diff"})
        )

    def tab_from_gp(
        gp: pl.DataFrame,
        **kwargs,
    ) -> tabx.Table:
        return tabx.simple_table(
            gp.with_columns(pl.selectors.numeric().round(3)).rows(),
            column_names=[
                "$l$",
                "Stat.",
                "Group 0",
                "Group 1",
                "Diff",
            ],
            **kwargs,
        )

    panel_tab = tab_from_gp(
        _get_gp("notyet", "Panel"),
        col_maps=tabx.ColMap({(3, 5): "Not-Yet-Exposed"}),
    ) | tab_from_gp(
        _get_gp("never", "Panel"),
        col_maps=tabx.ColMap({(3, 5): "Never"}),
    )
    rc_tab = tab_from_gp(
        _get_gp("notyet", "Repeated cross-sections"),
        col_maps=tabx.ColMap({(3, 5): "Not-Yet-Exposed"}),
    ) | tab_from_gp(
        _get_gp("never", "Repeated cross-sections"),
        col_maps=tabx.ColMap({(3, 5): "Never"}),
    )

    tab = panel_tab / tabx.Midrule() / rc_tab[2:]
    print(tab.compile("output/tab_sim2.pdf"))


# NOTE: --- Simulation experiment 3 ---
@app.command()
def sim_onesided_mper(
    B: int = 999,
    balanced: bool = True,
    n: int = 10_000,
    seed: int = 0,
):
    T = 5
    E_cohorts = [0, 2, 3, 4, 5]
    idid_rows = []
    csa_rows = []
    oracle_ests_all = []

    for b in trange(B):
        np.random.seed(seed + b)
        if balanced:
            df = sim_stag_panel(
                n=n,
                T=T,
                E_cohorts=E_cohorts,
                confounded=True,
                onesided=True,
                te_varying=True,
                include_extras=True,  # Need Y1_t, Y0_t for oracle ATE etc
            )
        else:
            df = sim_stag_rc(
                n=n,
                T=T,
                E_cohorts=E_cohorts,
                confounded=True,
                onesided=True,
                te_varying=True,
                include_extras=True,
            )

        idid_res = idid.estimate(
            df,
            cohort="E",
            time="t",
            outcome="Y_t",
            treatment="D_t",
            unit="id",
            control="never",
            method="dr",
            balanced=balanced,
            verbose=False,
        )
        csa_res = csa.estimate(
            df,
            cohort="G",
            time="t",
            outcome="Y_t",
            unit="id",
            control="never",
            verbose=False,
        )

        # Bloom result; oracle ATT(g, t);s
        # Compute oracle ATT(g, t, e) = E[Y_t(g) - Y_t(0) | G_g = 1, E_e = 1]
        atts = (
            df.filter(pl.col("G").gt(0), pl.col("t").ge(pl.col("G")))
            .group_by("E", "G", "t")
            .agg(ate())
            .sort("E", "G", "t")
        )

        # compute weights P(G_g = 1 | D_t = 1)
        gp = (
            df.filter(pl.col("G").gt(0))
            .group_by("E", "G")
            .agg(pl.len().alias("N"))
            .sort("E", "G")
            .with_columns(pl.col("N").sum().over("E").alias("Nc"))
            .with_columns(
                pl.col("N").truediv(pl.col("Nc")).alias("probs"),
                pl.col("G").sub(pl.col("E")).add(1).truediv(2).alias("K"),
            )
        )
        G = pull(gp, "G")  # Treatment absorbing
        E = pull(gp, "E")
        N = pull(gp, "N")

        attgtes_all = pull(atts, "ATE")
        Gvs = pull(atts, "G")
        Evs = pull(atts, "E")
        ts = pull(atts, "t")

        oracle = []
        for e, t in zip(E, G):
            me = E == e
            mg = G <= t
            Nt = N[me & mg].sum()
            p = N[me & mg] / Nt
            # Select oracle ATT(g, t, e), g <= t, for given E = e
            attgtes = attgtes_all[(Gvs <= t) & (ts == t) & (Evs == e)]
            est = np.sum(p * attgtes)
            oracle.append((e, t, np.sum(p * attgtes)))
            oracle_ests_all.append(
                # all estimates, weights etc.
                dict(
                    E=e,
                    t=t,
                    b=b,
                    Gs=G[mg & me],
                    est=est,
                    p=p,
                    atts=attgtes,
                )
            )
        dfo = pl.DataFrame(oracle, schema=["E", "t", "oracle"], orient="row")
        res = idid_res.estimates.join(dfo, on=["E", "t"]).with_columns(
            b=pl.lit(b), estimator=pl.lit("idid")
        )

        idid_rows.append(res)
        csa_rows.append(
            csa_res.estimates.with_columns(b=pl.lit(b), estimator=pl.lit("csa"))
        )

    out = pl.concat(idid_rows)
    out_csa = pl.concat(csa_rows)
    with pl.Config(tbl_rows=100, tbl_cols=20):
        print(
            ididr := out.group_by("estimator", "E", "t")
            .agg(
                *[
                    pl.col(c).mean()
                    for c in [
                        "latt",
                        "oracle",
                        # "se",
                        "num",
                        "denom",
                    ]
                ],
                att_std=pl.col("latt").std(),
            )
            .sort("estimator", "E", "t")
            .drop("estimator")
            .with_columns(pl.selectors.float().round(3))
        )
        print(
            csar := out_csa.filter(pl.col("t").ge(pl.col("G")))
            .group_by("estimator", "G", "t")
            .agg(
                *[pl.col(c).mean() for c in ["att"]],
                att_std=pl.col("att").std(),
            )
            .sort("estimator", "G", "t")
            .drop("estimator")
            .with_columns(pl.selectors.float().round(3))
        )

    kind = "panel" if balanced else "rc"

    payload = {
        "latt": ididr.to_dicts(),
        "csa": csar.to_dicts(),
        "oracle": oracle_ests_all,
    }

    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()

        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(f"data/sim_onesided_{kind}_n{n}_b{B}.json", "w") as f:
        json.dump(payload, f, indent=2, default=convert)


@app.command()
def proc_sim_onesided_mper(
    B: int = 999,
    n: int = 10_000,
):

    def _construct_table(df_latt: pl.DataFrame, df_csa: pl.DataFrame):
        df_latt = (
            df_latt.with_columns(
                pl.format("({}, {})", pl.col("E"), pl.col("t")).alias("(e, t)")
            )
            .drop("num", "denom", "E", "t")
            .select("(e, t)", "oracle", "latt", "att_std")
            .rename(
                {
                    "(e, t)": r"$(e, t)$",
                    "oracle": "Oracle",
                    "att_std": "SD",
                    "latt": r"$LATT(e, t)$",
                }
            )
        )
        df_csa = (
            df_csa.with_columns(
                pl.format("({}, {})", pl.col("G"), pl.col("t")).alias("(g, t)")
            )
            .select("(g, t)", "att", "att_std")
            .rename(
                {
                    "(g, t)": r"$(g, t)$",
                    "att_std": "SD",
                    "att": r"$ATT(g, t)$",
                }
            )
        )
        tab_latt = tabx.simple_table(
            values=df_latt.rows(),
            column_names=df_latt.columns,
            col_maps=tabx.ColMap(
                {(1, 4): "IDiD"},
                include_cmidrule=True,
            ),
        ).insert_row(tabx.Midrule(), 3)
        tab_csa = tabx.simple_table(
            values=df_csa.rows(),
            column_names=df_csa.columns,
            col_maps=tabx.ColMap(
                {(1, 3): "CSA"},
                include_cmidrule=True,
            ),
        ).insert_row(tabx.Midrule(), 3)
        et = tabx.empty_table(tab_latt.nrows, 1)
        tab = tab_latt | et | tab_csa
        return tab

    with open(f"data/sim_onesided_panel_n{n}_b{B}.json") as f:
        data_panel = json.load(f)
    dfp_latt = pl.DataFrame(data_panel["latt"])
    dfp_csa = pl.DataFrame(data_panel["csa"])
    tabp = _construct_table(dfp_latt, dfp_csa)

    with open(f"data/sim_onesided_rc_n{n}_b{B}.json") as f:
        data = json.load(f)
    dfp_latt = pl.DataFrame(data["latt"])
    dfp_csa = pl.DataFrame(data["csa"])
    tabrc = _construct_table(dfp_latt, dfp_csa)

    cmid = tabx.Cmidrule(1, 8)
    hp = tabx.multicolumn_row("Panel Data", 8, colspec="c") / cmid
    hrc = tabx.multicolumn_row("Repeated cross-section", 8, colspec="c") / cmid
    h = hp | hrc
    tab = h / (tabp | tabrc)
    # export
    print(tab.compile("output/onesided_table.pdf"))

    # Example: estimate of LATT(2, 4)
    print("\nExample: LATT(2, 4) with absorbing treatment")
    oracle_ests = data_panel["oracle"]
    ps_all = np.vstack(
        [c["p"] for c in oracle_ests if c["E"] == 2 and c["t"] == 4]
    )
    atts_all = np.vstack(
        [c["atts"] for c in oracle_ests if c["E"] == 2 and c["t"] == 4]
    )
    atts, ps = atts_all.mean(0).round(3), ps_all.mean(0).round(3)
    _sum = " + ".join([rf"{a} \cdot {b}" for a, b in zip(atts, ps)])
    output = f"""& = {_sum}
\\\\
    & = {np.sum(atts * ps).round(3)}
"""
    with open("output/latt24_example.tex", "w") as f:
        f.write(output)
    print(output)

    true_attgte = np.array([1.5, 1.0, 0.5])  # ATT(g, t, e)
    print(np.sum(ps_all.mean(axis=0) * true_attgte))
    print(np.sum(ps_all.mean(axis=0) * atts))


if __name__ == "__main__":
    app()
