"""Aggregate the main grid + Pendulum reproduction into tables, tests and figures.

    python scripts/analyze.py

Inputs : results/raw/main_*/seed*/{final_eval_days,eval_curve,final_eval_traces}.csv
         results/raw/repro_pendulum/*/seed*/eval_curve.csv
         results/processed/cgm_ablation.csv           (optional; from cgm_ablation.py)
Outputs: results/processed/{per_run,summary_main,hypothesis_tests,pendulum_summary}.csv
         results/processed/table_main.tex
         results/figures/*.pdf (+ .png previews)

Statistics: the unit of analysis is the training seed (n = 5 per cell); each run's
score is its mean over the same 20 held-out days. Intervals are 95% t-intervals over
seeds. Within-policy lag effects are paired by seed (same initialisation and
training-env seeds); between-policy comparisons are treated as independent samples.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, FIG = ROOT / "results" / "raw", ROOT / "results" / "processed", ROOT / "results" / "figures"
PROC.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

POLICIES = ["mlp", "stack", "lstm"]
SHORT = {"mlp": "MLP", "stack": "MLP + stack", "lstm": "LSTM"}
LABEL = {"mlp": "MLP PPO", "stack": "MLP PPO + 4-frame stack", "lstm": "RecurrentPPO (LSTM)"}
# Validated categorical palette (slots 1-3); markers give a second, non-colour encoding.
COLOR = {"mlp": "#2a78d6", "stack": "#eb6834", "lstm": "#1baf7a"}
MARKER = {"mlp": "o", "stack": "s", "lstm": "^"}
LAGS = [0, 5, 10, 15]
METRICS = ["tir_70_180", "tbr_70", "tbr_54", "tar_180", "tar_250", "mean_bg", "cv_bg",
           "lbgi", "hbgi", "terminated_early"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.5, "lines.linewidth": 1.5,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
COL_W = 3.45  # IEEE single-column width (inches)


def tci(x) -> tuple[float, float, float]:
    """Mean and 95% t-interval half-width."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h), float(x.std(ddof=1))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# ------------------------------------------------------------------ load main grid
def load_runs(prefix: str = "main") -> pd.DataFrame:
    rows = []
    for f in sorted(RAW.glob(f"{prefix}_*/seed*/final_eval_days.csv")):
        m = re.match(rf"{prefix}_(\w+?)_lag(\d+)$", f.parent.parent.name)
        d = pd.read_csv(f)
        rows.append({"policy": m[1], "lag": int(m[2]), "seed": int(f.parent.name[4:]),
                     **d[METRICS].mean().to_dict()})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["terminated_early"] *= 100  # % of days
    return df.sort_values(["policy", "lag", "seed"]).reset_index(drop=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (p, lag), g in df.groupby(["policy", "lag"]):
        row = {"policy": p, "lag": lag, "n_seeds": len(g)}
        for m in METRICS:
            mu, h, sd = tci(g[m])
            row.update({f"{m}_mean": mu, f"{m}_ci95": h, f"{m}_sd": sd})
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ hypothesis tests
def per_seed_slope(g: pd.DataFrame, metric="tir_70_180") -> pd.Series:
    return g.groupby("seed").apply(lambda s: np.polyfit(s["lag"], s[metric], 1)[0], include_groups=False)


def tests(df: pd.DataFrame) -> pd.DataFrame:
    piv = df.pivot_table(index=["policy", "seed"], columns="lag", values="tir_70_180")
    lags = sorted(df.lag.unique())
    lmax = lags[-1]
    rows = []
    # H1 (and the same check for every policy): does TIR fall with lag?
    for p in POLICIES:
        slope = per_seed_slope(df[df.policy == p])
        mu, h, _ = tci(slope)
        w = stats.wilcoxon(slope, alternative="less") if np.any(slope != 0) else None
        fr = stats.friedmanchisquare(*[piv.loc[p][L] for L in lags])
        drop = piv.loc[p][0] - piv.loc[p][lmax]
        dmu, dh, _ = tci(drop)
        rows += [
            {"test": f"H1-style trend [{p}]", "quantity": "TIR slope vs lag (pp per min), per seed",
             "estimate": mu, "ci95": h, "stat": w.statistic if w else np.nan,
             "p": w.pvalue if w else np.nan, "method": "one-sided Wilcoxon signed-rank (slope < 0), n=5"},
            {"test": f"Lag effect [{p}]", "quantity": f"Friedman across {len(lags)} lags",
             "estimate": np.nan, "ci95": np.nan, "stat": fr.statistic, "p": fr.pvalue,
             "method": "Friedman, blocks = seeds"},
            {"test": f"TIR drop 0->{lmax} min [{p}]", "quantity": f"TIR(0) - TIR({lmax}) (pp), paired by seed",
             "estimate": dmu, "ci95": dh, "stat": np.nan, "p": np.nan, "method": "t-interval"},
        ]
    # H2: LSTM loses <= 50% of the TIR MLP loses at the largest lag.
    d_mlp = (piv.loc["mlp"][0] - piv.loc["mlp"][lmax]).mean()
    d_lstm = (piv.loc["lstm"][0] - piv.loc["lstm"][lmax]).mean()
    rows.append({"test": "H2 criterion", "quantity": "mean drop LSTM / mean drop MLP",
                 "estimate": d_lstm / d_mlp if d_mlp > 0 else np.nan, "ci95": np.nan,
                 "stat": d_mlp, "p": np.nan,
                 "method": "undefined (NaN) when the MLP drop <= 0; stat column = MLP drop (pp)"})
    # H3: frame stack matches LSTM (and MLP vs LSTM for reference), per lag.
    for a, b in [("stack", "lstm"), ("mlp", "lstm"), ("mlp", "stack")]:
        for L in lags:
            xa, xb = piv.loc[a][L].values, piv.loc[b][L].values
            diff = xa.mean() - xb.mean()
            se = np.sqrt(xa.var(ddof=1) / len(xa) + xb.var(ddof=1) / len(xb))
            wt = stats.ttest_ind(xa, xb, equal_var=False)
            mw = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            rows.append({"test": f"{a} - {b} @ lag {L}", "quantity": "difference in mean TIR (pp)",
                         "estimate": diff, "ci95": stats.t.ppf(0.975, wt.df) * se,
                         "stat": wt.statistic, "p": wt.pvalue,
                         "method": f"Welch t-test (Mann-Whitney p={mw.pvalue:.3f})"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_metric_vs_lag(df, metric, ylabel, name, ylim=None, ax=None, legend=True):
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    lags = sorted(df.lag.unique())
    w = 0.04 * (lags[-1] - lags[0])
    off = {"mlp": -w, "stack": 0.0, "lstm": w}
    for p in POLICIES:
        g = df[df.policy == p]
        mus = [tci(g[g.lag == L][metric])[:2] for L in lags]
        x = np.array(lags) + off[p]
        for L in lags:  # individual seeds, faint
            v = g[g.lag == L][metric]
            ax.scatter(np.full(len(v), L + off[p]), v, s=8, color=COLOR[p], alpha=0.3,
                       marker=MARKER[p], linewidths=0)
        ax.errorbar(x, [m for m, _ in mus], yerr=[h for _, h in mus], color=COLOR[p],
                    marker=MARKER[p], ms=4, capsize=2, lw=1.5, label=LABEL[p])
    fb = PROC / "fixed_basal_best.csv"
    if fb.exists():  # non-learning reference from scripts/fixed_basal_baseline.py
        b = pd.read_csv(fb)
        v = float(b[b.split == "test"][metric].iloc[0])
        ax.axhline(v, color="#5f5e57", lw=0.9, ls="--")
        ax.annotate(f"best constant basal ({v:.1f}%)", (lags[0], v), xytext=(0, 3),
                    textcoords="offset points", fontsize=6, color="#5f5e57")
    ax.set_xticks(lags)
    ax.set_xlabel("Additional CGM lag (min)")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if legend:
        ax.legend(frameon=False, loc="best")
    if fig is not None:
        save(fig, name)


def fig_tir_both(df_a, df_b):
    """Grid A and Grid B TIR vs lag side by side (paper figure)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W * 2, 2.3), sharey=True)
    fig_metric_vs_lag(df_a, "tir_70_180", "TIR 70-180 mg/dL (%)", None, ylim=(20, 103), ax=a1, legend=False)
    fig_metric_vs_lag(df_b, "tir_70_180", "", None, ylim=(20, 103), ax=a2)
    a2.legend(frameon=False, loc="lower right", fontsize=6)
    a1.set_title("(a) Grid A: clock input")
    a2.set_title("(b) Grid B: no clock input")
    save(fig, "fig_tir_vs_lag_both")


def fig_learning_curves(prefix="main", lags=(0, 15)):
    fig, axes = plt.subplots(1, len(lags), figsize=(COL_W * 2, 2.2), sharey=True)
    for ax, L in zip(axes, lags):
        for p in POLICIES:
            curves = [pd.read_csv(f) for f in sorted(RAW.glob(f"{prefix}_{p}_lag{L}/seed*/eval_curve.csv"))]
            t = curves[0]["timesteps"].round(-3).values
            Y = np.vstack([c["tir_70_180"].values[:len(t)] for c in curves])
            mu = Y.mean(0)
            h = stats.t.ppf(0.975, len(Y) - 1) * Y.std(0, ddof=1) / np.sqrt(len(Y))
            ax.plot(t / 1e3, mu, color=COLOR[p], marker=MARKER[p], ms=3, label=LABEL[p])
            ax.fill_between(t / 1e3, mu - h, mu + h, color=COLOR[p], alpha=0.15, linewidth=0)
        ax.set_title(f"Additional CGM lag = {L} min")
        ax.set_xlabel("Training steps (thousands)")
    axes[0].set_ylabel("TIR 70-180 mg/dL (%)\n(10 held-out days)")
    axes[0].set_ylim(20, 101)
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "fig_learning_curves" + ("" if prefix == "main" else f"_{prefix}"))


def fig_traces(seed=0, day=0, lag=15, prefix="main"):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 3.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.axhspan(70, 180, color="#e4e3df", alpha=0.6, linewidth=0, label="Target 70-180")
    meal_drawn = False
    for p in POLICIES:
        tr = pd.read_csv(RAW / f"{prefix}_{p}_lag{lag}" / f"seed{seed}" / "final_eval_traces.csv")
        tr = tr[tr.day == day]
        h = tr["step"].values * 5 / 60
        a1.plot(h, tr["bg"], color=COLOR[p], label=LABEL[p])
        a2.plot(h, tr["basal"] * 60, color=COLOR[p])
        if not meal_drawn:
            for x in h[tr["meal"].values > 0]:
                a1.axvline(x, color="#8a8980", lw=0.4, alpha=0.5)
            meal_drawn = True
    a1.set_ylabel("Blood glucose (mg/dL)")
    # day, seed and lag are stated in the paper caption; grey vertical lines mark meals
    a1.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2)
    a2.set_ylabel("Basal (U/h)")
    a2.set_xlabel("Hours since episode start")
    save(fig, f"fig_traces_lag{lag}" + ("" if prefix == "main" else f"_{prefix}"))


def fig_pendulum():
    names = {"full_ppo": "PPO, full obs.", "novel_ppo": "PPO, velocity masked",
             "novel_lstm": "RecurrentPPO, velocity masked"}
    cols = {"full_ppo": COLOR["mlp"], "novel_ppo": COLOR["stack"], "novel_lstm": COLOR["lstm"]}
    marks = {"full_ppo": "o", "novel_ppo": "s", "novel_lstm": "^"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    rows = []
    for c in names:
        curves = [pd.read_csv(f) for f in sorted(RAW.glob(f"repro_pendulum/{c}/seed*/eval_curve.csv"))]
        t = curves[0]["timesteps"].values
        Y = np.vstack([cv["mean_return"].values for cv in curves])
        mu = Y.mean(0)
        h = stats.t.ppf(0.975, len(Y) - 1) * Y.std(0, ddof=1) / np.sqrt(len(Y))
        ax.plot(t / 1e3, mu, color=cols[c], marker=marks[c], ms=3, label=names[c])
        ax.fill_between(t / 1e3, mu - h, mu + h, color=cols[c], alpha=0.15, linewidth=0)
        fm, fh, fsd = tci(Y[:, -1])
        rows.append({"condition": c, "n_seeds": len(Y), "final_return_mean": fm,
                     "final_return_ci95": fh, "final_return_sd": fsd})
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Mean episode return")
    ax.legend(frameon=False, loc="center right", fontsize=6)
    save(fig, "fig_pendulum_repro")
    return pd.DataFrame(rows)


def fig_ablation(ab: pd.DataFrame, name="fig_cgm_ablation"):
    lags = sorted(ab.lag.unique())
    w = 0.04 * (lags[-1] - lags[0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W * 2, 2.3))
    lim = [min(ab.tir_normal.min(), ab.tir_blind.min()) - 3, 100]
    a1.plot(lim, lim, color="#8a8980", lw=0.8, ls="--", label="blind = normal")
    for p in POLICIES:
        g = ab[ab.policy == p]
        a1.scatter(g.tir_normal, g.tir_blind, color=COLOR[p], marker=MARKER[p], s=14,
                   label=LABEL[p], edgecolors="white", linewidths=0.4)
        mus = [tci(g[g.lag == L].sens_pm30)[:2] for L in lags]
        a2.errorbar(np.array(lags) + {"mlp": -w, "stack": 0, "lstm": w}[p], [m for m, _ in mus],
                    yerr=[h for _, h in mus], color=COLOR[p], marker=MARKER[p], ms=4, capsize=2,
                    label=LABEL[p])
    a1.set_xlim(lim)
    a1.set_ylim(lim)
    a1.set_xlabel("TIR, normal CGM input (%)")
    a1.set_ylabel("TIR, CGM fixed at 140 mg/dL (%)")
    a1.set_title("(a) Closed-loop CGM-blind evaluation")
    a1.legend(frameon=False, fontsize=6, loc="upper left")
    a2.set_xticks(lags)
    a2.set_xlabel("Additional CGM lag (min)")
    a2.set_ylabel("|Δaction| for CGM ±30 mg/dL")
    fig.subplots_adjust(wspace=0.35)
    a2.set_title("(b) Local action sensitivity to CGM")
    save(fig, name)


def fig_basal_sweep(rl_tir: dict):
    """Constant-basal sweep (test days) with the RL condition means as reference ticks."""
    s = pd.read_csv(PROC / "fixed_basal_sweep.csv")
    t = s[s.split == "test"].sort_values("basal_U_per_h")
    best = pd.read_csv(PROC / "fixed_basal_best.csv")
    b = float(best.basal_U_per_h.iloc[0])
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    ax.plot(t.basal_U_per_h, t.tir_70_180, color="#2b2b28", marker="o", ms=2.5, lw=1.2, label="TIR 70-180")
    ax.plot(t.basal_U_per_h, t.tbr_70, color="#c23b3b", marker="v", ms=2.5, lw=1.0, ls="--",
            label="Time < 70")
    ss = float(t.loc[t.action.abs().idxmin(), "basal_U_per_h"])
    ax.axvline(ss, color="#8a8980", lw=0.7, ls=":")
    ax.annotate("steady-state\nbasal", (ss, 3), xytext=(-3, 0), textcoords="offset points",
                ha="right", fontsize=6, color="#5f5e57")
    ax.axvline(b, color="#8a8980", lw=0.7, ls="-.")
    ax.annotate(f"selected\n{b:.2f} U/h", (b, 3), xytext=(3, 0), textcoords="offset points",
                fontsize=6, color="#5f5e57")
    allv = np.concatenate(list(rl_tir.values()))  # RL condition means, all lags, both grids
    ax.axhspan(allv.min(), allv.max(), color=COLOR["mlp"], alpha=0.12, linewidth=0)
    ax.annotate(f"range of RL condition means\n({allv.min():.0f}-{allv.max():.0f}% TIR)",
                (0.05, allv.min()), xytext=(0, -2), textcoords="offset points", va="top",
                fontsize=6, color=COLOR["mlp"])
    term = t[t.terminated_early > 0].basal_U_per_h
    for x in term:  # some days ended early (BG < 40 or > 600): % are over truncated days
        ax.axvspan(x - 0.042, x + 0.042, color="#c23b3b", alpha=0.08, linewidth=0)
    if (term > b).any():
        ax.annotate("shaded: some days end early\n(BG < 40 or > 600 mg/dL)", (4.25, 97), ha="right", va="top",
                    fontsize=6, color="#c23b3b")
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Constant basal rate (U/h)")
    ax.set_ylabel("% of time (20 held-out days)")
    ax.legend(frameon=False, loc="center right", fontsize=6)
    save(fig, "fig_basal_sweep")


def latex_table(summ: pd.DataFrame) -> str:
    cols = [("tir_70_180", "TIR"), ("tbr_70", "TBR$_{<70}$"), ("tbr_54", "TBR$_{<54}$"),
            ("tar_180", "TAR$_{>180}$"), ("lbgi", "LBGI"), ("hbgi", "HBGI"), ("terminated_early", "Early term.")]
    lines = [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\hline",
             "Policy & Lag & " + " & ".join(c for _, c in cols) + r" \\", r"\hline"]
    for p in POLICIES:
        for L in sorted(summ.lag.unique()):
            r = summ[(summ.policy == p) & (summ.lag == L)].iloc[0]
            cells = [f"{r[f'{m}_mean']:.1f} $\\pm$ {r[f'{m}_ci95']:.1f}" for m, _ in cols]
            lines.append(f"{LABEL[p] if L == 0 else ''} & {L} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


if __name__ == "__main__":
    df = load_runs()
    assert len(df) == 60, f"expected 60 runs, found {len(df)}"
    df.to_csv(PROC / "per_run.csv", index=False)
    summ = summarise(df)
    summ.to_csv(PROC / "summary_main.csv", index=False)
    tt = tests(df)
    tt.to_csv(PROC / "hypothesis_tests.csv", index=False)
    (PROC / "table_main.tex").write_text(latex_table(summ))

    fig_metric_vs_lag(df, "tir_70_180", "TIR 70-180 mg/dL (%)", "fig_tir_vs_lag", ylim=(30, 101))
    fig_metric_vs_lag(df, "tbr_70", "Time below 70 mg/dL (%)", "fig_tbr_vs_lag")
    fig_learning_curves()
    for L in [0, 15]:
        fig_traces(lag=L)
    pend = fig_pendulum()
    pend.to_csv(PROC / "pendulum_summary.csv", index=False)

    ab_path = PROC / "cgm_ablation.csv"
    if ab_path.exists():
        ab = pd.read_csv(ab_path)
        fig_ablation(ab)
        ab_s = ab.groupby("policy")[["tir_normal", "tir_blind", "sens_pm30"]].agg(["mean", "std"])
        ab_s.to_csv(PROC / "cgm_ablation_summary.csv")
        print(ab_s.round(3))

    pd.set_option("display.width", 200)
    print(summ[["policy", "lag", "tir_70_180_mean", "tir_70_180_ci95", "tbr_70_mean", "tbr_70_ci95",
                "terminated_early_mean"]].round(2).to_string(index=False))
    print(tt[["test", "estimate", "ci95", "p"]].round(4).to_string(index=False))
    print(pend.round(1).to_string(index=False))

    # ---------------- follow-up: no time-of-day input (configs/notime), lags 0/15/30
    nt = load_runs("notime")
    if len(nt):
        print(f"===== notime follow-up: {len(nt)} runs =====")
        nt.to_csv(PROC / "per_run_notime.csv", index=False)
        nsumm = summarise(nt)
        nsumm.to_csv(PROC / "summary_notime.csv", index=False)
        (PROC / "table_notime.tex").write_text(latex_table(nsumm))
        fig_metric_vs_lag(nt, "tir_70_180", "TIR 70-180 mg/dL (%)", "fig_tir_vs_lag_notime", ylim=(0, 101))
        fig_metric_vs_lag(nt, "tbr_70", "Time below 70 mg/dL (%)", "fig_tbr_vs_lag_notime")
        fig_tir_both(df, nt)
        print(nsumm[["policy", "lag", "n_seeds", "tir_70_180_mean", "tir_70_180_ci95", "tbr_70_mean",
                     "terminated_early_mean"]].round(2).to_string(index=False))
        if nt.groupby(["policy", "lag"]).size().min() == 5 and len(nt) == 45:
            ntt = tests(nt)
            ntt.to_csv(PROC / "hypothesis_tests_notime.csv", index=False)
            fig_learning_curves("notime", (0, 30))
            for L in [0, 30]:
                fig_traces(lag=L, prefix="notime")
            print(ntt[["test", "estimate", "ci95", "p"]].round(4).to_string(index=False))
        ab_nt = PROC / "cgm_ablation_notime.csv"
        if ab_nt.exists():
            ab = pd.read_csv(ab_nt)
            fig_ablation(ab, "fig_cgm_ablation_notime")
            print(ab.groupby("policy")[["tir_normal", "tir_blind", "sens_pm30"]].agg(["mean", "std"]).round(3))
            ab["blind_drop"] = ab.tir_normal - ab.tir_blind
            ab_l = ab.groupby(["policy", "lag"])[["tir_normal", "tir_blind", "blind_drop", "sens_pm30"]] \
                .agg(["mean", "std", "max"])
            ab_l.to_csv(PROC / "cgm_ablation_notime_by_lag.csv")
            print(ab_l.round(3))

        # compact two-grid table used in the paper (TIR / TBR<70 / TAR>180, mean +/- 95% CI half-width)
        def cell(r, m):
            return f"{r[f'{m}_mean']:.1f} $\\pm$ {r[f'{m}_ci95']:.1f}"
        lines = [r"\begin{tabular}{lrccc|rccc}", r"\hline",
                 r" & \multicolumn{4}{c|}{Grid A: clock input} & \multicolumn{4}{c}{Grid B: no clock} \\",
                 r"Policy & Lag & TIR & TBR$_{<70}$ & TAR$_{>180}$ & Lag & TIR & TBR$_{<70}$ & TAR$_{>180}$ \\",
                 r"\hline"]
        for p in POLICIES:
            la, lb = sorted(summ.lag.unique()), sorted(nsumm.lag.unique())
            for i in range(max(len(la), len(lb))):
                left = right = " & & &"
                if i < len(la):
                    r = summ[(summ.policy == p) & (summ.lag == la[i])].iloc[0]
                    left = f"{la[i]} & " + " & ".join(cell(r, m) for m in ("tir_70_180", "tbr_70", "tar_180"))
                if i < len(lb):
                    r = nsumm[(nsumm.policy == p) & (nsumm.lag == lb[i])].iloc[0]
                    right = f"{lb[i]} & " + " & ".join(cell(r, m) for m in ("tir_70_180", "tbr_70", "tar_180"))
                lines.append(f"{SHORT[p] if i == 0 else ''} & {left} & {right} \\\\")
            lines.append(r"\hline")
        b = pd.read_csv(PROC / "fixed_basal_best.csv")
        b = b[b.split == "test"].iloc[0]
        lines.append(f"Const. {b.basal_U_per_h:.2f} U/h & -- & {b.tir_70_180:.1f} & {b.tbr_70:.1f} & "
                     f"{b.tar_180:.1f} & -- & {b.tir_70_180:.1f} & {b.tbr_70:.1f} & {b.tar_180:.1f} \\\\")
        lines += [r"\hline", r"\end{tabular}"]
        (PROC / "table_paper.tex").write_text("\n".join(lines))

    # ---------------- constant-basal reference (scripts/fixed_basal_baseline.py)
    if (PROC / "fixed_basal_sweep.csv").exists():
        both = [summ] + ([nsumm] if len(nt) else [])
        rl = {p: np.concatenate([s[s.policy == p].tir_70_180_mean.values for s in both]) for p in POLICIES}
        fig_basal_sweep(rl)
