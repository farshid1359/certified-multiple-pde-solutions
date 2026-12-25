"""Regenerate results_macros.tex, tables/*.tex and figures/*.pdf from results/."""
import json
import os
import pickle
import sys
import numpy as np
import matplotlib.colors as mcolors

from vizstyle import plt, BLUE, ORANGE, AQUA, GRAY, LIGHTGRAY, INK, INK2, panel_label  # noqa: E402

R, OUT = "results", ".."
MAC = {}
LAMSTAR = 3.513830719125162
SEQ = mcolors.LinearSegmentedColormap.from_list("seqblue", ["#a9cbf0", "#2a78d6", "#0b2f5e"])


def mac(k, v):
    MAC[k] = v


def sci(x, d=1):
    if x is None or not np.isfinite(x):
        return "--"
    e = int(np.floor(np.log10(abs(x)))) if x != 0 else 0
    m = x / 10 ** e
    if f"{m:.{d}f}" == "10." + "0" * d:
        m, e = 1.0, e + 1
    return f"${m:.{d}f}\\!\\times\\!10^{{{e}}}$"


def morse_color(k, kmax):
    return SEQ(0.0 if kmax == 0 else k / kmax)


def bratu():
    d = json.load(open(f"{R}/bratu.json"))
    rows = []
    for lam, sols in d["lams"].items():
        for name, s in zip(("lower", "upper"), sols):
            rows.append(f"{float(lam):g} & {name} & {'yes' if s['ok'] else 'no'} & {sci(s['bound'])} & {sci(s['Rmax'])} & "
                        f"{s['morse'] if s['morse'] is not None else '--'} & {sci(s['s'])} & {sci(s['disc'])}\\\\")
    open(f"{OUT}/tables/bratu.tex", "w").write(
        "\\begin{tabular}{rlcrrcrr}\n\\toprule\n$\\lambda$ & branch & certified & $\\rho$ & $R_{\\max}$ & Morse & $s$ & dist.\\ to exact\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    rows = []
    for n, sols in d["refine"].items():
        h = 1 / (int(n) + 1)
        rows.append(f"{n} & $1/{int(n)+1}$ & {sci(sols[0]['bound'])} & {sci(sols[0]['disc'])} & {sci(sols[1]['bound'])} & {sci(sols[1]['disc'])} & {sols[0]['time']+sols[1]['time']:.2f}\\\\")
    open(f"{OUT}/tables/refine.tex", "w").write(
        "\\begin{tabular}{rrrrrrr}\n\\toprule\n$n$ & $h$ & $\\rho$ (lower) & dist.\\ (lower) & $\\rho$ (upper) & dist.\\ (upper) & time [s]\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    br = d["branch"]
    mac("BratuNbranch", str(len(br)))
    mac("BratuBranchCert", f"{sum(b['ok'] for b in br)}/{len(br)}")
    lamstar_h = max(b["lam"] for b in br)
    cert = [b for b in br if b["ok"]]
    gap = min(abs(b["lam"] - LAMSTAR) / LAMSTAR for b in cert)
    mac("BratuFoldGapPct", f"{100*gap:.2g}\\%")
    mac("BratuLamMaxSampled", f"{lamstar_h:.6f}")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    ax = axes[0]
    for k, lab in ((0, "Morse index 0 (stable)"), (1, "Morse index 1 (unstable)")):
        bb = [b for b in br if b["ok"] and b["morse"] == k]
        ax.plot([b["lam"] for b in bb], [b["norm"] for b in bb], "o", ms=3.2, color=BLUE if k == 0 else ORANGE, label=lab)
    nb = [b for b in br if not b["ok"]]
    if nb:
        ax.plot([b["lam"] for b in nb], [b["norm"] for b in nb], "x", ms=4, color=INK2, label="not certified")
    ax.axvline(LAMSTAR, color=INK2, ls=":", lw=1.2)
    ax.text(LAMSTAR - 0.05, 0.3, "$\\lambda^\\star$", ha="right", color=INK2)
    ax.set_xlabel("$\\lambda$"); ax.set_ylabel("$\\|u\\|_\\infty$"); ax.legend(loc="upper left")
    ax.set_title("(a) certified bifurcation diagram", loc="left")
    ax = axes[1]
    g = np.array([abs(b["lam"] - LAMSTAR) / LAMSTAR for b in cert])
    for k, col in ((0, BLUE), (1, ORANGE)):
        sel = [i for i, b in enumerate(cert) if b["morse"] == k]
        ax.plot(g[sel], [cert[i]["s"] for i in sel], "o", ms=3, color=col)
        ax.plot(g[sel], [cert[i]["Rmax"] for i in sel], "s", ms=3, color=col, mfc="white")
    ax.plot([], [], "o", color=INK2, ms=3, label="conditioning $s$")
    ax.plot([], [], "s", color=INK2, ms=3, mfc="white", label="uniqueness radius $R_{\\max}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$|\\lambda-\\lambda^\\star|/\\lambda^\\star$")
    ax.legend(loc="lower right"); ax.set_title("(b) approach to the fold", loc="left")
    fig.savefig(f"{OUT}/figures/bratu.pdf"); plt.close(fig)


def pinn():
    d = json.load(open(f"{R}/pinn.json"))
    rows = []
    for init, r in d["bratu"].items():
        rows.append(f"Bratu ($\\lambda{{=}}1$) & {init} & {r['E']} & {r['n_sol']} & {100*r['cert_k0']:.1f}\\% & {100*r['cert_any']:.1f}\\% & "
                    f"{r['mean_k']:.2f} & {', '.join(map(str, r['counts']))}\\\\")
    r = d["reaction"]
    rows.append(f"reaction--diffusion & uniform & {r['E']} & {r['n_sol']} & {100*r['cert_k0']:.1f}\\% & {100*r['cert_any']:.1f}\\% & "
                f"{r['mean_k']:.2f} & {', '.join(map(str, sorted(r['counts'], reverse=True)))}\\\\")
    open(f"{OUT}/tables/pinn.tex", "w").write(
        "\\begin{tabular}{llrrrrrl}\n\\toprule\nproblem & init. & $E$ & distinct & cert.\\ $k{=}0$ & cert.\\ $k{\\le}6$ & mean $k$ & networks per solution\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    mac("PINNRDE", str(r["E"])); mac("PINNRDnsol", str(r["n_sol"]))
    mac("PINNRDuncert", str(int(round(r["E"] * (1 - r["cert_any"])))))
    mac("PINNRDkzero", f"{100*r['cert_k0']:.0f}\%")
    mac("PINNRDtime", f"{r['train_time']/60:.0f}")


def many():
    specs = [("reaction", "reaction--diffusion", "RD"), ("blayer", "boundary layer", "BL"),
             ("square_N31", "$\\Delta u+u^2=800\\psi$", "SQ"), ("allen_N31", "Allen--Cahn", "AC")]
    rows = []
    for f, lab, key in specs:
        try:
            d = json.load(open(f"{R}/{f}.json"))
        except FileNotFoundError:
            continue
        ms = [s["morse"] for s in d["sols"]]
        msorted = sorted([m for m in ms if m is not None])
        mtxt = ", ".join(map(str, msorted)) if all(m is not None for m in ms) else "--"
        rows.append(f"{lab} & {d['n']} & {d['trials']} & {d['newton_ok']} & {d['n_sol']} & {mtxt} & "
                    f"{sci(max(s['bound'] for s in d['sols']))} & {sci(d.get('min_sep', np.nan))} & {np.mean([s['time'] for s in d['sols']]):.2f}\\\\")
        mac(f"{key}nsol", str(d["n_sol"]))
        mac(f"{key}nbefore", str(d.get("n_sol_before_ext", d["n_sol"]))); mac(f"{key}exttrials", str(d.get("ext_trials", 0)))
        if all(m is not None for m in ms):
            cnt = np.bincount(msorted)
            mac(f"{key}morse", ", ".join(f"{k}~(${c}\\times$)" if c > 1 else f"{k}" for k, c in enumerate(cnt) if c > 0))
        else:
            mac(f"{key}morse", "--")
    open(f"{OUT}/tables/many.tex", "w").write(
        "\\begin{tabular}{lrrrrlrrr}\n\\toprule\nproblem & $n$ & trials & conv. & distinct & Morse & max $\\rho$ & min sep. & time [s]\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    # figures: 1D
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw=dict(wspace=0.5))
    for ax, f, title in zip(axes, ("reaction", "blayer"), ("(a) reaction--diffusion", "(b) boundary layer")):
        try:
            sol = pickle.load(open(f"{R}/{f}_sols.pkl", "rb")); d = json.load(open(f"{R}/{f}.json"))
        except FileNotFoundError:
            continue
        x = sol["P_meta"]["x"]
        ms = [s["morse"] for s in d["sols"]]
        kmax = max([m for m in ms if m is not None], default=0)
        for u, s in zip(sol["sols"], d["sols"]):
            col = morse_color(s["morse"], kmax) if s["morse"] is not None else BLUE
            ax.plot(x, u, color=col, lw=1.2)
        ax.set_xlabel("$x$"); ax.set_title(title, loc="left")
        if kmax > 0:
            sm = plt.cm.ScalarMappable(cmap=SEQ, norm=mcolors.Normalize(0, kmax))
            cb = fig.colorbar(sm, ax=ax, ticks=range(kmax + 1), fraction=0.05, pad=0.02)
            cb.set_label("Morse index")
    axes[0].set_ylabel("$u(x)$")
    fig.savefig(f"{OUT}/figures/solutions.pdf"); plt.close(fig)
    # figures: 2D small multiples
    panels = []
    for f, title in (("square_N31", "$\\Delta u+u^2=800\\sin\\pi x\\sin\\pi y$"), ("allen_N31", "Allen--Cahn, $\\epsilon=0.01$")):
        try:
            sol = pickle.load(open(f"{R}/{f}_sols.pkl", "rb")); d = json.load(open(f"{R}/{f}.json"))
            panels.append((title, sol, d))
        except FileNotFoundError:
            pass
    if panels:
        ncol = 6
        nrows = sum(int(np.ceil(len(p[1]["sols"]) / ncol)) for p in panels)
        fig, axes = plt.subplots(nrows, ncol, figsize=(6.8, 1.25 * nrows + 0.3))
        axes = np.atleast_2d(axes)
        r0 = 0
        for title, sol, d in panels:
            N = sol["P_meta"]["N"]
            order = np.argsort([np.mean(u) for u in sol["sols"]])
            nr = int(np.ceil(len(order) / ncol))
            for k in range(nr * ncol):
                ax = axes[r0 + k // ncol, k % ncol]
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if k < len(order):
                    i = order[k]
                    u = sol["sols"][i].reshape(N, N)
                    m = np.max(np.abs(u))
                    ax.imshow(u.T, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m)
                    ms = d["sols"][i]["morse"]
                    ext = (f", max {np.max(u):.0f}" if np.max(u) >= -np.min(u) else f", min {np.min(u):.0f}") if m > 5 else ""
                    ax.set_title(f"M={ms}" + ext, fontsize=7)
            axes[r0, 0].text(-0.1, 1.35, title, transform=axes[r0, 0].transAxes, fontsize=8.5, color=INK)
            r0 += nr
        fig.savefig(f"{OUT}/figures/solutions2d.pdf"); plt.close(fig)


def scaling():
    d = json.load(open(f"{R}/scaling.json"))
    rows = [f"${r['N']}\\times{r['N']}$ & {r['n']} & {r['time']:.2f} & {'yes' if r['ok'] else 'no'}\\\\" for r in d]
    open(f"{OUT}/tables/scaling.tex", "w").write(
        "\\begin{tabular}{lrrc}\n\\toprule\ngrid & $n$ & time [s] & certified\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    mac("ScaleMaxN", str(d[-1]["n"])); mac("ScaleMaxNsq", f"${d[-1]['N']}\\times{d[-1]['N']}$")
    mac("ScaleMaxTime", f"{d[-1]['time']:.1f}")


def main():
    os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
    for f in (bratu, pinn, many, scaling):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
    with open(f"{OUT}/results_macros.tex", "w") as fh:
        fh.write("% generated by code/make_results.py -- do not edit\n")
        for k in sorted(MAC):
            fh.write(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}\n")
    print(len(MAC), "macros")


if __name__ == "__main__":
    main()
