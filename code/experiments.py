"""Experiments for 'Certified multiplicity'. usage: python experiments.py {bratu,pinn,reaction,blayer,square,allen,scaling}"""
import json
import pickle
import sys
import time
import numpy as np
import scipy.sparse.linalg as spla

import problems as PR
from pdecert import newton, certify, Certificate

RES = "results"


def conditioning(P, u):
    """s = 1 / ||J(u)^{-1}||_inf."""
    Ji = np.linalg.inv(P.J(u).toarray())
    return 1.0 / np.max(np.abs(Ji).sum(1))


def distinct_add(sols, u, cert):
    """Add a certified solution unless its centre lies in the uniqueness ball of a known one."""
    for s in sols:
        if np.max(np.abs(u - s["u"])) <= max(s["cert"]["Rmax"], cert["Rmax"]):
            return False
    sols.append(dict(u=u, cert=cert))
    return True


def find_all(P, inits, tol=1e-9, maxit=60, deflation=True, newton_tol=None, log=None):
    """Newton from each initial guess (deflated w.r.t. solutions found so far), then
    certify each converged iterate and keep certified, pairwise distinct solutions."""
    sols, trials = [], []
    for u0 in inits:
        defl = [s["u"] for s in sols] if deflation else ()
        u, res, it, ok = newton(P, u0, tol=tol, maxit=maxit, deflate=defl)
        if ok:
            u, res, _, _ = newton(P, u, tol=1e-13, maxit=5)     # undeflated polish
        rec = dict(newton_ok=bool(ok), its=it, res=float(res))
        if ok:
            c = certify(P, u)
            rec["cert"] = bool(c["ok"])
            if c["ok"]:
                rec["new"] = distinct_add(sols, u, c)
        trials.append(rec)
        if log:
            log(rec, len(sols))
    return sols, trials


def summary_sol(P, s, extra=None):
    c = s["cert"]
    d = dict(bound=c["bound"], Rmax=c["Rmax"], morse=c.get("morse"), res=c["res"], eta=c["eta"],
             kappa=c["kappa"], time=c["time"], umax=float(np.max(s["u"])), umin=float(np.min(s["u"])),
             norm=float(np.max(np.abs(s["u"]))))
    if extra:
        d.update(extra)
    return d


# ----------------------------------------------------------------------------
def exp_bratu():
    out = dict(lams={}, refine={}, branch=[])
    for lam in (0.5, 1.0, 2.0, 3.0, 3.5, 3.51):
        P = PR.bratu(lam, 255)
        x = P.meta["x"]
        ex, th = PR.bratu_exact(lam, x)
        rows = []
        for e in ex:
            u, res, it, ok = newton(P, e, tol=1e-12)
            c = certify(P, u)
            rows.append(dict(ok=bool(c["ok"]), bound=c["bound"], Rmax=c["Rmax"], morse=c.get("morse"),
                             s=conditioning(P, u), disc=float(np.max(np.abs(u - e))), norm=float(np.max(u)),
                             time=c["time"]))
        out["lams"][str(lam)] = rows
        print("bratu", lam, rows, flush=True)
    for n in (63, 127, 255, 511, 1023):
        P = PR.bratu(1.0, n)
        ex, th = PR.bratu_exact(1.0, P.meta["x"])
        rows = []
        for e in ex:
            u, *_ = newton(P, e, tol=1e-12)
            c = certify(P, u)
            rows.append(dict(ok=bool(c["ok"]), bound=c["bound"], Rmax=c["Rmax"], disc=float(np.max(np.abs(u - e))),
                             time=c["time"], morse=c.get("morse")))
        out["refine"][str(n)] = rows
        print("refine", n, rows, flush=True)
    # branch: natural continuation in theta (exact parametrization gives the initial guess)
    n = 255
    for th in np.concatenate([np.linspace(0.2, 4.6, 45), np.linspace(4.7, 5.0, 31)[:-1], np.linspace(5.0, 16, 56)]):
        lam = (th / np.cosh(th / 4)) ** 2 / 2
        P = PR.bratu(lam, n)
        x = P.meta["x"]
        e = -2 * np.log(np.cosh((x - 0.5) * th / 2) / np.cosh(th / 4))
        u, res, it, ok = newton(P, e, tol=1e-11)
        c = certify(P, u)
        out["branch"].append(dict(theta=float(th), lam=float(lam), ok=bool(c["ok"]), norm=float(np.max(u)),
                                  bound=c["bound"], Rmax=c["Rmax"], morse=c.get("morse"), s=conditioning(P, u),
                                  newton_ok=bool(ok)))
    json.dump(out, open(f"{RES}/bratu.json", "w"), indent=1)


# ----------------------------------------------------------------------------
def exp_pinn():
    """PINN deep ensembles (random initialization) as proposal generators, then certify."""
    from pinn_ensemble import train_ensemble
    import torch
    out = {}
    # Bratu, lambda = 1
    lam = 1.0
    P = PR.bratu(lam, 255)
    xg = P.meta["x"]
    ex, _ = PR.bratu_exact(lam, xg)
    xc = np.linspace(0, 1, 101)
    res_fn = lambda x, u, ux, uxx: uxx + lam * torch.exp(u)
    rows = {}
    import os
    for init, scale in (("normal", 1.0), ("uniform", 3.0)):
        cache = f"{RES}/pinn_bratu_{init}.pkl"
        if os.path.exists(cache):
            rows[init] = pickle.load(open(cache, "rb")); continue
        ev, loss, ttime, hist = train_ensemble(res_fn, xc, 0.0, 1.0, 0.0, 0.0, E=200, iters=3000, init=init, scale=scale)
        U0 = ev(xg)
        rows[init] = certify_proposals(P, U0, loss, ex, ttime)
        pickle.dump(rows[init], open(cache, "wb"))
        print("pinn bratu", init, {k: v for k, v in rows[init].items() if k != "per"}, flush=True)
    out["bratu"] = rows
    # reaction-diffusion (11 solutions reported by Zou et al.)
    D, kap, w = 0.01, 0.7, 6
    P = PR.reaction(w, 799)
    xg = P.meta["x"]
    us = lambda t: torch.sin(w * t) ** 3
    upp = lambda t: 6 * w ** 2 * torch.sin(w * t) * torch.cos(w * t) ** 2 - 3 * w ** 2 * torch.sin(w * t) ** 3
    res_fn = lambda x, u, ux, uxx: D * uxx + kap * torch.tanh(u) - (D * upp(x) + kap * torch.tanh(us(x)))
    xc = np.linspace(-1, 1, 201)
    ua, ub = float(np.sin(-w) ** 3), float(np.sin(w) ** 3)
    ev, loss, ttime, hist = train_ensemble(res_fn, xc, -1.0, 1.0, ua, ub, E=200, iters=4000, init="uniform",
                                           scale=1.0, width=64)
    U0 = ev(xg)
    out["reaction"] = certify_proposals(P, U0, loss, None, ttime)
    print("pinn reaction", {k: v for k, v in out["reaction"].items() if k != "per"}, flush=True)
    pickle.dump(dict(out=out, U0_reaction=U0), open(f"{RES}/pinn.pkl", "wb"))
    json.dump({k: ({kk: {a: b for a, b in vv.items() if a != "sols"} for kk, vv in v.items()} if k == "bratu" else
                   {a: b for a, b in v.items() if a != "sols"}) for k, v in out.items()},
              open(f"{RES}/pinn.json", "w"), indent=1, default=float)


def certify_proposals(P, U0, loss, exact, ttime, kmax=6):
    """For each PINN output: k Newton steps (k = 0..kmax) with a certificate attempt before each."""
    sols, per = [], []
    for e in range(len(U0)):
        u = U0[e].copy()
        rec = dict(loss=float(loss[e]), k=None)
        for k in range(kmax + 1):
            c = certify(P, u, morse=False)
            if c["ok"]:
                rec["k"] = k
                new = distinct_add(sols, u, c)
                idx = [i for i, s in enumerate(sols) if np.max(np.abs(u - s["u"])) <= max(s["cert"]["Rmax"], c["Rmax"])][0]
                rec["sol"] = idx
                break
            if k < kmax:
                u, *_ = newton(P, u, maxit=1, tol=0, damping=False)
                if not np.all(np.isfinite(u)):
                    break
        rec["dist0"] = float(np.min([np.max(np.abs(U0[e] - s["u"])) for s in sols])) if sols else None
        per.append(rec)
    for s in sols:
        c = certify(P, s["u"])
        s["cert"] = c
    ks = [r["k"] for r in per]
    summ = dict(E=len(U0), train_time=ttime, n_sol=len(sols),
                cert_k0=float(np.mean([k == 0 for k in ks])), cert_any=float(np.mean([k is not None for k in ks])),
                mean_k=float(np.mean([k for k in ks if k is not None])) if any(k is not None for k in ks) else None,
                counts=[int(sum(r.get("sol") == i for r in per)) for i in range(len(sols))],
                sols=[summary_sol(P, s) for s in sols], per=per)
    if exact is not None:
        summ["exact_match"] = [float(min(np.max(np.abs(s["u"] - e)) for e in exact)) for s in sols]
    return summ


# ----------------------------------------------------------------------------
def generic(name, P, inits, extra=None):
    t0 = time.time()
    sols, trials = find_all(P, inits)
    out = dict(name=name, n=P.n, trials=len(trials), newton_ok=int(sum(t["newton_ok"] for t in trials)),
               certified=int(sum(t.get("cert", False) for t in trials)), n_sol=len(sols), time=time.time() - t0,
               sols=[summary_sol(P, s) for s in sols])
    # pairwise separation of certified solutions
    if len(sols) > 1:
        dmin = min(np.max(np.abs(a["u"] - b["u"])) for i, a in enumerate(sols) for b in sols[i + 1:])
        out["min_sep"] = float(dmin)
    if extra:
        out.update(extra)
    pickle.dump(dict(P_meta=P.meta, sols=[s["u"] for s in sols]), open(f"{RES}/{name}_sols.pkl", "wb"))
    json.dump(out, open(f"{RES}/{name}.json", "w"), indent=1, default=float)
    print(name, {k: v for k, v in out.items() if k != "sols"}, flush=True)
    for s in out["sols"]:
        print("   ", s, flush=True)
    return sols


def exp_reaction():
    P = PR.reaction(6, 799)
    rng = np.random.default_rng(0)
    x = P.meta["x"]
    lin = np.interp(x, [-1, 1], P.meta["bc"])
    inits = [P.meta["ustar"]] + [lin + PR.grf_init(P.n, rng, scale=a, power=p)
                                 for a in (1, 2, 3) for p in (1, 1.5, 2) for _ in range(12)]
    generic("reaction", P, inits)


def exp_blayer():
    P = PR.boundary_layer(0.06, 399)
    rng = np.random.default_rng(1)
    x = P.meta["x"]
    inits = [np.interp(x, [-0.5, 0.5], [1, -1]) + PR.grf_init(P.n, rng, scale=a, power=1.5)
             for a in (0.5, 1, 2, 4) for _ in range(15)]
    generic("blayer", P, inits)


def exp_square(N=31):
    P = PR.square2d(800.0, N)
    rng = np.random.default_rng(2)
    X, Y = P.meta["X"], P.meta["Y"]
    inits = []
    for a in (10, 20, 40, 80):
        for _ in range(25):
            inits.append(PR.grf_init(N, rng, dim=2, scale=a, power=2))
    # mode-shaped guesses
    for i in range(1, 4):
        for j in range(1, 4):
            for sgn in (-1, 1):
                for a in (20, 60):
                    inits.append((sgn * a * np.sin(i * np.pi * X) * np.sin(j * np.pi * Y)).ravel())
    generic(f"square_N{N}", P, inits)


def exp_allen(N=31):
    P = PR.allen_cahn2d(0.01, N)
    rng = np.random.default_rng(3)
    X, Y = P.meta["X"], P.meta["Y"]
    inits = [PR.grf_init(N, rng, dim=2, scale=a, power=p).ravel() for a in (0.5, 1, 2) for p in (1, 2) for _ in range(10)]
    inits += [np.ones(N * N), -np.ones(N * N), np.zeros(N * N), (np.abs(X - .5) - np.abs(Y - .5)).ravel() * 4]
    generic(f"allen_N{N}", P, inits)


def exp_scaling():
    out = []
    for N in (15, 23, 31, 39, 47):
        P = PR.allen_cahn2d(0.01, N)
        u, *_ = newton(P, np.zeros(N * N), tol=1e-11)
        t0 = time.perf_counter(); c = certify(P, u, morse=False); t = time.perf_counter() - t0
        out.append(dict(N=N, n=N * N, time=t, ok=bool(c["ok"])))
        print(out[-1], flush=True)
    json.dump(out, open(f"{RES}/scaling.json", "w"), indent=1)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        dict(bratu=exp_bratu, pinn=exp_pinn, reaction=exp_reaction, blayer=exp_blayer,
             square=exp_square, square47=lambda: exp_square(47), allen=exp_allen,
             allen47=lambda: exp_allen(47), scaling=exp_scaling)[cmd]()
