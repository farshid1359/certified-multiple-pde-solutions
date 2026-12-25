"""Extended search: plain (undeflated) Newton from many more random initial guesses; every converged
iterate is certified and merged with the previously certified set using uniqueness radii."""
import json
import pickle
import sys
import time
import numpy as np

import problems as PR
from pdecert import newton, certify
from experiments import distinct_add, summary_sol, RES


def run(name, P, inits):
    old = pickle.load(open(f"{RES}/{name}_sols.pkl", "rb"))["sols"]
    sols = []
    for u in old:
        distinct_add(sols, u, certify(P, u))
    n0 = len(sols)
    t0 = time.time(); conv = 0
    for u0 in inits:
        u, res, it, ok = newton(P, u0, tol=1e-9, maxit=60)
        if not ok:
            continue
        conv += 1
        u, *_ = newton(P, u, tol=1e-13, maxit=5)
        if any(np.max(np.abs(u - s["u"])) <= s["cert"]["Rmax"] for s in sols):
            continue
        c = certify(P, u)
        if c["ok"]:
            distinct_add(sols, u, c)
    d = json.load(open(f"{RES}/{name}.json"))
    d.update(trials=d["trials"] + len(inits), newton_ok=d["newton_ok"] + conv, n_sol=len(sols),
             n_sol_before_ext=n0, ext_trials=len(inits), ext_time=time.time() - t0,
             sols=[summary_sol(P, s) for s in sols])
    if len(sols) > 1:
        d["min_sep"] = float(min(np.max(np.abs(a["u"] - b["u"])) for i, a in enumerate(sols) for b in sols[i + 1:]))
    json.dump(d, open(f"{RES}/{name}.json", "w"), indent=1, default=float)
    pickle.dump(dict(P_meta=P.meta, sols=[s["u"] for s in sols]), open(f"{RES}/{name}_sols.pkl", "wb"))
    print(name, "before", n0, "after", len(sols), "converged", conv, "of", len(inits), flush=True)


def main():
    rng = np.random.default_rng(11)
    P = PR.reaction(6, 799)
    lin = np.interp(P.meta["x"], [-1, 1], P.meta["bc"])
    inits = [lin + PR.grf_init(P.n, rng, scale=a, power=p) for a in (0.5, 1, 1.5, 2, 3) for p in (0.5, 1, 1.5, 2) for _ in range(15)]
    run("reaction", P, inits)
    rng = np.random.default_rng(12)
    P = PR.square2d(800.0, 31)
    X, Y = P.meta["X"], P.meta["Y"]
    inits = [PR.grf_init(31, rng, dim=2, scale=a, power=p) for a in (5, 10, 20, 40, 80, 120) for p in (1, 1.5, 2, 3) for _ in range(12)]
    run("square_N31", P, inits)


if __name__ == "__main__":
    main()
