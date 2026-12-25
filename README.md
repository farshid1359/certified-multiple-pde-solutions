# Certified Multiplicity

Code and raw results for the paper

> F. Khojasteh, *Certified Multiplicity: A Posteriori Verification of the Multiple Solutions of
> Nonlinear Elliptic Problems Discovered by Neural Networks* (submitted).

For a discretization `F(u) = L u + B phi(u) - q = 0` of a semilinear elliptic problem,
`pdecert.py` takes any proposal (from Newton's method, deflation, a PINN or a neural operator)
and either proves, rigorously in floating-point arithmetic, that a unique nondegenerate
solution lies in an explicit max-norm ball around it, or reports that no proof was found.
Certified uniqueness balls give a rigorous deduplication rule (and hence a certified lower bound
on the number of solutions), and for symmetric problems the Morse index of each solution is
certified by Weyl's inequality.

An interactive desktop application built on this code, **SOLACE**, is available at
<https://github.com/farshid1359/solace> (module *Certify & Discover*).

## Requirements

Python 3.11, CPU only:

```
pip install -r requirements.txt
```

## Files

| File | Purpose |
|---|---|
| `code/pdecert.py` | Newton's method, structured secant enclosure, Krawczyk certificate, deduplication, certified Morse index |
| `code/problems.py` | Finite-difference discretizations: Bratu, reaction-diffusion, boundary layer, 2D quadratic, Allen-Cahn |
| `code/experiments.py` | All experiments: `python experiments.py {bratu,pinn,reaction,blayer,square,allen,scaling}` |
| `code/extended_search.py` | Extended undeflated Newton search used to cross-check the solution counts |
| `code/pinn_ensemble.py` | Deep ensembles of randomly initialized PINNs (Zou, Wang and Karniadakis 2025) |
| `code/make_results.py` | Writes every table, figure and number of the paper |
| `code/vizstyle.py` | Figure style |
| `code/results/` | Raw results (`*.json`), certified solutions (`*_sols.pkl`), PINN ensembles, logs |
| `figures/`, `tables/` | Output of `make_results.py` as used in the paper |

## Reproducing the paper

From the `code/` directory:

```
python experiments.py bratu
python experiments.py pinn
python experiments.py reaction
python experiments.py blayer
python experiments.py square
python experiments.py allen
python experiments.py scaling
python extended_search.py
python make_results.py        # tables -> ../tables, figures -> ../figures, numbers -> ../results_macros.tex
```

`make_results.py` alone regenerates every table, figure and number from the saved results.

## License

MIT, see `LICENSE`.
