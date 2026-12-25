"""Finite-difference discretizations of the benchmark problems with multiple solutions."""
import numpy as np
import scipy.sparse as sps

from pdecert import Problem, Exp, Tanh, Square, Cubic


def lap1d(n, h):
    """-d^2/dx^2 with homogeneous Dirichlet conditions (interior nodes)."""
    return sps.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / h ** 2


def lap2d(N, h):
    T = lap1d(N, h)
    I = sps.identity(N)
    return sps.kron(I, T) + sps.kron(T, I)


def bratu(lam, n=255):
    """u'' + lam e^u = 0 on (0,1), u(0)=u(1)=0   <=>   L u - lam e^u = 0."""
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1 - h, n)
    return Problem(lap1d(n, h), -lam * sps.identity(n), Exp, np.zeros(n), name=f"bratu{lam}",
                   meta=dict(x=x, h=h, lam=lam))


def bratu_exact(lam, x):
    """Both exact solutions u = -2 log( cosh((x-1/2) th/2) / cosh(th/4) )."""
    from scipy.optimize import brentq
    g = lambda th: th - np.sqrt(2 * lam) * np.cosh(th / 4)
    # g has two roots for lam < lam_c
    ths = np.linspace(1e-6, 30, 300001)
    v = g(ths)
    roots = [brentq(g, ths[i], ths[i + 1], xtol=1e-15) for i in np.where(v[:-1] * v[1:] < 0)[0]]
    return [-2 * np.log(np.cosh((x - 0.5) * th / 2) / np.cosh(th / 4)) for th in roots], roots


def reaction(w=6, n=799, D=0.01, kappa=0.7):
    """D u'' + kappa tanh(u) = f on (-1,1), f from u* = sin^3(w x)   (Zou, Wang, Karniadakis 2025).
    Discretized as D L u - kappa tanh(u) + f + bc = 0."""
    h = 2.0 / (n + 1)
    x = np.linspace(-1 + h, 1 - h, n)
    us = lambda t: np.sin(w * t) ** 3
    upp = lambda t: 6 * w ** 2 * np.sin(w * t) * np.cos(w * t) ** 2 - 3 * w ** 2 * np.sin(w * t) ** 3
    f = D * upp(x) + kappa * np.tanh(us(x))
    q = -f.copy()
    q[0] += D * us(-1.0) / h ** 2
    q[-1] += D * us(1.0) / h ** 2
    return Problem(D * lap1d(n, h), -kappa * sps.identity(n), Tanh, q, name=f"reaction_w{w}",
                   meta=dict(x=x, h=h, ustar=us(x), bc=(us(-1.0), us(1.0))))


def boundary_layer(eps=0.06, n=399):
    """eps u'' - u u' + u = 0 on (-1/2,1/2), u(-1/2)=1, u(1/2)=-1.
    -eps u'' + (1/2)(u^2)' - u = 0 with central differences."""
    h = 1.0 / (n + 1)
    x = np.linspace(-0.5 + h, 0.5 - h, n)
    D1 = sps.diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1]) / (2 * h)
    L = eps * lap1d(n, h) - sps.identity(n)
    B = 0.5 * D1
    q = np.zeros(n)
    ua, ub = 1.0, -1.0
    q[0] += eps * ua / h ** 2 + 0.5 * ua ** 2 / (2 * h)
    q[-1] += eps * ub / h ** 2 - 0.5 * ub ** 2 / (2 * h)
    return Problem(L, B, Square, q, name="boundary_layer", meta=dict(x=x, h=h, bc=(ua, ub)))


def square2d(s=800.0, N=31):
    """Delta u + u^2 = s sin(pi x) sin(pi y), u=0 on the boundary of (0,1)^2
    (Breuer, McKenna, Plum 2003):  L u - u^2 + s psi = 0 with L = -Delta_h."""
    h = 1.0 / (N + 1)
    t = np.linspace(h, 1 - h, N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    psi = (np.sin(np.pi * X) * np.sin(np.pi * Y)).ravel()
    return Problem(lap2d(N, h), -sps.identity(N * N), Square, -s * psi, name=f"square2d_s{s}",
                   meta=dict(N=N, h=h, X=X, Y=Y, s=s))


def allen_cahn2d(eps=0.01, N=31):
    """-eps Delta u + u^3 - u = 0 on (0,1)^2, u=1 on x=0,1 and u=-1 on y=0,1
    (Zou, Wang, Karniadakis 2025)."""
    h = 1.0 / (N + 1)
    t = np.linspace(h, 1 - h, N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    q = np.zeros((N, N))
    # boundary contributions of -eps*Delta_h: eps/h^2 * u_boundary
    q[0, :] += eps / h ** 2 * 1.0; q[-1, :] += eps / h ** 2 * 1.0      # x = 0, 1
    q[:, 0] += eps / h ** 2 * (-1.0); q[:, -1] += eps / h ** 2 * (-1.0)  # y = 0, 1
    return Problem(eps * lap2d(N, h), sps.identity(N * N), Cubic, q.ravel(), name=f"allen_cahn_eps{eps}",
                   meta=dict(N=N, h=h, X=X, Y=Y, eps=eps))


def grf_init(n_or_N, rng, dim=1, scale=1.0, power=3, L=None):
    """Random initial guess u0 ~ N(0, (-Delta)^{-power}) (as in Hao, Liu, Yang 2024)."""
    if dim == 1:
        n = n_or_N
        k = np.arange(1, n + 1)
        coef = rng.standard_normal(n) * (np.pi * k) ** (-power)
        x = np.linspace(0, 1, n + 2)[1:-1]
        u = np.sin(np.pi * np.outer(x, k)) @ coef
    else:
        N = n_or_N
        k = np.arange(1, N + 1)
        K1, K2 = np.meshgrid(k, k, indexing="ij")
        coef = rng.standard_normal((N, N)) * (np.pi ** 2 * (K1 ** 2 + K2 ** 2)) ** (-power / 2)
        x = np.linspace(0, 1, N + 2)[1:-1]
        S = np.sin(np.pi * np.outer(x, k))
        u = (S @ coef @ S.T).ravel()
    return scale * u / (np.max(np.abs(u)) + 1e-300)
