"""A posteriori Krawczyk certificates for discretized semilinear PDEs

    F(u) = L u + B phi(u) - q = 0,     u in R^n,

with L, B sparse (finite differences), phi a scalar nonlinearity acting
componentwise.  The structured secant enclosure

    F(u) - F(w) = (L + B diag(c)) (u - w),   c_j in [phi'^-(I_j(t)), phi'^+(I_j(t))],

I_j(t) = [u~_j - t, u~_j + t], yields the contraction bound

    kappa(t) = max_i ( sum_j |M0|_ij + sum_j (|A||B|)_ij eps_j(t) ),  M0 = I - A (L + B D~),

and the certificate  kappa(r) < 1,  ||A F(u~)||_inf <= (1 - kappa(r)) r.
The residual F(u~) is enclosed in interval arithmetic (mpmath.iv); matrix
products use a priori bounds |fl(XY) - XY| <= gamma_n |X||Y|.
"""
import time
import numpy as np
import scipy.sparse as sps
from mpmath import iv

U = 2.0 ** -53
TINY = 2.0 ** -1000
iv.dps = 30


def gam(n):
    return n * U / (1 - n * U)


def up(x, n):
    return x * (1 + gam(n + 4)) + TINY


# ----------------------------------------------------------------------------
# nonlinearities: value (float), derivative (float), interval value, slope range
# ----------------------------------------------------------------------------
def _sech2(x):
    e = np.exp(-2 * np.abs(x))
    return 4 * e / (1 + e) ** 2


class Exp:
    name = "exp"
    f = staticmethod(np.exp)
    df = staticmethod(np.exp)
    lip_df = None  # local only

    @staticmethod
    def fiv(x):
        return iv.exp(x)

    @staticmethod
    def slopes(lo, hi):
        return np.exp(lo) * (1 - 8 * U), np.exp(hi) * (1 + 8 * U)


class Tanh:
    name = "tanh"
    f = staticmethod(np.tanh)
    df = staticmethod(_sech2)

    @staticmethod
    def fiv(x):
        x = iv.mpf(x)
        t = lambda a: 1 - 2 / (iv.exp(2 * iv.mpf(a)) + 1)
        return iv.mpf([t(x.a).a, t(x.b).b])

    @staticmethod
    def slopes(lo, hi):
        amin = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
        amax = np.maximum(np.abs(lo), np.abs(hi))
        return np.maximum(_sech2(amax) * (1 - 16 * U), 0.0), np.minimum(_sech2(amin) * (1 + 16 * U), 1.0)


class Square:
    name = "square"
    f = staticmethod(lambda u: u * u)
    df = staticmethod(lambda u: 2 * u)

    @staticmethod
    def fiv(x):
        return iv.mpf(x) ** 2

    @staticmethod
    def slopes(lo, hi):
        return 2 * lo, 2 * hi           # exact in binary floating point


class Cubic:
    """phi(u) = u^3 - u."""
    name = "cubic"
    f = staticmethod(lambda u: u ** 3 - u)
    df = staticmethod(lambda u: 3 * u ** 2 - 1)

    @staticmethod
    def fiv(x):
        x = iv.mpf(x)
        return x ** 3 - x

    @staticmethod
    def slopes(lo, hi):
        mn = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo * lo, hi * hi))
        mx = np.maximum(lo * lo, hi * hi)
        return (3 * mn - 1) - (3 * mn + 1) * 4 * U, (3 * mx - 1) + (3 * mx + 1) * 4 * U


# ----------------------------------------------------------------------------
# problem container
# ----------------------------------------------------------------------------
class Problem:
    """F(u) = L u + B phi(u) - q with sparse L, B (float coefficients define the system)."""

    def __init__(self, L, B, phi, q, name="", meta=None):
        self.L = sps.csr_matrix(L)
        self.B = sps.csr_matrix(B)
        self.phi = phi
        self.q = np.asarray(q, float)
        self.n = self.L.shape[0]
        self.name = name
        self.meta = meta or {}

    def F(self, u):
        return self.L @ u + self.B @ self.phi.f(u) - self.q

    def J(self, u):
        return self.L + self.B @ sps.diags(self.phi.df(u))

    def F_interval(self, u):
        """Rigorous componentwise enclosure [lo, hi] of F(u) (u given as floats)."""
        n = self.n
        ph = [self.phi.fiv(iv.mpf(float(x))) for x in u]
        lo = np.empty(n); hi = np.empty(n)
        Lc, Bc = self.L, self.B
        for i in range(n):
            acc = iv.mpf(-float(self.q[i]))
            for k in range(Lc.indptr[i], Lc.indptr[i + 1]):
                acc += iv.mpf(float(Lc.data[k])) * iv.mpf(float(u[Lc.indices[k]]))
            for k in range(Bc.indptr[i], Bc.indptr[i + 1]):
                acc += iv.mpf(float(Bc.data[k])) * ph[Bc.indices[k]]
            lo[i], hi[i] = float(acc.a), float(acc.b)
        return lo, hi


def newton(P, u0, tol=1e-12, maxit=50, deflate=(), alpha=1.0, power=2, damping=True):
    """(Deflated) damped Newton. deflate: list of known solutions (Farrell et al. 2015)."""
    u = np.array(u0, float)
    import scipy.sparse.linalg as spla
    it = 0
    for it in range(1, maxit + 1):
        Fu = P.F(u)
        nF = np.max(np.abs(Fu))
        if nF <= tol:
            return u, nF, it - 1, True
        J = P.J(u).tocsc()
        try:
            du = spla.spsolve(J, Fu)
        except Exception:
            return u, nF, it, False
        if not np.all(np.isfinite(du)):
            return u, nF, it, False
        if deflate:
            # deflation operator M(u) = prod_k (1/||u - r_k||^p + alpha); Newton step for M F
            eta, grad = 1.0, np.zeros_like(u)
            facs = []
            for r in deflate:
                d = u - r
                nd = np.linalg.norm(d) * np.sqrt(1.0 / len(u))
                m = nd ** (-power) + alpha
                g = -power * nd ** (-power - 2) * d / len(u) / m
                facs.append(m); grad += g
            denom = 1 - grad @ du
            if abs(denom) < 1e-14:
                return u, nF, it, False
            du = du / denom
        lam = 1.0
        if damping:
            for _ in range(20):
                un = u - lam * du
                if np.max(np.abs(P.F(un))) < nF or lam < 1e-3:
                    break
                lam *= 0.5
        u = u - lam * du
        if np.max(np.abs(u)) > 1e6:
            return u, nF, it, False
    Fu = P.F(u)
    nF = np.max(np.abs(Fu))
    return u, nF, it, nF <= tol


# ----------------------------------------------------------------------------
# certificate
# ----------------------------------------------------------------------------
class Certificate:
    def __init__(self, P):
        self.P = P

    def setup(self, ut):
        P = self.P
        n = P.n
        ut = np.asarray(ut, float)
        lo, hi = P.F_interval(ut)
        dh = 0.5 * (lo + hi)
        e_d = (0.5 * (hi - lo)) * (1 + 4 * U) + np.abs(dh) * 2 * U + TINY
        dt = P.phi.df(ut)
        Ld = P.L.toarray(); Bd = P.B.toarray()
        Jt = Ld + Bd * dt[None, :]
        E_J = gam(3) * (np.abs(Ld) + np.abs(Bd) * np.abs(dt)[None, :])
        A = np.linalg.inv(Jt)
        absA = np.abs(A)
        M0 = np.eye(n) - A @ Jt
        absM0 = np.abs(M0)
        E_M = (gam(n) * (absA @ np.abs(Jt)) + absA @ E_J) * (1 + gam(n + 4)) + U * absM0
        self.rows = up((absM0 + E_M).sum(1), 2 * n)
        self.AB = up(absA @ np.abs(Bd), n)
        self.nAd = float(np.max(up(np.abs(A @ dh) + absA @ (gam(n) * np.abs(dh) + e_d), n + 2)))
        self.ut, self.dt, self.A, self.Jt = ut, dt, A, Jt
        self.res = float(np.max(np.abs(dh)))
        self.eta = float(np.max(self.rows))
        return self

    def eps(self, t):
        lo = self.ut - t * (1 + 2 * U) - TINY
        hi = self.ut + t * (1 + 2 * U) + TINY
        lo = lo - np.abs(lo) * 2 * U
        hi = hi + np.abs(hi) * 2 * U
        smin, smax = self.P.phi.slopes(lo, hi)
        return np.maximum(np.maximum(smax - self.dt, self.dt - smin), 0) * (1 + 4 * U) + TINY

    def kappa(self, t):
        return float(np.max(up(self.rows + self.AB @ self.eps(t), self.P.n + 2)))

    def certify(self, grid=None):
        if grid is None:
            grid = 1e-14 * 2.0 ** np.arange(0, 50)
        out = dict(ok=False, r=np.nan, bound=np.inf, Rmax=np.nan, kappa=np.nan)
        for r in grid:
            k = self.kappa(r)
            if k >= 1:
                break
            if self.nAd <= (1 - k) * r * (1 - 4 * U):
                if not out["ok"]:
                    out.update(ok=True, r=float(r), kappa=k, bound=self.nAd / (1 - k) * (1 + 4 * U))
                out["Rmax"] = float(r)
        return out

    def morse(self, rho, sym_tol_factor=None):
        """Certified Morse index (number of negative eigenvalues of J(u*)) for symmetric
        L and diagonal B, using Weyl's inequality and a backward-error margin for eigvalsh.
        Returns (index or None, min |eig|, margin)."""
        P = self.P
        Bdiag = P.B.diagonal()
        if (abs(P.B - sps.diags(Bdiag)) > 0).nnz or (abs(P.L - P.L.T) > 1e-12 * abs(P.L).max()).nnz:
            return None, np.nan, np.nan
        lam = np.linalg.eigvalsh(0.5 * (self.Jt + self.Jt.T))
        normJ = np.max(np.abs(lam))
        pert = np.max(np.abs(Bdiag) * self.eps(rho))
        margin = pert * (1 + 1e-12) + self.P.n * U * normJ * 10
        if np.min(np.abs(lam)) <= margin:
            return None, float(np.min(np.abs(lam))), float(margin)
        return int(np.sum(lam < 0)), float(np.min(np.abs(lam))), float(margin)


def certify(P, ut, grid=None, morse=True):
    t0 = time.perf_counter()
    C = Certificate(P).setup(ut)
    r = C.certify(grid)
    r["res"] = C.res
    r["eta"] = C.eta
    r["nAd"] = C.nAd
    if r["ok"] and morse:
        r["morse"], r["mineig"], r["margin"] = C.morse(r["bound"])
    r["time"] = time.perf_counter() - t0
    return r
