"""Conjugate Gradient (CGM) dan Quasi-Newton dengan satu pengendali iterasi.

Pengendali minimize() menjalankan iterasi x_{k+1} = x_k + alpha_k d_k dan
meminta "aturan arah" (CGMRule atau QuasiNewtonRule) untuk membentuk d_{k+1}.

Notasi: g_k = grad f(x_k), s_k = x_{k+1} - x_k, y_k = g_{k+1} - g_k.
"""

import math
from dataclasses import dataclass, field

from rosenbrock import Rosenbrock
from util import axpy, dot, identity, matvec, norm2, scale, sub

QN_VARIANTS = ("BFGS", "DFP")


# ---------------------------------------------------------------- CGM

def _beta_fr(g, g_new, y, d):
    """Fletcher-Reeves."""
    return dot(g_new, g_new) / dot(g, g)


def _beta_prp_plus(g, g_new, y, d):
    """Polak-Ribiere yang dipotong di nol: max(0, PR)."""
    return max(0.0, dot(g_new, y) / dot(g, g))


def _beta_hs_plus(g, g_new, y, d):
    """Hestenes-Stiefel yang dipotong di nol: max(0, HS)."""
    den = dot(d, y)
    return max(0.0, dot(g_new, y) / den) if den != 0.0 else 0.0


def _beta_dy(g, g_new, y, d):
    """Dai-Yuan. Bila d^T y <= 0 dipakai beta = 0 (restart)."""
    den = dot(d, y)
    return dot(g_new, g_new) / den if den > 0.0 else 0.0


CGM_VARIANTS = {
    "FR": _beta_fr,
    "PR+": _beta_prp_plus,
    "HS+": _beta_hs_plus,
    "DY": _beta_dy,
}


class CGMRule:
    """d_{k+1} = -g_{k+1} + beta_k d_k."""

    kind = "CGM"

    def __init__(self, variant="PR+"):
        if variant not in CGM_VARIANTS:
            raise ValueError("Varian CGM tidak dikenal: %s" % variant)
        self.variant = variant
        self._beta = CGM_VARIANTS[variant]
        self.skipped = 0

    def restart(self, g):
        return scale(-1.0, g)

    def update(self, s, y, g, g_new, d):
        beta = self._beta(g, g_new, y, d)
        return axpy(beta, d, scale(-1.0, g_new))


# ------------------------------------------------------- Quasi-Newton

class QuasiNewtonRule:
    """d_k = -B_k^{-1} g_k. Disimpan H_k = B_k^{-1}, dimulai dari H_0 = I.

    Pembaruan H di bawah ekuivalen dengan pembaruan B (rumus BFGS dan DFP
    saling dual lewat formula Sherman-Morrison-Woodbury).
    Bila s^T y terlalu kecil (kondisi kelengkungan gagal, mungkin terjadi pada
    Armijo yang tidak menjamin kondisi Wolfe), pembaruan dilewati dan H tetap.
    """

    kind = "Quasi-Newton"

    def __init__(self, variant="BFGS", curvature_eps=1e-10):
        if variant not in QN_VARIANTS:
            raise ValueError("Varian Quasi-Newton tidak dikenal: %s" % variant)
        self.variant = variant
        self.curvature_eps = curvature_eps
        self.H = None
        self.skipped = 0

    def restart(self, g):
        self.H = identity(len(g))
        return scale(-1.0, g)

    def update(self, s, y, g, g_new, d):
        sy = dot(s, y)
        if sy <= self.curvature_eps * norm2(s) * norm2(y):
            self.skipped += 1
            return scale(-1.0, matvec(self.H, g_new))

        n = len(s)
        Hy = matvec(self.H, y)
        yHy = dot(y, Hy)
        H = self.H

        if self.variant == "BFGS":
            # H+ = H + (1 + y'Hy/sy) s s'/sy - (Hy s' + s Hy')/sy
            c = (1.0 + yHy / sy) / sy
            for i in range(n):
                for j in range(n):
                    H[i][j] += c * s[i] * s[j] - (Hy[i] * s[j] + s[i] * Hy[j]) / sy
        else:
            # DFP: H+ = H + s s'/sy - Hy Hy'/(y'Hy)
            if yHy <= 0.0:
                self.skipped += 1
                return scale(-1.0, matvec(H, g_new))
            for i in range(n):
                for j in range(n):
                    H[i][j] += s[i] * s[j] / sy - Hy[i] * Hy[j] / yHy

        return scale(-1.0, matvec(H, g_new))


# ----------------------------------------------------------- Pengendali

@dataclass
class Result:
    x: list
    f: float
    gnorm: float
    dist: float          # ||x - x*||_2
    iters: int
    n_f: int
    n_g: int
    converged: bool
    status: str          # converged | max_iter | line_search_failed | diverged
    restarts: int
    skipped_updates: int
    trajectory: list = field(default_factory=list)  # (k, x, y, f, ||g||, alpha)


def minimize(prob, x0, rule, ls, tol=1e-6, max_iter=10000, x_star=(1.0, 1.0)):
    """Meminimumkan f. Berhenti saat ||g||_2 <= tol atau setelah max_iter iterasi.

    prob : objek Rosenbrock (penghitung evaluasi)
    rule : CGMRule atau QuasiNewtonRule
    ls   : objek LineSearch dari linesearch.LINE_SEARCHES
    """
    prob.reset()
    x = list(x0)
    fx = prob.f(x) if ls.needs_f else None   # f(x_0) hanya dihitung bila diperlukan
    g = prob.grad(x)
    gnorm = norm2(g)

    traj = [(0, x[0], x[1], Rosenbrock.value(x), gnorm, None)]
    d = rule.restart(g)
    fresh = True        # True bila d adalah arah steepest descent baru
    restarts = 0
    k = 0
    status = "max_iter"

    while True:
        if gnorm <= tol:
            status = "converged"
            break
        if k >= max_iter:
            break

        # Pengaman: bila d bukan arah turun, mulai ulang dengan -g.
        if dot(g, d) >= 0.0 and not fresh:
            d = rule.restart(g)
            fresh = True
            restarts += 1

        alpha, f_new = ls.fn(prob, x, fx, g, d)
        if alpha is None:
            if fresh:
                status = "line_search_failed"
                break
            d = rule.restart(g)
            fresh = True
            restarts += 1
            continue

        x_new = axpy(alpha, d, x)
        g_new = prob.grad(x_new)
        s = sub(x_new, x)
        y = sub(g_new, g)
        d = rule.update(s, y, g, g_new, d)
        fresh = False

        x, g, fx = x_new, g_new, f_new
        gnorm = norm2(g)
        k += 1
        traj.append((k, x[0], x[1], Rosenbrock.value(x), gnorm, alpha))

        if not math.isfinite(gnorm):
            status = "diverged"
            break

    dist = math.hypot(x[0] - x_star[0], x[1] - x_star[1])
    return Result(
        x=x,
        f=Rosenbrock.value(x),
        gnorm=gnorm,
        dist=dist,
        iters=k,
        n_f=prob.n_f,
        n_g=prob.n_g,
        converged=(status == "converged"),
        status=status,
        restarts=restarts,
        skipped_updates=rule.skipped,
        trajectory=traj,
    )
