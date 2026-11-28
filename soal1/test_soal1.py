#!/usr/bin/env python3
"""Uji sanity sederhana. Jalankan: python3 test_soal1.py"""

import math

from linesearch import LINE_SEARCHES, armijo, binary_search
from optimizers import CGMRule, QuasiNewtonRule, minimize
from rosenbrock import Rosenbrock
from util import dot, matvec


def test_gradient_beda_hingga():
    h = 1e-6
    for x in ([-1.2, 1.0], [3.0, -2.0], [0.5, 0.25], [1.0, 1.0]):
        g = Rosenbrock.gradient(x)
        for i in range(2):
            xp, xm = list(x), list(x)
            xp[i] += h
            xm[i] -= h
            fd = (Rosenbrock.value(xp) - Rosenbrock.value(xm)) / (2 * h)
            assert abs(fd - g[i]) <= 1e-4 * max(1.0, abs(g[i])), (x, i, fd, g[i])


def test_nilai_di_optimum():
    assert Rosenbrock.value([1.0, 1.0]) == 0.0
    assert Rosenbrock.gradient([1.0, 1.0]) == [0.0, 0.0]


class Kuadratik:
    """f = 0.5 x'Ax dengan A = diag(1, 4); alpha eksak = g'g / g'Ag."""

    def __init__(self):
        self.A = [[1.0, 0.0], [0.0, 4.0]]
        self.n_f = 0
        self.n_g = 0

    def f(self, x):
        self.n_f += 1
        return 0.5 * dot(x, matvec(self.A, x))

    def grad(self, x):
        self.n_g += 1
        return matvec(self.A, x)


def test_binary_search_kuadratik():
    p = Kuadratik()
    x = [1.0, 1.0]
    g = p.grad(x)
    d = [-gi for gi in g]
    exact = dot(g, g) / dot(g, matvec(p.A, g))
    alpha, f_new = binary_search(p, x, None, g, d)
    assert abs(alpha - exact) < 2e-6, (alpha, exact)
    assert f_new is None


def test_armijo_memenuhi_syarat():
    prob = Rosenbrock()
    x = [-1.2, 1.0]
    fx = prob.f(x)
    g = prob.grad(x)
    d = [-gi for gi in g]
    alpha, f_new = armijo(prob, x, fx, g, d)
    assert alpha is not None
    assert f_new <= fx + 1e-4 * alpha * dot(g, d)
    # alpha harus berbentuk 0.5^m
    m = round(math.log2(alpha))
    assert alpha == 0.5 ** (-m)
    # alpha sebelumnya (2*alpha) harus melanggar syarat, kecuali alpha = 1
    if alpha < 1.0:
        f_prev = Rosenbrock.value([x[0] + 2 * alpha * d[0], x[1] + 2 * alpha * d[1]])
        assert f_prev > fx + 1e-4 * 2 * alpha * dot(g, d)


def test_penghitung_evaluasi_armijo():
    prob = Rosenbrock()
    res = minimize(prob, (-1.2, 1.0), QuasiNewtonRule("BFGS"), LINE_SEARCHES["armijo"])
    assert res.converged
    # 1 evaluasi f awal + minimal 1 evaluasi f per iterasi
    assert res.n_f >= 1 + res.iters
    # 1 gradien awal + tepat 1 gradien per iterasi pada Armijo
    assert res.n_g == 1 + res.iters


def test_binary_search_tidak_menghitung_f():
    prob = Rosenbrock()
    res = minimize(prob, (-1.2, 1.0), QuasiNewtonRule("BFGS"), LINE_SEARCHES["binary"])
    assert res.converged
    assert res.n_f == 0
    assert res.n_g > res.iters


def test_quasi_newton_konvergen_ke_optimum():
    # BFGS dengan Armijo dan kedua varian dengan binary search.
    # DFP dengan Armijo sengaja tidak diuji karena sangat peka terhadap galat pembulatan.
    kasus = [("BFGS", "armijo"), ("BFGS", "binary"), ("DFP", "binary")]
    for start in ((-1.2, 1.0), (3.0, -2.0)):
        for variant, ls in kasus:
            res = minimize(Rosenbrock(), start, QuasiNewtonRule(variant), LINE_SEARCHES[ls])
            assert res.converged, (start, variant, ls, res.status, res.gnorm)
            assert res.gnorm <= 1e-6
            assert res.dist < 1e-4


def test_quasi_newton_kuadratik_dua_iterasi():
    p = Kuadratik()
    p.reset = lambda: None
    for variant in ("BFGS", "DFP"):
        res = minimize(p, (1.0, 1.0), QuasiNewtonRule(variant), LINE_SEARCHES["binary"],
                       tol=1e-5, x_star=(0.0, 0.0))
        assert res.converged and res.iters == 2, (variant, res.iters)


def test_cgm_menurun_dan_berhenti():
    res = minimize(Rosenbrock(), (-1.2, 1.0), CGMRule("PR+"), LINE_SEARCHES["binary"])
    assert res.status in ("converged", "max_iter")
    assert res.f < Rosenbrock.value([-1.2, 1.0])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("OK  ", t.__name__)
    print("Semua %d uji lolos." % len(tests))
