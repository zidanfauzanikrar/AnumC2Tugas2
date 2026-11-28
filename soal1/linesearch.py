"""Metode pencarian langkah: binary search dan Armijo backtracking.

Setiap metode menerima (prob, x, fx, gx, d) dan mengembalikan (alpha, f_baru).
alpha = None berarti pencarian gagal (d bukan arah turun atau langkah tidak
ditemukan). f_baru berisi f(x + alpha d) bila metode itu menghitungnya, selain
itu None. Semua pemanggilan f dan gradien lewat prob sehingga ikut terhitung.
"""

from dataclasses import dataclass
from typing import Callable

from util import axpy, dot


def binary_search(prob, x, fx, gx, d, tol=1e-6, alpha_init=1.0, max_expand=60,
                  max_bisect=200):
    """Binary search pada phi'(alpha) = grad f(x + alpha d)^T d.

    Mencari interval [a, b] dengan phi'(a) < 0 < phi'(b), lalu membagi dua
    sampai lebarnya kurang dari tol. phi'(0) = gx^T d dihitung tanpa evaluasi
    baru. Batas atas b dicari dengan menggandakan alpha mulai dari alpha_init.
    """
    if dot(gx, d) >= 0.0:
        return None, None

    a = 0.0
    b = alpha_init
    for _ in range(max_expand):
        db = dot(prob.grad(axpy(b, d, x)), d)
        if db == 0.0:
            return b, None
        if not db < 0.0:      # phi'(b) > 0, atau nan/inf akibat nilai yang meledak
            break
        a = b
        b *= 2.0
    else:
        return None, None

    for _ in range(max_bisect):
        if b - a < tol:
            break
        m = 0.5 * (a + b)
        dm = dot(prob.grad(axpy(m, d, x)), d)
        if dm == 0.0:
            return m, None
        if dm < 0.0:
            a = m
        else:                  # dm > 0 (atau nan akibat nilai yang meledak)
            b = m
    return 0.5 * (a + b), None


def armijo(prob, x, fx, gx, d, c1=1e-4, shrink=0.5, max_halvings=60):
    """Armijo backtracking: mulai dari alpha = 1, kalikan 0.5 sampai
    f(x + alpha d) <= f(x) + c1 alpha grad f(x)^T d."""
    gd = dot(gx, d)
    if gd >= 0.0:
        return None, None

    alpha = 1.0
    for _ in range(max_halvings + 1):
        f_new = prob.f(axpy(alpha, d, x))
        if f_new <= fx + c1 * alpha * gd:
            return alpha, f_new
        alpha *= shrink
    return None, None


@dataclass(frozen=True)
class LineSearch:
    name: str
    fn: Callable
    needs_f: bool  # True bila metode memerlukan nilai f(x_k)


LINE_SEARCHES = {
    "binary": LineSearch("Binary search", binary_search, needs_f=False),
    "armijo": LineSearch("Armijo", armijo, needs_f=True),
}
