"""Operasi vektor dan matriks dasar, ditulis sendiri (tanpa pustaka numerik)."""

import math


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def norm2(u):
    return math.sqrt(dot(u, u))


def add(u, v):
    return [a + b for a, b in zip(u, v)]


def sub(u, v):
    return [a - b for a, b in zip(u, v)]


def scale(c, u):
    return [c * a for a in u]


def axpy(a, x, y):
    """Mengembalikan a*x + y."""
    return [a * xi + yi for xi, yi in zip(x, y)]


def matvec(A, x):
    return [dot(row, x) for row in A]


def identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
