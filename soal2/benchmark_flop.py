#!/usr/bin/env python3
"""Perhitungan FLOP (Butir vi) dan pengukuran waktu eksekusi (Butir vii)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import platform
import statistics
import sys
import time

from cubic_spline import fit_natural_cubic_spline
from soal2 import (
    TEST_T,
    TRAIN_T,
    TRAIN_Z,
    gauss_partial_pivot,
    horner,
    linear_spline,
    spline_value,
)


# --- Wrapper fungsi pembentukan & evaluasi tiap model sesuai soal2.py ---
def fit_poly_single(degree: int) -> list[float]:
  ids = [(18 * j + degree) // (2 * degree) for j in range(degree + 1)]
  xs = [2 * TRAIN_T[i] / 9 - 1 for i in ids]
  matrix = [[x**k for k in range(degree + 1)] for x in xs]
  return gauss_partial_pivot(matrix, [TRAIN_Z[i] for i in ids])


def eval_poly_test(coeff: list[float]) -> list[float]:
  return [horner(coeff, 2 * t / 9 - 1) for t in TEST_T]


def eval_linear_test(coeff: list[tuple[float, float]]) -> list[float]:
  return [spline_value(coeff, t) for t in TEST_T]


def eval_cubic_test(coeffs: list[tuple[float, float, float, float]]) -> list[float]:
  out = []
  for t in TEST_T:
    i = min(8, max(0, int(math.floor(t))))
    a, b, c, d = coeffs[i]
    u = t - i
    out.append(a + u * (b + u * (c + u * d)))
  return out


# --- Hitungan FLOP eksak sesuai kode ---
def count_flops_poly(degree: int) -> tuple[int, int]:
  m = degree + 1
  # Pemetaan x: 3 FLOP per titik (2*t, /9, -1)
  flop_map = 3 * m
  # Vandermonde x**k: k=0,1 (0 FLOP); k>=2 butuh (k-1) perkalian per titik
  flop_vand = m * sum(max(0, k - 1) for k in range(m))
  # Eliminasi Gauss & substitusi mundur
  flop_gauss = sum(
      (m - 1 - k) * (1 + 2 * (m - k)) for k in range(m - 1)
  ) + sum(2 * (m - 1 - i) + 1 for i in range(m))
  fit_flop = flop_map + flop_vand + flop_gauss
  # Evaluasi 5 titik uji: 3 FLOP pemetaan + 2*degree FLOP Horner per titik
  eval_flop = 5 * (3 + 2 * degree)
  return fit_flop, eval_flop


def count_flops_linear() -> tuple[int, int]:
  # 9 segmen: (z[i+1]-z[i])/(t[i+1]-t[i]) -> 3 FLOP/segmen
  fit_flop = 9 * 3
  # 5 titik uji: a + b * (t - i) -> 3 FLOP/titik
  eval_flop = 5 * 3
  return fit_flop, eval_flop


def count_flops_cubic() -> tuple[int, int]:
  # h (9) + sistem tridiagonal (8*8) + Thomas maju (9*5) + mundur (1 + 9*3) + b,d (9*9)
  fit_flop = 9 + 64 + 45 + 28 + 81
  # 5 titik uji: u = t - i (1) + a + u*(b + u*(c + u*d)) (6) -> 7 FLOP/titik
  eval_flop = 5 * 7
  return fit_flop, eval_flop


# --- Pengukuran waktu beresolusi tinggi ---
def measure_stage(fn, batches: int = 5, calls: int = 100) -> float:
  # Pemanasan (warm-up)
  for _ in range(calls):
    fn()
  medians = []
  for _ in range(batches):
    t0 = time.perf_counter_ns()
    for _ in range(calls):
      fn()
    t1 = time.perf_counter_ns()
    medians.append(((t1 - t0) / calls) / 1000.0)  # mikrodetik (us)
  return statistics.median(medians)


def idn(v: float, nd: int = 3) -> str:
  return f"{v:.{nd}f}".replace(".", ",")


def main():
  root = Path(__file__).resolve().parent
  outdir = root / "hasil"
  outdir.mkdir(exist_ok=True)

  models = []
  for d in range(2, 10):
    c_sample = fit_poly_single(d)
    f_flop, e_flop = count_flops_poly(d)
    f_us = measure_stage(lambda d=d: fit_poly_single(d))
    e_us = measure_stage(lambda c=c_sample: eval_poly_test(c))
    models.append(
        (f"Polinomial d={d}", f_flop, e_flop, f_flop + e_flop, f_us, e_us, f_us + e_us)
    )

  lin_sample = linear_spline()
  f_flop, e_flop = count_flops_linear()
  f_us = measure_stage(linear_spline)
  e_us = measure_stage(lambda c=lin_sample: eval_linear_test(c))
  models.append(
      ("Spline linear", f_flop, e_flop, f_flop + e_flop, f_us, e_us, f_us + e_us)
  )

  cub_sample = fit_natural_cubic_spline(TRAIN_T, TRAIN_Z)
  f_flop, e_flop = count_flops_cubic()
  f_us = measure_stage(lambda: fit_natural_cubic_spline(TRAIN_T, TRAIN_Z))
  e_us = measure_stage(lambda c=cub_sample: eval_cubic_test(c))
  models.append((
      "Spline kubik natural",
      f_flop,
      e_flop,
      f_flop + e_flop,
      f_us,
      e_us,
      f_us + e_us,
  ))

  # Simpan CSV bukti
  with (outdir / "jumlah_operasi_flop.csv").open(
      "w", newline="", encoding="utf-8"
  ) as f:
    w = csv.writer(f)
    w.writerow(["model", "flop_pembentukan", "flop_evaluasi", "total_flop"])
    for m in models:
      w.writerow([m[0], m[1], m[2], m[3]])

  with (outdir / "waktu_eksekusi.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(
        ["model", "waktu_pembentukan_us", "waktu_evaluasi_us", "total_waktu_us"]
    )
    for m in models:
      w.writerow([m[0], round(m[4], 4), round(m[5], 4), round(m[6], 4)])

  env_info = (
      f"Python {sys.version.split()[0]} (CPython), OS {platform.system()}"
      f" {platform.release()} ({platform.machine()}), CPU"
      f" {platform.processor() or 'N/A'}"
  )
  md = [
      "# Hasil numerik Soal 2 (Butir vi & vii): FLOP dan Waktu Eksekusi",
      "",
      f"- **Lingkungan eksekusi:** {env_info}",
      "- **Metode pengukuran:** Median dari 5 rangkaian x 100 panggilan (setelah pemanasan) menggunakan `time.perf_counter_ns`, satuan mikrodetik (us).",
      "",
      "## Tabel Jumlah Operasi (FLOP)",
      "",
      "| Model | FLOP Pembentukan | FLOP Evaluasi (5 titik) | Total FLOP |",
      "|---|---:|---:|---:|",
  ]
  for m in models:
    md.append(f"| {m[0]} | {m[1]} | {m[2]} | {m[3]} |")

  md += [
      "",
      "## Tabel Waktu Eksekusi (us)",
      "",
      "| Model | Pembentukan (us) | Evaluasi (us) | Total (us) |",
      "|---|---:|---:|---:|",
  ]
  for m in models:
    md.append(
        f"| {m[0]} | {idn(m[4])} | {idn(m[5])} | {idn(m[6])} |"
    )

  (outdir / "hasil_poin6_7.md").write_text("\n".join(md) + "\n", encoding="utf-8")
  print("Selesai! Lingkungan:", env_info)
  print("Hasil tersimpan di:", outdir / "hasil_poin6_7.md")


if __name__ == "__main__":
  main()