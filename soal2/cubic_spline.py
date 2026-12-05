import csv
from pathlib import Path


def fit_natural_cubic_spline(t, z):
  """Membentuk koefisien spline kubik natural (a_i, b_i, c_i, d_i)

    menggunakan Algoritma Thomas (TDMA) dari formulasi Timothy Sauer.
    """
  n = len(t)
  num_segments = n - 1

  h = [t[i + 1] - t[i] for i in range(num_segments)]

  lower = [0.0] * n
  diag = [1.0] * n
  upper = [0.0] * n
  rhs = [0.0] * n

  for i in range(1, n - 1):
    lower[i] = h[i - 1]
    diag[i] = 2.0 * (h[i - 1] + h[i])
    upper[i] = h[i]
    rhs[i] = 3.0 * (
        (z[i + 1] - z[i]) / h[i] - (z[i] - z[i - 1]) / h[i - 1]
    )

  for i in range(1, n):
    factor = lower[i] / diag[i - 1]
    diag[i] -= factor * upper[i - 1]
    rhs[i] -= factor * rhs[i - 1]

  c = [0.0] * n
  c[n - 1] = rhs[n - 1] / diag[n - 1]
  for i in range(n - 2, -1, -1):
    c[i] = (rhs[i] - upper[i] * c[i + 1]) / diag[i]

  a = [z[i] for i in range(num_segments)]
  b = [0.0] * num_segments
  d = [0.0] * num_segments

  for i in range(num_segments):
    b[i] = (z[i + 1] - z[i]) / h[i] - (h[i] / 3.0) * (2.0 * c[i] + c[i + 1])
    d[i] = (c[i + 1] - c[i]) / (3.0 * h[i])

  return [(a[i], b[i], c[i], d[i]) for i in range(num_segments)]


def eval_natural_cubic_spline(coeffs, t_eval):
  """Mengevaluasi spline kubik natural pada daftar titik t_eval."""
  predictions = []
  for tv in t_eval:
    i = min(8, max(0, int(tv // 1)))
    a, b, c, d = coeffs[i]
    u = tv - i
    predictions.append(a + u * (b + u * (c + u * d)))
  return predictions


def idn(v: float, nd: int = 8) -> str:
  return f"{v:.{nd}f}".replace(".", ",")


def save_cubic_outputs(outdir: Path, coeffs, t_train):
  outdir.mkdir(exist_ok=True)
  csv_path = outdir / "koefisien_spline_kubik.csv"
  with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["segmen", "t_kiri", "t_kanan", "a", "b", "c", "d"])
    for i, (a, b, c, d) in enumerate(coeffs):
      w.writerow([i, t_train[i], t_train[i + 1], a, b, c, d])

  md = [
      "# Hasil numerik Soal 2 (Butir iii): Koefisien Spline Kubik Natural",
      "",
      (
          "| Segmen i | Interval (detik) | a_i (mm) | b_i (mm/detik) | c_i"
          " (mm/detik^2) | d_i (mm/detik^3) |"
      ),
      "|---:|---|---:|---:|---:|---:|",
  ]
  for i, (a, b, c, d) in enumerate(coeffs):
    md.append(
        f"| {i} | [{int(t_train[i])}, {int(t_train[i+1])}] | {idn(a)} |"
        f" {idn(b)} | {idn(c)} | {idn(d)} |"
    )
  (outdir / "hasil_cubic.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
  t_train = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
  z_train = [
      0.03501094,
      0.05515598,
      0.09835319,
      0.21396731,
      0.60645765,
      0.91460833,
      0.33256351,
      0.13532421,
      0.07021726,
      0.04244032,
  ]
  root = Path(__file__).resolve().parent
  coeffs = fit_natural_cubic_spline(t_train, z_train)
  save_cubic_outputs(root / "hasil", coeffs, t_train)
  print("Berhasil menyimpan koefisien_spline_kubik.csv dan hasil_cubic.md")