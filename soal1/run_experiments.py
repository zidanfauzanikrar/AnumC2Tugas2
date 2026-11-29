#!/usr/bin/env python3
"""Eksperimen Soal 1: optimisasi Rosenbrock dengan CGM dan Quasi-Newton.

Langkah yang dijalankan:
  (i)      uji satu varian CGM dengan binary search dan Armijo pada kedua titik
           awal, lalu pilih satu metode pencarian langkah (atau paksa dengan
           --linesearch)
  (ii/iii) jalankan dua varian CGM dan dua varian Quasi-Newton pada kedua titik awal
  (iv)     tulis lintasan x_k setiap percobaan ke CSV dan usulkan pilihan hasil
           untuk visualisasi uji 1

Contoh:
  python3 run_experiments.py
  python3 run_experiments.py --linesearch armijo --cgm-variants FR HS+
"""

import argparse
import csv
import json
import math
import os

from linesearch import LINE_SEARCHES
from optimizers import CGM_VARIANTS, QN_VARIANTS, CGMRule, QuasiNewtonRule, minimize
from rosenbrock import Rosenbrock

STARTS = {1: (-1.2, 1.0), 2: (3.0, -2.0)}
X_STAR = (1.0, 1.0)
TOL = 1e-6
MAX_ITER = 10000


# ------------------------------------------------------------ utilitas

def run_one(uji, rule, ls_key):
    return minimize(Rosenbrock(), STARTS[uji], rule, LINE_SEARCHES[ls_key],
                    tol=TOL, max_iter=MAX_ITER, x_star=X_STAR)


def fmt_x(x):
    return "(%.8f, %.8f)" % (x[0], x[1])


def fmt_e(v):
    return "%.3e" % v


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def write_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)


def slug(text):
    return text.replace("+", "plus").replace(" ", "_")


def write_trajectory(path, res):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "x", "y", "f", "grad_norm", "alpha"])
        for k, x, y, f, gn, alpha in res.trajectory:
            w.writerow([k, repr(x), repr(y), repr(f), repr(gn),
                        "" if alpha is None else repr(alpha)])


# ------------------------------------------------------------ butir (i)

def choose_linesearch(results):
    """Aturan pemilihan: metode yang konvergen di kedua uji didahulukan, lalu
    total evaluasi (f + gradien) terkecil, lalu total iterasi terkecil."""
    scores = {}
    for key in LINE_SEARCHES:
        rs = [results[(u, key)] for u in STARTS]
        scores[key] = (not all(r.converged for r in rs),
                       sum(r.n_f + r.n_g for r in rs),
                       sum(r.iters for r in rs))
    return min(scores, key=scores.get), scores


# ------------------------------------------------------------ butir (iv)

def choose_for_plot(res_a, res_b, name_a, name_b):
    """Kesetaraan akurasi: kedua varian konvergen (norma gradien <= tol) dan jarak ke x*
    keduanya berada pada orde besar yang sama (selisih log10 paling banyak 1).
    Bila setara, pilih iterasi paling sedikit, dan bila iterasinya sama, pilih
    evaluasi gradien paling sedikit. Bila tidak setara, pilih yang jaraknya ke
    x* lebih kecil."""
    floor = 1e-16
    la = math.log10(max(res_a.dist, floor))
    lb = math.log10(max(res_b.dist, floor))
    setara = res_a.converged and res_b.converged and abs(la - lb) <= 1.0
    if setara and res_a.iters == res_b.iters:
        pick = name_a if res_a.n_g <= res_b.n_g else name_b
        why = "akurasi setara dan iterasi sama, dipilih evaluasi gradien paling sedikit"
    elif setara:
        pick = name_a if res_a.iters < res_b.iters else name_b
        why = "akurasi setara, dipilih iterasi paling sedikit"
    else:
        pick = name_a if res_a.dist <= res_b.dist else name_b
        why = "akurasi tidak setara, dipilih ‖x − x*‖ lebih kecil"
    return pick, why


# ------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ls-test-cgm", default="PR+", choices=list(CGM_VARIANTS),
                    help="varian CGM untuk butir (i), default PR+")
    ap.add_argument("--linesearch", default="auto",
                    choices=["auto"] + list(LINE_SEARCHES),
                    help="metode pencarian langkah untuk butir (ii)-(iii); auto = pakai aturan pemilihan")
    ap.add_argument("--cgm-variants", nargs=2, default=["FR", "PR+"],
                    choices=list(CGM_VARIANTS), metavar="V", help="dua varian CGM")
    ap.add_argument("--qn-variants", nargs=2, default=["BFGS", "DFP"],
                    choices=list(QN_VARIANTS), metavar="V", help="dua varian Quasi-Newton")
    ap.add_argument("--out", default="hasil", help="folder keluaran")
    args = ap.parse_args()

    out = args.out
    traj_dir = os.path.join(out, "lintasan")
    os.makedirs(traj_dir, exist_ok=True)

    # ---------- butir (i): uji metode pencarian langkah
    ls_results = {}
    ls_rows, ls_csv = [], []
    for uji in STARTS:
        for key, ls in LINE_SEARCHES.items():
            res = run_one(uji, CGMRule(args.ls_test_cgm), key)
            ls_results[(uji, key)] = res
            ls_rows.append([uji, ls.name, res.iters, res.n_f, res.n_g,
                            fmt_e(res.f), fmt_e(res.gnorm), res.status])
            ls_csv.append([uji, ls.name, res.iters, res.n_f, res.n_g,
                           repr(res.f), repr(res.gnorm), res.status, res.restarts])
    ls_headers = ["Uji", "Metode", "Iterasi", "Evaluasi f", "Evaluasi ∇f",
                  "f akhir", "‖∇f‖₂ akhir", "Status"]
    write_csv(os.path.join(out, "tabel_pencarian_langkah.csv"),
              ["uji", "metode", "iterasi", "eval_f", "eval_grad", "f_akhir",
               "grad_norm_akhir", "status", "restart"], ls_csv)

    best_ls, scores = choose_linesearch(ls_results)
    chosen = best_ls if args.linesearch == "auto" else args.linesearch
    score_rows = [[LINE_SEARCHES[k].name,
                   "ya" if not v[0] else "tidak", v[1], v[2]]
                  for k, v in scores.items()]

    # ---------- butir (ii) dan (iii): empat varian pada kedua titik awal
    rules = ([("CGM", v, lambda v=v: CGMRule(v)) for v in args.cgm_variants] +
             [("Quasi-Newton", v, lambda v=v: QuasiNewtonRule(v)) for v in args.qn_variants])
    var_results = {}
    var_rows, var_csv = [], []
    for uji in STARTS:
        for algo, variant, make in rules:
            res = run_one(uji, make(), chosen)
            var_results[(uji, algo, variant)] = res
            var_rows.append([uji, algo, variant, fmt_x(res.x), fmt_e(res.f),
                             fmt_e(res.gnorm), fmt_e(res.dist), res.iters,
                             res.n_f, res.n_g, res.status])
            var_csv.append([uji, algo, variant, repr(res.x[0]), repr(res.x[1]),
                            repr(res.f), repr(res.gnorm), repr(res.dist),
                            res.iters, res.n_f, res.n_g, res.status,
                            res.restarts, res.skipped_updates])
            fname = "uji%d_%s_%s_%s.csv" % (uji, "CGM" if algo == "CGM" else "QN",
                                            slug(variant), chosen)
            write_trajectory(os.path.join(traj_dir, fname), res)
    var_headers = ["Uji", "Algoritma", "Varian", "x akhir", "f akhir",
                   "‖∇f‖₂ akhir", "‖x − x*‖₂ akhir", "Iterasi",
                   "Evaluasi f", "Evaluasi ∇f", "Status"]
    write_csv(os.path.join(out, "tabel_varian.csv"),
              ["uji", "algoritma", "varian", "x_akhir_1", "x_akhir_2", "f_akhir",
               "grad_norm_akhir", "jarak_ke_optimum", "iterasi", "eval_f",
               "eval_grad", "status", "restart", "update_dilewati"], var_csv)

    # ---------- butir (iv): usulan pilihan untuk visualisasi uji 1
    plot_rows = []
    plot_choice = {}
    for algo, names in (("CGM", args.cgm_variants), ("Quasi-Newton", args.qn_variants)):
        ra = var_results[(1, algo, names[0])]
        rb = var_results[(1, algo, names[1])]
        pick, why = choose_for_plot(ra, rb, names[0], names[1])
        plot_choice[algo] = pick
        plot_rows.append([algo, pick, why])

    # ---------- keluaran teks
    md = []
    md.append("# Hasil Soal 1: Optimisasi Rosenbrock\n")
    md.append("Kriteria henti: ‖∇f‖₂ ≤ %g atau %d iterasi. Titik awal uji 1 = %s, uji 2 = %s.\n"
              % (TOL, MAX_ITER, STARTS[1], STARTS[2]))
    md.append("## (i) Uji metode pencarian langkah (CGM varian %s)\n" % args.ls_test_cgm)
    md.append(md_table(ls_headers, ls_rows) + "\n")
    md.append("Skor pemilihan otomatis (konvergen di kedua uji, total evaluasi f + ∇f, total iterasi):\n")
    md.append(md_table(["Metode", "Konvergen di kedua uji", "Total evaluasi", "Total iterasi"],
                       score_rows) + "\n")
    md.append("Metode yang dipakai untuk butir (ii) dan (iii): **%s**%s\n"
              % (LINE_SEARCHES[chosen].name,
                 "" if args.linesearch == "auto" else " (dipaksa lewat --linesearch)"))
    md.append("## (iii) Hasil uji varian CGM dan Quasi-Newton\n")
    md.append(md_table(var_headers, var_rows) + "\n")
    md.append("## (iv) Usulan pilihan hasil untuk visualisasi uji 1\n")
    md.append(md_table(["Algoritma", "Varian terpilih", "Alasan"], plot_rows) + "\n")
    md.append("Catatan penghitungan: evaluasi f dan ∇f dihitung dari semua pemanggilan "
              "di dalam algoritma. f akhir dan lintasan memakai fungsi pencatat yang tidak "
              "ikut terhitung. Binary search tidak memerlukan nilai f sehingga evaluasi f-nya 0.\n")
    text = "\n".join(md)
    with open(os.path.join(out, "hasil.md"), "w", encoding="utf-8") as fh:
        fh.write(text)

    summary = {
        "tol": TOL, "max_iter": MAX_ITER, "starts": {str(k): v for k, v in STARTS.items()},
        "pencarian_langkah_terpilih": chosen,
        "varian_cgm_uji_pencarian_langkah": args.ls_test_cgm,
        "pilihan_visualisasi_uji1": plot_choice,
        "hasil": [
            {"uji": u, "algoritma": a, "varian": v, "x": r.x, "f": r.f,
             "grad_norm": r.gnorm, "jarak_ke_optimum": r.dist, "iterasi": r.iters,
             "eval_f": r.n_f, "eval_grad": r.n_g, "status": r.status,
             "restart": r.restarts, "update_dilewati": r.skipped_updates}
            for (u, a, v), r in var_results.items()
        ],
    }
    with open(os.path.join(out, "ringkasan.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(text)
    print("Berkas keluaran ada di folder: %s" % os.path.abspath(out))


if __name__ == "__main__":
    main()
