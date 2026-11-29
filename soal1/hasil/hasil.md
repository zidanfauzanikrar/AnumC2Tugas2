# Hasil Soal 1: Optimisasi Rosenbrock

Kriteria henti: ‖∇f‖₂ ≤ 1e-06 atau 10000 iterasi. Titik awal uji 1 = (-1.2, 1.0), uji 2 = (3.0, -2.0).

## (i) Uji metode pencarian langkah (CGM varian PR+)

| Uji | Metode | Iterasi | Evaluasi f | Evaluasi ∇f | f akhir | ‖∇f‖₂ akhir | Status |
|---|---|---|---|---|---|---|---|
| 1 | Binary search | 34 | 0 | 752 | 4.831e-18 | 9.744e-08 | converged |
| 1 | Armijo | 1124 | 11188 | 1125 | 4.613e-14 | 9.612e-07 | converged |
| 2 | Binary search | 33 | 0 | 732 | 7.895e-18 | 1.332e-08 | converged |
| 2 | Armijo | 1061 | 10549 | 1062 | 3.368e-13 | 9.510e-07 | converged |

Skor pemilihan otomatis (konvergen di kedua uji, total evaluasi f + ∇f, total iterasi):

| Metode | Konvergen di kedua uji | Total evaluasi | Total iterasi |
|---|---|---|---|
| Binary search | ya | 1484 | 67 |
| Armijo | ya | 23924 | 2185 |

Metode yang dipakai untuk butir (ii) dan (iii): **Binary search**

## (iii) Hasil uji varian CGM dan Quasi-Newton

| Uji | Algoritma | Varian | x akhir | f akhir | ‖∇f‖₂ akhir | ‖x − x*‖₂ akhir | Iterasi | Evaluasi f | Evaluasi ∇f | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | CGM | FR | (1.00000014, 1.00000028) | 1.938e-14 | 2.453e-07 | 3.113e-07 | 35 | 0 | 771 | converged |
| 1 | CGM | PR+ | (1.00000000, 1.00000000) | 4.831e-18 | 9.744e-08 | 6.842e-10 | 34 | 0 | 752 | converged |
| 1 | Quasi-Newton | BFGS | (0.99999999, 0.99999998) | 3.003e-16 | 5.904e-07 | 2.516e-08 | 13 | 0 | 308 | converged |
| 1 | Quasi-Newton | DFP | (0.99999999, 0.99999998) | 3.003e-16 | 5.902e-07 | 2.517e-08 | 13 | 0 | 352 | converged |
| 2 | CGM | FR | (1.00000008, 1.00000015) | 5.832e-15 | 2.548e-07 | 1.705e-07 | 3938 | 0 | 86637 | converged |
| 2 | CGM | PR+ | (1.00000000, 1.00000001) | 7.895e-18 | 1.332e-08 | 6.254e-09 | 33 | 0 | 732 | converged |
| 2 | Quasi-Newton | BFGS | (1.00000000, 1.00000000) | 2.455e-19 | 2.084e-08 | 3.793e-10 | 40 | 0 | 942 | converged |
| 2 | Quasi-Newton | DFP | (1.00000000, 1.00000000) | 1.046e-18 | 4.332e-08 | 7.406e-10 | 40 | 0 | 1234 | converged |

## (iv) Usulan pilihan hasil untuk visualisasi uji 1

| Algoritma | Varian terpilih | Alasan |
|---|---|---|
| CGM | PR+ | akurasi tidak setara, dipilih ‖x − x*‖ lebih kecil |
| Quasi-Newton | BFGS | akurasi setara dan iterasi sama, dipilih evaluasi gradien paling sedikit |

Catatan penghitungan: evaluasi f dan ∇f dihitung dari semua pemanggilan di dalam algoritma. f akhir dan lintasan memakai fungsi pencatat yang tidak ikut terhitung. Binary search tidak memerlukan nilai f sehingga evaluasi f-nya 0.
