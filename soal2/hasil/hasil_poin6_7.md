# Hasil numerik Soal 2 (Butir vi & vii): FLOP dan Waktu Eksekusi

- **Lingkungan eksekusi:** Python 3.13.15 (CPython), OS Windows 11 (AMD64), CPU Intel64 Family 6 Model 189 Stepping 1, GenuineIntel
- **Metode pengukuran:** Median dari 5 rangkaian x 100 panggilan (setelah pemanasan) menggunakan `time.perf_counter_ns`, satuan mikrodetik (us).

## Tabel Jumlah Operasi (FLOP)

| Model | FLOP Pembentukan | FLOP Evaluasi (5 titik) | Total FLOP |
|---|---:|---:|---:|
| Polinomial d=2 | 40 | 35 | 75 |
| Polinomial d=3 | 86 | 45 | 131 |
| Polinomial d=4 | 160 | 55 | 215 |
| Polinomial d=5 | 269 | 65 | 334 |
| Polinomial d=6 | 420 | 75 | 495 |
| Polinomial d=7 | 620 | 85 | 705 |
| Polinomial d=8 | 876 | 95 | 971 |
| Polinomial d=9 | 1195 | 105 | 1300 |
| Spline linear | 27 | 15 | 42 |
| Spline kubik natural | 227 | 35 | 262 |

## Tabel Waktu Eksekusi (us)

| Model | Pembentukan (us) | Evaluasi (us) | Total (us) |
|---|---:|---:|---:|
| Polinomial d=2 | 8,345 | 1,695 | 10,040 |
| Polinomial d=3 | 11,053 | 1,443 | 12,496 |
| Polinomial d=4 | 16,105 | 2,442 | 18,547 |
| Polinomial d=5 | 17,297 | 1,563 | 18,860 |
| Polinomial d=6 | 25,340 | 1,663 | 27,003 |
| Polinomial d=7 | 52,323 | 1,763 | 54,086 |
| Polinomial d=8 | 50,531 | 1,957 | 52,488 |
| Polinomial d=9 | 162,198 | 2,266 | 164,464 |
| Spline linear | 0,563 | 0,730 | 1,293 |
| Spline kubik natural | 9,373 | 0,754 | 10,127 |
