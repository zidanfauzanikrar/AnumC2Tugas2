# TK 2 Analisis Numerik, Soal 1: Optimisasi Rosenbrock

Kode untuk membandingkan Conjugate Gradient (CGM) dan Quasi-Newton pada fungsi
f(x, y) = 100(y - x^2)^2 + (1 - x)^2. Semua algoritma utama ditulis sendiri dalam
Python murni. Tidak ada pustaka luar (numpy, scipy, dan sejenisnya).

## Kebutuhan

Python 3.8 atau lebih baru. Dikembangkan dan diuji dengan Python 3.13.

## Cara menjalankan

```bash
python3 test_soal1.py          # uji sanity (9 uji, harus semua lolos)
python3 run_experiments.py     # menjalankan seluruh eksperimen, hasil ke folder hasil/
```

Opsi `run_experiments.py`:

| Opsi | Isi | Default |
|---|---|---|
| `--ls-test-cgm V` | varian CGM untuk uji pencarian langkah (butir i) | `PR+` |
| `--linesearch {auto,binary,armijo}` | pencarian langkah untuk butir (ii) dan (iii). `auto` memakai aturan pemilihan di bawah | `auto` |
| `--cgm-variants V1 V2` | dua varian CGM. Pilihan: `FR`, `PR+`, `HS+`, `DY` | `FR PR+` |
| `--qn-variants V1 V2` | dua varian Quasi-Newton. Pilihan: `BFGS`, `DFP` | `BFGS DFP` |
| `--out DIR` | folder keluaran | `hasil` |

Hasilnya deterministik, jadi menjalankan ulang akan memberi angka yang sama.

## Struktur berkas

| Berkas | Isi |
|---|---|
| `util.py` | operasi vektor dan matriks dasar |
| `rosenbrock.py` | fungsi, gradien, dan penghitung evaluasi |
| `linesearch.py` | binary search dan Armijo backtracking |
| `optimizers.py` | rumus beta CGM, pembaruan BFGS dan DFP, serta pengendali iterasi |
| `run_experiments.py` | menjalankan butir (i) sampai (iii) dan menulis keluaran |
| `test_soal1.py` | uji sanity |

## Keluaran di folder `hasil/`

| Berkas | Isi |
|---|---|
| `hasil.md` | tabel butir (i) dan (iii) siap salin, skor pemilihan, usulan pilihan untuk visualisasi |
| `tabel_pencarian_langkah.csv` | tabel butir (i) |
| `tabel_varian.csv` | tabel butir (iii), ditambah jumlah evaluasi, status, restart, dan pembaruan yang dilewati |
| `ringkasan.json` | semua hasil dalam satu berkas |
| `lintasan/*.csv` | lintasan setiap percobaan, dipakai untuk visualisasi (butir iv) |

Format `lintasan/uji{1,2}_{CGM,QN}_{varian}_{metode}.csv`: kolom `k, x, y, f, grad_norm, alpha`.
Baris `k = 0` adalah titik awal (kolom `alpha` kosong). Tanda `+` pada nama varian ditulis `plus`
(contoh `uji1_CGM_PRplus_binary.csv`).

## Rincian implementasi

**Kriteria henti.** Berhenti saat ||grad f||_2 <= 1e-6 atau setelah 10.000 iterasi. Dua status
tambahan dipakai bila terjadi masalah numerik: `line_search_failed` dan `diverged`.

**Binary search.** Memakai phi'(alpha) = grad f(x + alpha d)^T d. Titik a = 0 sudah memenuhi
phi'(0) < 0. Batas b dicari dengan menggandakan alpha mulai dari 1 sampai phi'(b) > 0, lalu
interval dibagi dua sampai lebarnya kurang dari 1e-6. Nilai alpha yang dipakai adalah titik tengah
interval terakhir.

**Armijo backtracking.** Mulai dari alpha = 1, kalikan 0,5 sampai
f(x + alpha d) <= f(x) + 1e-4 alpha grad f(x)^T d.

**Penghitungan evaluasi.** Evaluasi f dan evaluasi grad f dihitung terpisah dari semua pemanggilan
di dalam algoritma:

- Evaluasi grad f: gradien di x_0, semua evaluasi phi' pada binary search, dan gradien di x_{k+1} setiap iterasi.
- Evaluasi f: f(x_0) dan setiap percobaan alpha pada Armijo. Binary search hanya memakai gradien sehingga evaluasi f-nya 0.
- Kolom "f akhir" dan kolom f pada file lintasan dihitung dengan fungsi pencatat yang tidak ikut terhitung.

**CGM.** d_{k+1} = -g_{k+1} + beta_k d_k dengan d_0 = -g_0. Rumus beta:

- FR: g_{k+1}^T g_{k+1} / g_k^T g_k
- PR+: max(0, g_{k+1}^T y_k / g_k^T g_k)
- HS+: max(0, g_{k+1}^T y_k / d_k^T y_k)
- DY: g_{k+1}^T g_{k+1} / d_k^T y_k, dengan beta = 0 bila d_k^T y_k <= 0

**Quasi-Newton.** d_k = -B_k^{-1} g_k. Program menyimpan H_k = B_k^{-1} dengan H_0 = I, sehingga
tidak perlu menyelesaikan sistem linear di setiap iterasi. Dengan s_k = x_{k+1} - x_k dan
y_k = g_{k+1} - g_k:

- BFGS: H+ = H + (1 + y^T H y / s^T y) s s^T / (s^T y) - (H y s^T + s y^T H) / (s^T y)
- DFP: H+ = H + s s^T / (s^T y) - H y y^T H / (y^T H y)

Kedua rumus ini ekuivalen dengan pembaruan B_k lewat formula Sherman-Morrison-Woodbury.

**Pengaman numerik.**

- Bila d_k bukan arah turun (g^T d >= 0) atau pencarian langkah gagal, arah diganti dengan -g (restart). Jumlah restart tercatat di `tabel_varian.csv`.
- Pembaruan Quasi-Newton dilewati bila s^T y <= 1e-10 ||s|| ||y|| (kondisi kelengkungan gagal). Armijo tidak menjamin kondisi Wolfe, jadi hal ini bisa terjadi. Jumlahnya tercatat di `tabel_varian.csv`.
- Nilai yang meledak dibaca sebagai inf atau nan. Armijo menolak titik tersebut dan iterasi dihentikan dengan status `diverged` bila norma gradien tidak berhingga.

## Aturan pemilihan otomatis

**Metode pencarian langkah (butir i).** Metode yang konvergen di kedua uji didahulukan, lalu yang
total evaluasi (f + grad f) terkecil, lalu total iterasi terkecil. Aturan ini hanya usulan.
Pilihan akhir dan alasannya tetap perlu ditulis di laporan. Gunakan `--linesearch` untuk memaksa
metode lain.

**Hasil untuk visualisasi uji 1 (butir iv).** Dua varian dianggap setara akurasinya bila keduanya
konvergen dan ||x - x*||_2 keduanya berselisih paling banyak satu orde besar (selisih log10 <= 1).
Bila setara, dipilih varian dengan iterasi paling sedikit. Bila tidak setara, dipilih varian dengan
||x - x*||_2 lebih kecil. Aturan ini juga hanya usulan, dan penjelasan penilaiannya perlu ditulis di laporan.

## Catatan

- DFP dengan Armijo sangat peka terhadap galat pembulatan. Perubahan kecil pada urutan operasi
  hitung dapat mengubah jumlah iterasinya secara besar. Karena itu uji otomatis tidak memasukkan kasus ini.
- DY dengan binary search dapat diverge pada Rosenbrock. Varian ini tersedia di kode tetapi
  tidak dipakai secara default.

## Visualisasi Soal 1

Setelah CSV lintasan tersedia di `soal1/hasil/lintasan/`, jalankan skrip visualisasi dari folder utama repositori:

```bash
python soal1/visualisasi.py
```

Skrip membaca lintasan uji 1 untuk CGM PR+ dan Quasi-Newton BFGS, lalu menghasilkan dua gambar PNG: kontur logaritmik dan log norma gradien. Gambar disimpan di `soal1/hasil/visualisasi/`. Pembuatan gambar memerlukan Pillow.


# TK 2 Analisis Numerik, Soal 2: Prediksi Data Hilang
---

# TK 2 Analisis Numerik, Soal 2: Prediksi Data Hilang

Kode untuk memodelkan dan memprediksi amplitudo getaran tanah z (mm) yang hilang pada lima waktu uji t in {0.25, 1.5, 4.5, 7.5, 8.75} detik berdasarkan sepuluh data latih di t = 0, 1, ..., 9 detik. Seluruh algoritma numerik utama ditulis sendiri dalam Python murni tanpa pustaka numerik eksternal (numpy, scipy, dan sejenisnya).

## Kebutuhan

- Python 3.8 atau lebih baru (diuji pada Python 3.13.15).
- Pustaka `Pillow` (`PIL`) hanya digunakan untuk membuat gambar grafik PNG pada `soal2.py` (instalasi: `pip install pillow`).

## Cara menjalankan

Jalankan perintah berikut dari dalam direktori Soal 2 secara berurutan:

```bash
python cubic_spline.py      # menghitung koefisien spline kubik natural (butir iii)
python soal2.py             # menghitung polinomial, spline linear, evaluasi galat, dan grafik (butir i, ii, iv, v)
python benchmark_flop.py    # menghitung FLOP dan mengukur waktu eksekusi (butir vi, vii)
```

Seluruh hasil numerik dan grafik otomatis tersimpan ke dalam folder `hasil/`.

## Struktur berkas

| Berkas | Isi |
|---|---|
| `cubic_spline.py` | Pembentukan koefisien spline kubik natural menggunakan Algoritma Thomas (TDMA) serta fungsi evaluasi dalam koordinat lokal `(t - t_i)` |
| `soal2.py` | Pembentukan polinomial basis standar derajat `d = 2..9` (pemetaan domain `[-1, 1]`, sistem Vandermonde, eliminasi Gauss berpivot parsial, skema Horner), spline linear, evaluasi prediksi dan norma `l2`, serta pembuatan grafik PNG |
| `benchmark_flop.py` | Perhitungan jumlah operasi (FLOP) dan pengukuran waktu eksekusi beresolusi tinggi (`time.perf_counter_ns`) yang dipisahkan antara tahap pembentukan dan evaluasi |

## Keluaran di folder `hasil/`

| Berkas | Isi |
|---|---|
| `hasil_cubic.md` | Tabel koefisien spline kubik natural (butir iii) siap salin |
| `hasil.md` | Tabel prediksi, galat absolut, norma `l2`, koefisien spline linear, dan koefisien polinomial siap salin |
| `hasil_poin6_7.md` | Tabel jumlah operasi (FLOP) dan median waktu eksekusi beserta info lingkungan eksekusi siap salin |
| `koefisien_spline_kubik.csv` | Koefisien `(a_i, b_i, c_i, d_i)` tiap segmen spline kubik natural |
| `koefisien_spline_linear.csv` | Koefisien `(a_i, b_i)` tiap segmen spline linear |
| `koefisien_polinomial.csv` | Koefisien `c_0..c_9` polinomial derajat 2 sampai 9 |
| `prediksi_galat.csv` | Nilai prediksi dan galat absolut seluruh model pada kelima waktu uji |
| `norma_l2.csv` | Rekapitulasi norma `l2` galat seluruh model |
| `jumlah_operasi_flop.csv` | Jumlah FLOP pembentukan, evaluasi (5 titik uji), dan total |
| `waktu_eksekusi.csv` | Median waktu eksekusi pembentukan, evaluasi, dan total dalam satuan mikrodetik (`us`) |
| `gambar_kurva.png` | Grafik kurva polinomial derajat 2-9 dan kedua model spline pada 321 titik evaluasi (Gambar 1) |
| `gambar_galat.png` | Grafik galat absolut pada tiap waktu uji dan norma `l2` terhadap derajat polinomial (Gambar 2) |

## Rincian implementasi

**Polinomial basis standar (butir i).** Untuk setiap derajat `d = 2, 3, ..., 9`, dipilih `d + 1` titik latih dengan indeks `(18 * j + d) // (2 * d)` untuk `j = 0, ..., d`. Waktu dipetakan ke `x = 2t/9 - 1` pada `[-1, 1]`, disusun ke dalam matriks Vandermonde, diselesaikan dengan eliminasi Gauss berpivot parsial dan substitusi mundur, serta dievaluasi menggunakan skema Horner.

**Spline linear (butir ii).** Dibentuk pada seluruh 10 titik latih (9 segmen) dengan `S_i(t) = a_i + b_i(t - t_i)`, di mana `a_i = z_i` dan `b_i = (z_{i+1} - z_i) / (t_{i+1} - t_i)`.

**Spline kubik natural (butir iii).** Dibentuk pada seluruh 10 titik latih (9 segmen) dengan syarat batas turunan kedua nol pada kedua ujung interval (`c_0 = 0` dan `c_9 = 0`). Sistem persamaan linear tridiagonal berukuran `10 x 10` diselesaikan menggunakan Algoritma Thomas (TDMA) dalam kompleksitas linear `O(n)` untuk memperoleh koefisien `(a_i, b_i, c_i, d_i)` tiap segmen.

**Jumlah operasi dan waktu eksekusi (butir vi & vii).**
- FLOP dihitung dari operasi aritmetika riil (`+`, `-`, `*`, `/`) tanpa menyertakan perbandingan, pengindeksan, dan pemindahan data.
- Waktu eksekusi diukur menggunakan jam monoton `time.perf_counter_ns()` setelah pemanasan 100 panggilan, dengan mengambil nilai median dari 5 rangkaian yang masing-masing berisi 100 panggilan per tahap (pembentukan dan evaluasi dipisah).