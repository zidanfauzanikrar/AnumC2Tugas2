#!/usr/bin/env python3
"""Implementasi mandiri prediksi data hilang (TK 2, Soal 2)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TRAIN_T = list(range(10))
TRAIN_Z = [0.03501094, 0.05515598, 0.09835319, 0.21396731, 0.60645765,
           0.91460833, 0.33256351, 0.13532421, 0.07021726, 0.04244032]
TEST_T = [0.25, 1.5, 4.5, 7.5, 8.75]
TEST_Z = [0.03887572, 0.07225289, 0.94117647, 0.09517515, 0.04761730]
CUBIC = [(0.03501094,0.01476603,0,0.00537901),(0.05515598,0.03090305,0.01613702,-0.00384286),
 (0.09835319,0.05164851,0.00460845,0.05935716),(0.21396731,0.23893688,0.18267992,-0.02912646),
 (0.60645765,0.51691734,0.09530054,-0.30406721),(0.91460833,-0.20468319,-0.81690108,0.43953944),
 (0.33256351,-0.51986701,0.50171726,-0.17908955),(0.13532421,-0.05370114,-0.03555139,0.02414558),
 (0.07021726,-0.05236718,0.03688536,-0.01229512)]
N_CURVE = 321   # jumlah waktu evaluasi kurva pada gambar (>= 201, sama jarak)


def gauss_partial_pivot(a: list[list[float]], b: list[float]) -> list[float]:
    """Eliminasi Gauss dengan pivot parsial dan substitusi mundur."""
    n = len(b)
    a = [row[:] for row in a]
    b = b[:]
    for k in range(n - 1):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[pivot][k]) <= 1e-15:
            raise ArithmeticError("Matriks singular atau pivot terlalu kecil")
        a[k], a[pivot] = a[pivot], a[k]
        b[k], b[pivot] = b[pivot], b[k]
        for i in range(k + 1, n):
            m = a[i][k] / a[k][k]
            a[i][k] = 0.0
            for j in range(k + 1, n):
                a[i][j] -= m * a[k][j]
            b[i] -= m * b[k]
    if abs(a[-1][-1]) <= 1e-15:
        raise ArithmeticError("Matriks singular atau pivot terlalu kecil")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = b[i] - sum(a[i][j] * x[j] for j in range(i + 1, n))
        x[i] = rhs / a[i][i]
    return x


def horner(coeff: list[float], x: float) -> float:
    value = coeff[-1]
    for c in reversed(coeff[:-1]):
        value = value * x + c
    return value


def polynomial_models() -> dict[int, tuple[list[int], list[float]]]:
    models = {}
    for degree in range(2, 10):
        ids = [(18*j + degree) // (2*degree) for j in range(degree + 1)]
        xs = [2 * TRAIN_T[i] / 9 - 1 for i in ids]
        matrix = [[x ** k for k in range(degree + 1)] for x in xs]
        coeff = gauss_partial_pivot(matrix, [TRAIN_Z[i] for i in ids])
        models[degree] = (ids, coeff)
    return models


def linear_spline() -> list[tuple[float, float]]:
    return [(TRAIN_Z[i], TRAIN_Z[i+1] - TRAIN_Z[i]) for i in range(9)]


def spline_value(coeff: list[tuple[float, float]], t: float) -> float:
    i = min(8, max(0, int(math.floor(t))))
    a, b = coeff[i]
    return a + b * (t - i)


def cubic_value(t: float) -> float:
    i = min(8, max(0, int(math.floor(t))))
    a,b,c,d=CUBIC[i]
    u=t-i
    return a+u*(b+u*(c+u*d))


def write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


# ---------------------------------------------------------------- gambar (PNG, PIL)
POLY_COLORS = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628', '#f781bf', '#17becf']
SPLINE_COLOR = '#111111'
SS, OUT_SCALE = 4, 2     # digambar 4x lalu diperkecil ke 2x supaya halus (anti-aliasing)

FONT_REG = ['C:/Windows/Fonts/arial.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'arial.ttf', 'DejaVuSans.ttf']
FONT_BOLD = ['C:/Windows/Fonts/arialbd.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
             '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
             '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf']


def font(size, bold=False):
    for p in (FONT_BOLD if bold else FONT_REG):
        try:
            return ImageFont.truetype(p, int(size))
        except OSError:
            pass
    return ImageFont.load_default()


def idn(v: float, nd: int = 2) -> str:
    """Angka dengan koma desimal."""
    return f'{v:.{nd}f}'.replace('.', ',')


def tick_text(v: float) -> str:
    return idn(v, 2).rstrip('0').rstrip(',') or '0'


def nice_ticks(lo: float, hi: float, n: int = 6):
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag + 1e-12)
    start = math.floor(lo / step + 1e-9) * step
    ticks, v = [], start
    while True:
        ticks.append(round(v, 10))
        if v >= hi - 1e-9:      # tick terakhir harus menutupi nilai maksimum data
            break
        v += step
    return ticks


def rich_image(parts, size, fill='#222', bold=False):
    """Teks dengan subskrip 's', superskrip 'p', dan topi 'hat' (z dengan ^ di atasnya)."""
    f, fs = font(size, bold), font(max(8, size * 0.68), bold)
    tmp = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    items, w = [], 0.0
    for kind, txt in parts:
        tw = tmp.textlength(txt, font=fs if kind in ('s', 'p') else f)
        items.append((kind, txt, tw))
        w += tw
    im = Image.new('RGBA', (int(w) + 8, int(size * 1.9)), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    x, base = 4.0, int(size * 1.25)
    for kind, txt, tw in items:
        if kind == 's':
            d.text((x, base + size * 0.22), txt, font=fs, fill=fill, anchor='ls')
        elif kind == 'p':
            d.text((x, base - size * 0.42), txt, font=fs, fill=fill, anchor='ls')
        else:
            d.text((x, base), txt, font=f, fill=fill, anchor='ls')
            if kind == 'hat':
                d.line([(x + tw * .15, base - size * .62), (x + tw * .5, base - size * .84),
                        (x + tw * .85, base - size * .62)], fill=fill, width=max(1, int(size / 13)))
        x += tw
    return im


class Fig:
    """Kanvas bantu: semua koordinat dalam piksel logis, digambar SS kali lebih besar."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.im = Image.new('RGB', (w * SS, h * SS), 'white')
        self.d = ImageDraw.Draw(self.im)

    def line(self, pts, color, width=1.5, dash=None):
        P = [(x * SS, y * SS) for x, y in pts]
        if not dash:
            if len(P) == 2:
                self.d.line(P, fill=color, width=max(1, int(width * SS)))
            else:
                self.d.line(P, fill=color, width=max(1, int(width * SS)), joint='curve')
            return
        on, off = dash[0] * SS, dash[1] * SS
        draw_on, remain = True, on
        for (x1, y1), (x2, y2) in zip(P, P[1:]):
            L = math.hypot(x2 - x1, y2 - y1)
            pos = 0.0
            while pos < L - 1e-9:
                step = min(remain, L - pos)
                if draw_on:
                    a, b = pos / L, (pos + step) / L
                    self.d.line([(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a), (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b)],
                                fill=color, width=max(1, int(width * SS)))
                pos += step
                remain -= step
                if remain <= 1e-9:
                    draw_on = not draw_on
                    remain = on if draw_on else off

    def circle(self, x, y, r, color):
        self.d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=color)

    def square(self, x, y, r, color):
        self.d.rectangle(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=color)

    def triangle(self, x, y, r, color):
        self.d.polygon([(x * SS, (y - r) * SS), ((x + r) * SS, (y + r * .8) * SS), ((x - r) * SS, (y + r * .8) * SS)], fill=color)

    def cross(self, x, y, r, color, width=2.4):
        self.line([(x - r, y - r), (x + r, y + r)], color, width)
        self.line([(x - r, y + r), (x + r, y - r)], color, width)

    def text(self, content, x, y, size, anchor='mm', bold=False, rotate=0, fill='#222'):
        parts = [('n', content)] if isinstance(content, str) else content
        t = rich_image(parts, size * SS, fill, bold)
        if rotate:
            t = t.rotate(rotate, expand=True)
        w, h = t.size
        ax = {'l': 0, 'm': w / 2, 'r': w}[anchor[0]]
        ay = {'t': 0, 'm': h / 2, 'b': h}[anchor[1]]
        self.im.paste(t, (int(x * SS - ax), int(y * SS - ay)), t)

    def save(self, path):
        self.im.resize((self.w * OUT_SCALE, self.h * OUT_SCALE), Image.LANCZOS).save(path)


def chart_axes(fig, x0, y0, w, h, title, xlim, ylim, xlabel, ylabel, xticks, yticks, ylog=False):
    """Sumbu + grid. Bila ylog, ylim berupa eksponen basis 10 dan yticks berupa eksponen bulat."""
    xmin, xmax = xlim
    ymin, ymax = ylim
    sx = lambda x: x0 + (x - xmin) / (xmax - xmin) * w
    if ylog:
        sy = lambda e: y0 + (ymax - e) / (ymax - ymin) * h       # e = log10(nilai)
    else:
        sy = lambda y: y0 + (ymax - y) / (ymax - ymin) * h
    fig.text(title, x0 + w / 2, y0 - 24, 17, 'mm', bold=True)
    for t in xticks:
        fig.line([(sx(t), y0), (sx(t), y0 + h)], '#e2e2e2', 1)
        fig.text(tick_text(t), sx(t), y0 + h + 8, 12, 'mt')
    for t in yticks:
        fig.line([(x0, sy(t)), (x0 + w, sy(t))], '#e2e2e2', 1)
        label = [('n', '10'), ('p', str(t))] if ylog else tick_text(t)
        fig.text(label, x0 - 8, sy(t), 12, 'rm')
    fig.line([(x0, y0 + h), (x0 + w, y0 + h)], '#333', 1.5)
    fig.line([(x0, y0), (x0, y0 + h)], '#333', 1.5)
    fig.text(xlabel, x0 + w / 2, y0 + h + 36, 14, 'mm')
    fig.text(ylabel, x0 - 58, y0 + h / 2, 14, 'mm', rotate=90)
    return sx, sy


def legend(fig, x, y, items, cols, colw, rowh=20):
    """items: (label, warna, jenis) dengan jenis line | dash | dot | cross."""
    for k, (label, color, kind) in enumerate(items):
        cx, cy = x + (k % cols) * colw, y + (k // cols) * rowh
        if kind == 'line':
            fig.line([(cx, cy), (cx + 24, cy)], color, 2.4)
        elif kind == 'dash':
            fig.line([(cx, cy), (cx + 24, cy)], color, 2.4, dash=(6, 4))
        elif kind == 'dot':
            fig.circle(cx + 12, cy, 4.5, color)
        elif kind == 'cross':
            fig.cross(cx + 12, cy, 5, color, 2.2)
        fig.text(label, cx + 30, cy, 12, 'lm')


def draw_data_markers(fig, sx, sy):
    for t, z in zip(TRAIN_T, TRAIN_Z):
        fig.circle(sx(t), sy(z), 4, '#111')
    for t, z in zip(TEST_T, TEST_Z):
        fig.cross(sx(t), sy(z), 5, '#111', 2.4)


def save_plots(outdir: Path, models, linear, predictions):
    tg = [9 * j / (N_CURVE - 1) for j in range(N_CURVE)]
    poly_curves = {d: [horner(c, 2 * t / 9 - 1) for t in tg] for d, (_, c) in models.items()}
    lin_curve = [spline_value(linear, t) for t in tg]
    cub_curve = [cubic_value(t) for t in tg]
    train_test = TRAIN_Z + TEST_Z
    xt = list(range(10))

    # ---------------- Gambar 1 ----------------
    fig = Fig(1240, 615)
    allp = [v for c in poly_curves.values() for v in c] + train_test
    pad = 0.04 * (max(allp) - min(allp))
    yt = nice_ticks(min(allp) - pad, max(allp) + pad, 6)
    sx, sy = chart_axes(fig, 85, 60, 500, 380, 'Polinomial basis standar, d = 2 sampai 9',
                        (0, 9), (yt[0], yt[-1]), 'Waktu, t (detik)', 'Amplitudo, z (mm)', xt, yt)
    for idx, d in enumerate(models):
        fig.line([(sx(t), sy(v)) for t, v in zip(tg, poly_curves[d])], POLY_COLORS[idx], 1.8)
    draw_data_markers(fig, sx, sy)
    legend(fig, 90, 512, [(f'd = {d}', POLY_COLORS[i], 'line') for i, d in enumerate(models)], 4, 120)
    legend(fig, 90, 556, [('Data latih', '#111', 'dot'), ('Data uji (nilai asli)', '#111', 'cross')], 2, 150)

    allspl = lin_curve + cub_curve + train_test
    yt2 = nice_ticks(min(0, min(allspl)), max(allspl) * 1.04, 6)
    sx2, sy2 = chart_axes(fig, 700, 60, 500, 380, 'Spline linear dan spline kubik natural',
                          (0, 9), (yt2[0], yt2[-1]), 'Waktu, t (detik)', 'Amplitudo, z (mm)', xt, yt2)
    fig.line([(sx2(t), sy2(v)) for t, v in zip(tg, lin_curve)], SPLINE_COLOR, 2.2, dash=(7, 4))
    fig.line([(sx2(t), sy2(v)) for t, v in zip(tg, cub_curve)], SPLINE_COLOR, 2.4)
    draw_data_markers(fig, sx2, sy2)
    legend(fig, 705, 512, [('Spline linear', SPLINE_COLOR, 'dash'), ('Spline kubik natural', SPLINE_COLOR, 'line')], 2, 170)
    legend(fig, 705, 556, [('Data latih', '#111', 'dot'), ('Data uji (nilai asli)', '#111', 'cross')], 2, 170)
    fig.save(outdir / 'gambar_kurva.png')

    # ---------------- Gambar 2 ----------------
    fig = Fig(1240, 635)
    names = [f'd = {d}' for d in models] + ['Spline linear', 'Spline kubik']
    allerr = [e for r in predictions for e in r['errors']]
    lo_e = math.floor(math.log10(min(allerr)))
    hi_e = math.log10(max(allerr)) + 0.12
    exps = [k for k in range(lo_e, 1) if k <= hi_e]
    sx, sy = chart_axes(fig, 90, 60, 500, 380, 'Galat absolut pada tiap waktu uji', (0, 9), (lo_e, hi_e),
                        'Waktu uji, t (detik)',
                        [('n', 'Galat absolut |'), ('hat', 'z'), ('n', ' − z| (mm), skala log')],
                        xt, exps, ylog=True)
    items = []
    for i, r in enumerate(predictions):
        pts = [(sx(t), sy(math.log10(e))) for t, e in zip(TEST_T, r['errors'])]
        if i < 8:
            color, dash, wd = POLY_COLORS[i], None, 1.6
        elif i == 8:
            color, dash, wd = SPLINE_COLOR, (7, 4), 2.6
        else:
            color, dash, wd = SPLINE_COLOR, None, 2.8
        fig.line(pts, color, wd, dash)
        for x, y in pts:
            if i == 8:
                fig.square(x, y, 4, color)
            elif i == 9:
                fig.triangle(x, y, 6, color)
            else:
                fig.circle(x, y, 3, color)
        items.append((names[i], color, 'dash' if i == 8 else 'line'))
    legend(fig, 95, 512, items, 4, 115, rowh=20)

    maxnorm = max(r['norm'] for r in predictions)
    nt = nice_ticks(0, maxnorm * 1.12, 7)
    sx2, sy2 = chart_axes(fig, 700, 60, 500, 380, [('n', 'Norma ℓ'), ('s', '2'), ('n', ' galat terhadap derajat polinomial')],
                          (1.5, 9.5), (0, nt[-1]), 'Derajat polinomial, d',
                          [('n', 'Norma ℓ'), ('s', '2'), ('n', ' galat (mm)')], list(range(2, 10)), nt)
    degs = list(range(2, 10))
    fig.line([(sx2(degs[i]), sy2(predictions[i]['norm'])) for i in range(8)], '#999999', 1.2)
    for r, dash, label in ((predictions[8], (7, 4), 'Spline linear'), (predictions[9], None, 'Spline kubik natural')):
        y = sy2(r['norm'])
        fig.line([(sx2(1.5), y), (sx2(9.5), y)], SPLINE_COLOR, 2.4, dash)
        fig.text(f'{label}: {idn(r["norm"], 4)}', sx2(1.5) + 8, y - 11, 12, 'lm')
    for i in range(8):
        x, y = sx2(degs[i]), sy2(predictions[i]['norm'])
        fig.circle(x, y, 5, POLY_COLORS[i])
        fig.text(idn(predictions[i]['norm'], 3), x, y - 16, 11, 'mm')
    legend(fig, 705, 512, [('Polinomial (warna = derajat, sama dengan panel kiri)', '#777', 'dot'),
                           ('Spline linear', SPLINE_COLOR, 'dash'), ('Spline kubik natural', SPLINE_COLOR, 'line')], 1, 0, rowh=22)
    fig.save(outdir / 'gambar_galat.png')


# ---------------------------------------------------------------- utama
def main():
    root = Path(__file__).resolve().parent
    outdir = root/'hasil'
    outdir.mkdir(exist_ok=True)
    polys = polynomial_models()
    lin = linear_spline()
    predictions=[]
    coefficient_rows=[]
    for d,(ids,c) in polys.items():
        coefficient_rows.append([d, ';'.join(map(str,ids)), *c])
        vals=[horner(c, 2*t/9-1) for t in TEST_T]
        errors=[abs(a-b) for a,b in zip(vals,TEST_Z)]
        predictions.append({'name':f'Polinomial d={d}','values':vals,'errors':errors,'norm':math.sqrt(sum(e*e for e in errors))})
    lin_rows=[]
    for i,(a,b) in enumerate(lin): lin_rows.append([i,i,i+1,a,b])
    vals=[spline_value(lin,t) for t in TEST_T]
    errors=[abs(a-b) for a,b in zip(vals,TEST_Z)]
    predictions.append({'name':'Spline linear','values':vals,'errors':errors,'norm':math.sqrt(sum(e*e for e in errors))})
    vals=[cubic_value(t) for t in TEST_T]
    errors=[abs(a-b) for a,b in zip(vals,TEST_Z)]
    predictions.append({'name':'Spline kubik natural','values':vals,'errors':errors,'norm':math.sqrt(sum(e*e for e in errors))})
    write_csv(outdir/'koefisien_polinomial.csv',['derajat','indeks_latih','c0','c1','c2','c3','c4','c5','c6','c7','c8','c9'],coefficient_rows)
    write_csv(outdir/'koefisien_spline_linear.csv',['segmen','t_kiri','t_kanan','a','b'],lin_rows)
    rows=[]
    for k,(t,z) in enumerate(zip(TEST_T,TEST_Z)):
        rows.append([k,t,z]+[v for r in predictions for v in (r['values'][k],r['errors'][k])])
    headers=['indeks_uji','t_detik','z_asli_mm']
    for r in predictions: headers += [r['name']+'_prediksi',r['name']+'_galat_abs']
    write_csv(outdir/'prediksi_galat.csv',headers,rows)
    write_csv(outdir/'norma_l2.csv',['model','norma_l2_mm'],[[r['name'],r['norm']] for r in predictions])
    save_plots(outdir,polys,lin,predictions)

    # hasil.md: koma desimal, siap salin ke laporan
    tt = ' | '.join(f't = {idn(t, 2)}' for t in TEST_T)
    md = ['# Hasil numerik Soal 2: prediksi dan galat', '',
          'Prediksi memakai 8 polinomial basis standar, spline linear, dan spline kubik natural (koefisien dari bagian Anggota 3). Nilai asli data uji hanya dipakai untuk evaluasi. Semua nilai dalam mm.', '',
          '## Tabel prediksi z-topi dan nilai asli z', '',
          f'| Model | {tt} |', '|---|---:|---:|---:|---:|---:|',
          '| Nilai asli z | ' + ' | '.join(idn(z, 6) for z in TEST_Z) + ' |']
    for r in predictions:
        md.append('| ' + r['name'] + ' | ' + ' | '.join(idn(v, 6) for v in r['values']) + ' |')
    md += ['', '## Tabel galat absolut dan norma l2', '',
           f'| Model | {tt} | Norma l2 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in predictions:
        md.append('| ' + r['name'] + ' | ' + ' | '.join(idn(e, 6) for e in r['errors']) + f' | {idn(r["norm"], 6)} |')
    md += ['', '## Koefisien spline linear (koordinat lokal t - t_i, t_i ujung kiri segmen)', '',
           '| Segmen i | Interval (detik) | a_i (mm) | b_i (mm/detik) |', '|---:|---|---:|---:|']
    for i, (a, b) in enumerate(lin):
        md.append(f'| {i} | [{i}, {i+1}] | {idn(a, 8)} | {idn(b, 8)} |')
    md += ['', '## Koefisien polinomial (basis x = 2t/9 - 1, pangkat naik)', '',
           '| Koef. | ' + ' | '.join(f'd = {d}' for d in polys) + ' |', '|---|' + '---:|' * len(polys),
           '| Titik latih (indeks) | ' + ' | '.join(' '.join(map(str, polys[d][0])) for d in polys) + ' |']
    for p in range(10):
        cells = [f'{polys[d][1][p]:.4e}'.replace('.', ',') if p <= d else '–' for d in polys]
        md.append(f'| c{p} | ' + ' | '.join(cells) + ' |')
    (outdir/'hasil.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(f"Berhasil: {len(polys)} polinomial, 2 spline, 5 titik uji; keluaran: {outdir}")


if __name__ == '__main__':
    main()