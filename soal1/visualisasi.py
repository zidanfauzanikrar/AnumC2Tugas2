"""Buat dua visualisasi Soal 1 butir (iv) dari CSV lintasan."""

from pathlib import Path
import csv, math
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'hasil' / 'lintasan'
OUT = ROOT / 'hasil' / 'visualisasi'
OUT.mkdir(parents=True, exist_ok=True)
FILES = {'CGM (PR+)': 'uji1_CGM_PRplus_binary.csv',
         'Quasi-Newton (BFGS)': 'uji1_QN_BFGS_binary.csv'}
COLORS = {'CGM (PR+)': '#1769aa', 'Quasi-Newton (BFGS)': '#d1495b'}

FONT_REG = ['C:/Windows/Fonts/arial.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'arial.ttf', 'DejaVuSans.ttf']
FONT_BOLD = ['C:/Windows/Fonts/arialbd.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
             '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
             '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf']


def font(size, bold=False):
    for p in (FONT_BOLD if bold else FONT_REG):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def rich_image(parts, size, fill='#222', bold=False):
    """Teks dengan subskrip ('s'), superskrip ('p'), dan simbol nabla ('nabla').
    parts: list (jenis, teks). Jenis 'n' = teks biasa."""
    f, fs = font(size, bold), font(max(8, int(size * 0.68)), bold)
    tmp = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    items, w = [], 0.0
    for kind, txt in parts:
        if kind == 'n':
            tw = tmp.textlength(txt, font=f)
        elif kind in ('s', 'p'):
            tw = tmp.textlength(txt, font=fs)
        else:  # nabla
            tw = size * 0.75
        items.append((kind, txt, tw))
        w += tw
    im = Image.new('RGBA', (int(w) + 6, int(size * 1.9)), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    x, base = 3.0, int(size * 1.25)
    for kind, txt, tw in items:
        if kind == 'n':
            d.text((x, base), txt, font=f, fill=fill, anchor='ls')
        elif kind == 's':
            d.text((x, base + size * 0.22), txt, font=fs, fill=fill, anchor='ls')
        elif kind == 'p':
            d.text((x, base - size * 0.42), txt, font=fs, fill=fill, anchor='ls')
        else:
            top = base - size * 0.72
            d.polygon([(x + 1, top), (x + tw - 1, top), (x + tw / 2, base)],
                      outline=fill, width=max(1, size // 11))
        x += tw
    return im


def put(im, parts, x, y, size, fill='#222', bold=False, anchor='mm', rotate=0):
    t = rich_image(parts, size, fill, bold)
    if rotate:
        t = t.rotate(rotate, expand=True)
    w, h = t.size
    ax = {'l': 0, 'm': w / 2, 'r': w}[anchor[0]]
    ay = {'t': 0, 'm': h / 2, 'b': h}[anchor[1]]
    im.paste(t, (int(x - ax), int(y - ay)), t)


def read_path(file):
    with file.open(newline='', encoding='utf-8') as f:
        return [{k: (float(v) if v else None) for k, v in r.items()} for r in csv.DictReader(f)]


def rosen(x, y):
    return 100 * (y - x * x) ** 2 + (1 - x) ** 2


def nice_step(span, target=7):
    raw = span / target
    for m in (1, 2, 5, 10, 20, 50):
        if raw <= m:
            return m
    return 100


def draw_contour(paths):
    W, H = 1600, 1800
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 350, 100, 1150, 1640
    xmin, xmax = -3.6, 2.5
    ymin, ymax = -.25, 11.5
    sx = lambda x: x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)
    sy = lambda y: y1 - (y - ymin) / (ymax - ymin) * (y1 - y0)
    put(im, [('n', 'Lintasan pada kontur logaritmik fungsi Rosenbrock (uji 1)')], (x0 + x1) // 2, 42, 26, bold=True)
    levels = [-13, -11, -9, -7, -5, -3, -1, 0, 1, 2, 3, 4]
    level_colors = ['#d7e8f5', '#bad8ed', '#9cc8e3', '#7cb7d9', '#62a4ca', '#4b91ba', '#4382a5',
                    '#4b788f', '#5a6d78', '#715f69', '#8b4e54', '#a43d42']
    nx, ny = 190, 300
    xs = [xmin + (xmax - xmin) * i / (nx - 1) for i in range(nx)]
    ys = [ymin + (ymax - ymin) * j / (ny - 1) for j in range(ny)]
    z = [[math.log10(max(rosen(x, y), 1e-14)) for x in xs] for y in ys]
    for level, color in zip(levels, level_colors):          # marching squares
        for j in range(ny - 1):
            for i in range(nx - 1):
                c = [(xs[i], ys[j], z[j][i]), (xs[i + 1], ys[j], z[j][i + 1]),
                     (xs[i + 1], ys[j + 1], z[j + 1][i + 1]), (xs[i], ys[j + 1], z[j + 1][i])]
                cross = []
                for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
                    xA, yA, vA = c[a]
                    xB, yB, vB = c[b]
                    if (vA < level <= vB) or (vB < level <= vA):
                        q = (level - vA) / (vB - vA)
                        cross.append((xA + q * (xB - xA), yA + q * (yB - yA)))
                for k in range(0, len(cross) - 1, 2):
                    d.line((sx(cross[k][0]), sy(cross[k][1]), sx(cross[k + 1][0]), sy(cross[k + 1][1])),
                           fill=color, width=1)
    for k in range(7):                                       # sumbu dan tick
        x = x0 + (x1 - x0) * k / 6
        v = xmin + (xmax - xmin) * k / 6
        d.line((x, y0, x, y1), fill='#e5e5e5', width=1)
        d.text((x, y1 + 10), f'{v:.1f}'.replace('.', ','), font=font(15), fill='#333', anchor='mt')
        y = y0 + (y1 - y0) * k / 6
        v = ymax - (ymax - ymin) * k / 6
        d.line((x0, y, x1, y), fill='#e5e5e5', width=1)
        d.text((x0 - 12, y), f'{v:.1f}'.replace('.', ','), font=font(15), fill='#333', anchor='rm')
    d.line((x0, y1, x1, y1), fill='#222', width=2)
    d.line((x0, y0, x0, y1), fill='#222', width=2)
    put(im, [('n', 'x')], (x0 + x1) // 2, 1688, 20)
    put(im, [('n', 'y')], 285, (y0 + y1) // 2, 20, rotate=90)

    for name, rows in paths.items():                         # lintasan
        pts = [(sx(r['x']), sy(r['y'])) for r in rows]
        d.line(pts, fill=COLORS[name], width=4)
    # titik awal: lingkaran bersarang (PR+ besar, BFGS kecil)
    for name, r in zip(paths, (11, 6)):
        x, y = sx(paths[name][0]['x']), sy(paths[name][0]['y'])
        d.ellipse((x - r, y - r, x + r, y + r), fill=COLORS[name], outline='white', width=2)
    # titik akhir: persegi kosong bersarang, supaya tidak tertutup penanda minimum
    for name, h in zip(paths, (17, 11)):
        x, y = sx(paths[name][-1]['x']), sy(paths[name][-1]['y'])
        d.rectangle((x - h, y - h, x + h, y + h), outline=COLORS[name], width=4)
    x, y = sx(1), sy(1)                                      # minimum paling atas
    d.polygon([(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)], fill='#111', outline='white')
    d.text((x + 24, y - 30), 'Minimum (1, 1)', font=font(16, True), fill='#111')

    ly0 = 1715                                               # legenda
    for k, name in enumerate(paths):
        lx, ly = 760, ly0 + k * 30
        d.line((lx, ly, lx + 44, ly), fill=COLORS[name], width=5)
        d.text((lx + 58, ly - 11), f'{name}: {len(paths[name]) - 1} iterasi', font=font(17), fill='#222')
    d.ellipse((350, ly0 - 8, 366, ly0 + 8), fill='#555')
    d.text((375, ly0 - 9), 'Awal', font=font(16), fill='#333')
    d.rectangle((455, ly0 - 8, 471, ly0 + 8), outline='#555', width=3)
    d.text((480, ly0 - 9), 'Akhir', font=font(16), fill='#333')
    d.polygon([(572, ly0), (580, ly0 - 8), (588, ly0), (580, ly0 + 8)], fill='#111')
    d.text((597, ly0 - 9), 'Minimum', font=font(16), fill='#333')
    put(im, [('n', 'Kontur log'), ('s', '10'), ('n', '(f), level = -13, -11, -9, -7, -5, -3, -1, 0, 1, 2, 3, 4')],
        350, 1772, 15, fill='#333', anchor='lm')
    path = OUT / 'lintasan_kontur_log.png'
    im.save(path)
    return path


def draw_grad(paths):
    W, H = 1500, 850
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 170, 95, 1430, 680
    logs = {n: [math.log10(max(r['grad_norm'], 1e-300)) for r in rows] for n, rows in paths.items()}
    allv = [v for vs in logs.values() for v in vs]
    ymin, ymax = math.floor(min(allv) - .4), math.ceil(max(allv) + .4)
    xmax = max(max(r['k'] for r in rows) for rows in paths.values())
    sx = lambda x: x0 + x / xmax * (x1 - x0)
    sy = lambda y: y1 - (y - ymin) / (ymax - ymin) * (y1 - y0)
    put(im, [('n', 'Norma gradien terhadap iterasi (uji 1)')], (x0 + x1) // 2, 38, 27, bold=True)
    step = nice_step(xmax, 8)
    for k in range(0, int(xmax) + 1, step):
        x = sx(k)
        d.line((x, y0, x, y1), fill='#e5e5e5', width=1)
        d.text((x, y1 + 10), f'{k}', font=font(15), fill='#333', anchor='mt')
    for v in range(ymin, ymax + 1):
        y = sy(v)
        d.line((x0, y, x1, y), fill='#dedede', width=1)
        d.text((x0 - 12, y), f'{v}', font=font(15), fill='#333', anchor='rm')
    # batas henti 1e-6
    y = sy(-6)
    for xx in range(int(x0), int(x1), 18):
        d.line((xx, y, xx + 9, y), fill='#777', width=2)
    put(im, [('n', 'batas henti 10'), ('p', '-6')], x0 + 430, y - 14, 16, fill='#555', anchor='lm')
    d.line((x0, y1, x1, y1), fill='#222', width=2)
    d.line((x0, y0, x0, y1), fill='#222', width=2)
    put(im, [('n', 'Iterasi k')], (x0 + x1) // 2, 745, 20)
    put(im, [('n', 'log'), ('s', '10'), ('n', ' ||'), ('nabla', ''), ('n', 'f(x'), ('s', 'k'), ('n', ')||'), ('s', '2')],
        62, (y0 + y1) // 2, 20, rotate=90)
    for i, (name, rows) in enumerate(paths.items()):
        pts = [(sx(r['k']), sy(v)) for r, v in zip(rows, logs[name])]
        d.line(pts, fill=COLORS[name], width=4)
        for n in (0, len(rows) - 1):
            x, y = pts[n]
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=COLORS[name], outline='white', width=2)
        lx = 330 + i * 560
        d.line((lx, 805, lx + 46, 805), fill=COLORS[name], width=5)
        d.text((lx + 58, 794), f'{name}: {len(rows) - 1} iterasi', font=font(18), fill='#222')
    path = OUT / 'norma_gradien_log.png'
    im.save(path)
    return path


def main():
    paths = {name: read_path(DATA / file) for name, file in FILES.items()}
    contour = draw_contour(paths)
    grad = draw_grad(paths)
    print('Dibuat:', contour.name, grad.name)


if __name__ == '__main__':
    main()