"""Синтетические вырезки номеров РК для дообучения fast-plate-ocr — основа обучающего набора.

Вырезка должна выглядеть так, как её получает OCR в сервисе (TASK.md, «Ограничения», п. 5): рамка
детектора на кадре, без полей и без выравнивания, ширина номера 50–110 px, дальше простое сжатие
до входа модели. Поэтому номер рисуется крупно, наклоняется в перспективе, вырезается рамкой «как у
детектора» — тугой, со сдвигом, иногда с отрезанным флагом или регионом — и только потом сжимается
и портится: серая гамма, низкий контраст, смаз, шум, артефакты сжатия, грязь и снег.

Что взято с вырезок камеры 23: буквы серии мельче цифр (на этом модель и путает B→8, J→3, D→0),
наклон 10–15°, серая мутная картинка из видеопотока. Символы — равномерно, а не из справочника:
иначе модель заучит 35 номеров вместо букв.

    python tools/gen_synth.py --out synth --n 100000 [--sheet 48] [--font путь.ttf ...]

На выходе synth/images/*.png, synth/train.csv и synth/val.csv (image_path, plate_text — пути от
каталога CSV, как читает fast-plate-ocr) и с --sheet лист synth/sheet.jpg — сравнить глазами с
листом настоящих вырезок от cut_crops.py.
"""
import argparse
import csv
import math
import os
import random
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
REGIONS = range(1, 21)  # коды регионов РК 01–20 (TASK.md, «Синтетика»)

PLATE_W, PLATE_H = 520, 112  # мм, номер РК типа 1
# 1,25 px/мм — номер 650 px, впятеро крупнее самой широкой вырезки (110 px): при сжатии штрихи
# усредняются, как на матрице камеры. Крупнее — только медленнее, на вырезке разницы нет.
PX_MM = 1.25

# Шрифт номера РК в системе не лежит, поэтому берутся близкие узкие гротески, что есть на маке и
# на Windows. Разные шрифты на разных номерах — тоже аугментация: модель не должна держаться за
# один рисунок букв. Свой шрифт — через --font.
#
# Вес — во сколько раз чаще шрифт выпадает. Близкие к номеру (DIN, узкий Arial) — 2. Остальные (вес 1)
# добавлены 06.12 после run1: на камере модель путала J→U/S и D→O, а на синтетике J не путала вовсе —
# рисунок J и D в двух-трёх шрифтах не тот, что на номере. Разнообразие рисунков учит форме буквы.
FONT_CANDIDATES = [
    ("/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf", 2),
    ("/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf", 2),
    ("/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf", 2),
    ("C:/Windows/Fonts/bahnschrift.ttf", 2),  # DIN 1451, есть в Windows 10+
    ("C:/Windows/Fonts/ARIALNB.TTF", 2),
    ("C:/Windows/Fonts/arialbd.ttf", 2),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", 2),
    ("C:/Windows/Fonts/ARIALN.TTF", 1),
    ("C:/Windows/Fonts/GOTHICB.TTF", 1),  # Century Gothic
    ("C:/Windows/Fonts/framd.ttf", 1),  # Franklin Gothic Medium
    ("C:/Windows/Fonts/segoeuib.ttf", 1),
    ("C:/Windows/Fonts/tahomabd.ttf", 1),
    ("C:/Windows/Fonts/calibrib.ttf", 1),
    ("C:/Windows/Fonts/verdanab.ttf", 1),
    ("C:/Windows/Fonts/trebucbd.ttf", 1),
    ("C:/Windows/Fonts/impact.ttf", 1),
    ("/System/Library/Fonts/Supplemental/Tahoma Bold.ttf", 1),
    ("/System/Library/Fonts/Supplemental/Verdana Bold.ttf", 1),
    ("/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf", 1),
    ("/System/Library/Fonts/Supplemental/Impact.ttf", 1),
]

_fonts: list[str] = []
_glyphs: dict = {}


def mm(v):
    return int(round(v * PX_MM))


def load_font(path):
    font = ImageFont.truetype(path, 200)
    # Bahnschrift — вариативный шрифт: по умолчанию тонкий и широкий, номеру нужен жирный узкий.
    try:
        names = [n.decode() if isinstance(n, bytes) else n for n in font.get_variation_names()]
        bold = [n for n in names if "Bold" in n and "Condensed" in n] or [n for n in names if "Bold" in n]
        if bold:
            font.set_variation_by_name(bold[0])
    except OSError:
        pass  # обычный, не вариативный шрифт
    return font


def glyph(font_path, ch):
    """Маска символа без полей (0..255): размер задаёт раскладка, а не кегль шрифта."""
    key = (font_path, ch)
    if key not in _glyphs:
        img = Image.new("L", (400, 400), 0)
        ImageDraw.Draw(img).text((100, 60), ch, font=load_font(font_path), fill=255)
        a = np.array(img)
        ys, xs = np.nonzero(a > 40)
        _glyphs[key] = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return _glyphs[key]


def paste(ink, g, x, y, w, h):
    w, h = max(1, int(round(w))), max(1, int(round(h)))
    x, y = int(round(x)), int(round(y))
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    H, W = ink.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 > x0 and y1 > y0:
        np.maximum(ink[y0:y1, x0:x1], g[y0 - y:y1 - y, x0 - x:x1 - x], out=ink[y0:y1, x0:x1])


def lay_out(ink, font, chars, heights, x_from, x_to, bottom, rng, condense, gap):
    """Символы в строку по общему низу; не влезли — сужаются, лишнее место — поровну по краям."""
    sizes = []
    for ch, h in zip(chars, heights):
        g = glyph(font, ch)
        sizes.append((g, g.shape[1] / g.shape[0] * h * condense, h))
    total = sum(w for _, w, _ in sizes) + sum(gap)
    k = min(1.0, (x_to - x_from) / total)
    x = x_from + ((x_to - x_from) - total * k) * rng.uniform(0.3, 0.7)
    for (g, w, h), (b, gp) in zip(sizes, zip(bottom, gap + [0])):
        paste(ink, g, x, b - h, w * k, h)
        x += (w + gp) * k


def plate_text(rng):
    # Физлица `000 AAA 00`, юрлица `000 AA 00` (TASK.md). Доля юрлиц на заводе — по грузовикам перевозчиков.
    n_letters = 3 if rng.random() < 0.6 else 2
    num = "".join(rng.choice(DIGITS) for _ in range(3))
    ser = "".join(rng.choice(LETTERS) for _ in range(n_letters))
    return num, ser, f"{rng.choice(REGIONS):02d}"


def render_plate(rng, nrng, font, num, ser, region):
    W, H = mm(PLATE_W), mm(PLATE_H)
    ink = np.zeros((H, W), np.uint8)
    t = mm(rng.uniform(1.5, 3.0))
    cv2.rectangle(ink, (t, t), (W - t, H - t), 255, t)  # окантовка

    # Флаг и KZ слева. Модели они не нужны, но на вырезке есть — пусть учится их не читать.
    fx0, fy0 = mm(rng.uniform(7, 10)), mm(rng.uniform(14, 22))
    fx1, fy1 = fx0 + mm(36), fy0 + mm(22)
    kz_h = mm(rng.uniform(14, 18))
    lay_out(ink, font, "KZ", [kz_h] * 2, fx0, fx1, [fy1 + mm(6) + kz_h] * 2, rng, 1.0, [mm(2)])

    # Номер и серия. Буквы мельче цифр — так на номерах камеры 23; вертикально между «по общему
    # низу» и «по центру», потому что на фото видно и то и другое, а точный стандарт под рукой нет.
    # Цифры почти во всю высоту номера и жирные — так на вырезках камеры 23.
    hd = mm(rng.uniform(64, 78))
    hl = hd * rng.uniform(0.70, 0.88)
    top = (H - hd) / 2 + mm(rng.uniform(-4, 4))
    base = top + hd
    lift = rng.uniform(0, 1) * (hd - hl) / 2
    condense = rng.uniform(0.85, 1.15)
    sep_x = mm(rng.uniform(424, 434))
    chars = num + ser
    heights = [hd] * 3 + [hl] * len(ser)
    bottoms = [base] * 3 + [base - lift] * len(ser)
    gaps = [hd * 0.1] * 2 + [hd * rng.uniform(0.25, 0.6)] + [hl * 0.1] * (len(ser) - 1)
    lay_out(ink, font, chars, heights, fx1 + mm(rng.uniform(4, 10)), sep_x - mm(4), bottoms, rng, condense, gaps)

    # Разделитель и код региона справа.
    cv2.line(ink, (sep_x, t), (sep_x, H - t), 255, mm(rng.uniform(1.5, 2.5)))
    hr = hd * rng.uniform(0.8, 1.0)
    rb = (H + hr) / 2 + mm(rng.uniform(-3, 3))
    lay_out(ink, font, region, [hr] * 2, sep_x + mm(4), W - mm(6), [rb] * 2, rng, condense, [hr * 0.1])

    if rng.random() < 0.6:  # штамповка на номере толще, чем штрих узкого шрифта
        n = mm(rng.uniform(1, 3))
        ink = cv2.dilate(ink, np.ones((n, n), np.uint8))

    paper = rng.uniform(200, 250)
    plate = np.full((H, W, 3), paper, np.float32)
    plate[fy0:fy1, fx0:fx1] = (0, 175, 202)  # флаг РК, голубой
    cv2.circle(plate, ((fx0 + fx1) // 2, (fy0 + fy1) // 2), mm(6), (255, 197, 12), -1)  # солнце
    a = ink.astype(np.float32)[..., None] / 255
    plate = plate * (1 - a) + rng.uniform(10, 50) * a

    # Неровное освещение и грязь — плавное пятно по всему номеру, символы оно тоже задевает.
    shade = cv2.resize(nrng.uniform(0.7, 1.0, (3, 6)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    plate *= shade[..., None]
    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 6)):  # брызги грязи
            m = np.zeros((H, W), np.float32)
            cv2.ellipse(m, (rng.randrange(W), rng.randrange(H)), (mm(rng.uniform(5, 40)), mm(rng.uniform(3, 20))),
                        rng.uniform(0, 180), 0, 360, 1, -1)
            m = cv2.GaussianBlur(m, (0, 0), mm(3))[..., None] * rng.uniform(0.2, 0.6)
            plate = plate * (1 - m) + np.array((90, 80, 70), np.float32) * m
    if rng.random() < 0.15:
        for _ in range(rng.randint(3, 25)):  # налипший снег
            m = np.zeros((H, W), np.float32)
            cv2.circle(m, (rng.randrange(W), rng.randrange(H)), mm(rng.uniform(1.5, 8)), 1, -1)
            m = cv2.GaussianBlur(m, (0, 0), mm(1.5))[..., None] * rng.uniform(0.5, 0.95)
            plate = plate * (1 - m) + 235 * m
    return plate


def scene(rng, nrng, plate):
    """Номер на фоне машины, повёрнутый в перспективе; возвращает кадр и углы номера на нём."""
    H, W = plate.shape[:2]
    mx, my = W // 2, H * 2
    CW, CH = W + 2 * mx, H + 2 * my
    g = rng.uniform(25, 130)
    bg = cv2.resize(nrng.uniform(g * 0.6, g * 1.3, (6, 8)).astype(np.float32), (CW, CH), interpolation=cv2.INTER_CUBIC)
    canvas = np.repeat(bg[..., None], 3, 2)
    canvas[my:my + H, mx:mx + W] = plate
    if rng.random() < 0.3:  # тень бампера над номером
        y = my - mm(rng.uniform(5, 30))
        canvas[max(y - mm(25), 0):y] *= rng.uniform(0.3, 0.7)

    src = np.float32([[mx, my], [mx + W, my], [mx + W, my + H], [mx, my + H]])
    # Камера 23 видит номер повёрнутым на 10–15° по часовой; часть проездов — ровнее или в другую сторону.
    ang = math.radians(rng.uniform(6, 20) if rng.random() < 0.75 else rng.uniform(-8, 8))
    c, s = math.cos(ang), math.sin(ang)
    ctr = np.float32([CW / 2, CH / 2])
    dst = (src - ctr) @ np.float32([[c, s], [-s, c]]) + ctr
    # Перспектива: дальний край ниже ростом, углы чуть гуляют.
    side = rng.choice([0, 1])
    far = rng.uniform(0.0, 0.15) * H
    for i in ((0, 3) if side == 0 else (1, 2)):
        dst[i, 1] += far / 2 if i in (0, 1) else -far / 2
    dst += nrng.uniform(-0.04, 0.04, dst.shape).astype(np.float32) * np.float32([W * 0.3, H])
    M = cv2.getPerspectiveTransform(src, dst)
    frame = cv2.warpPerspective(canvas, M, (CW, CH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return frame, dst


def detector_crop(rng, frame, corners):
    """Рамка «как у детектора»: прямоугольник по углам номера, тугой, со сдвигом сторон."""
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    w, h = x1 - x0, y1 - y0
    l, r = rng.uniform(-0.03, 0.06) * w, rng.uniform(-0.03, 0.06) * w
    t, b = rng.uniform(-0.05, 0.12) * h, rng.uniform(-0.05, 0.12) * h
    if rng.random() < 0.15:  # детектор срезал флаг или регион
        if rng.random() < 0.5:
            l = -rng.uniform(0.04, 0.10) * w
        else:
            r = -rng.uniform(0.03, 0.08) * w
    X0, Y0 = int(max(x0 - l, 0)), int(max(y0 - t, 0))
    X1, Y1 = int(min(x1 + r, frame.shape[1])), int(min(y1 + b, frame.shape[0]))
    return frame[Y0:Y1, X0:X1], w


# Ширина номера до сжатия во вход модели; real_to_camera.py --width меняет её для проверки узких рамок.
WIDTH = (50, 110)


def degrade(rng, nrng, crop, plate_w):
    # Ширина номера 50–110 px до сжатия во вход модели — диапазон рамок, что идут в решение сервиса.
    k = rng.uniform(*WIDTH) / plate_w
    img = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = img.mean(2, keepdims=True)
    q = rng.uniform(0.4, 1.0)
    img = img * (1 - q) + gray * q  # камера даёт почти серую картинку
    img += nrng.uniform(-8, 8, 3).astype(np.float32)  # лёгкий цветовой сдвиг
    mean = img.mean()
    # Низкий контраст, но читаемый: задача — верно читать то, что читается глазами (TASK.md, п. 6);
    # метка на нечитаемой картинке учит модель угадывать и портит её вероятности, на которых стоит rule.py.
    img = mean + (img - mean) * rng.uniform(0.55, 1.0) + rng.uniform(-30, 20)
    if rng.random() < 0.4:
        n = rng.randint(2, 3)
        kern = np.zeros((n, n), np.float32)
        kern[n // 2] = 1
        kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), rng.uniform(0, 180), 1), (n, n))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))  # смаз движения
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.7))
    img += nrng.normal(0, rng.uniform(1, 6), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Кадр пришёл из видеопотока: блочные артефакты сжатия, которых в чистом рендере нет.
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 80)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make(args):
    i, seed, out = args
    rng = random.Random(seed * 1_000_003 + i)
    nrng = np.random.default_rng(seed * 1_000_003 + i)
    num, ser, region = plate_text(rng)
    plate = render_plate(rng, nrng, rng.choice(_fonts), num, ser, region)
    frame, corners = scene(rng, nrng, plate)
    crop, w = detector_crop(rng, frame, corners)
    img = degrade(rng, nrng, crop, w)
    name = f"images/{i:07d}.png"
    # Рендер в RGB, OpenCV пишет BGR. fast-plate-ocr читает файл как BGR и переводит в RGB — как сервис.
    cv2.imwrite(os.path.join(out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return name, num + ser + region


def init(fonts):
    _fonts[:] = fonts


def sheet(out, rows, n, cols=6):
    tiles = []
    for name, text in rows[:n]:
        img = cv2.imread(os.path.join(out, name))
        k = 140 / img.shape[1]  # крупно, как на листе cut_crops: пиксели видно, а не догадываешься
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        tile = np.full((max(img.shape[0], 70) + 26, 300, 3), 255, np.uint8)
        tile[:img.shape[0], :img.shape[1]] = img
        cv2.putText(tile, text, (2, tile.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(out, "sheet.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="synth")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--val", type=float, default=0.05, help="доля проверочной части")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--font", action="append", help="свой шрифт .ttf/.otf; можно несколько")
    ap.add_argument("--sheet", type=int, default=0, help="лист из N первых вырезок для проверки глазами")
    a = ap.parse_args()

    weighted = [(f, 1) for f in a.font] if a.font else FONT_CANDIDATES
    weighted = [(f, w) for f, w in weighted if os.path.exists(f)]
    fonts = [f for f, w in weighted for _ in range(w)]  # повтор в списке = вес для rng.choice
    if not fonts:
        sys.exit("Нет ни одного шрифта: укажите --font путь.ttf")
    print("шрифты (вес):", *(f"{f} ({w})" for f, w in weighted), sep="\n  ")
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)

    jobs = [(i, a.seed, a.out) for i in range(a.n)]
    with Pool(a.workers, initializer=init, initargs=(fonts,)) as pool:
        rows = pool.map(make, jobs, chunksize=64)

    # Номера случайные и почти не повторяются, так что делить можно по порядку — утечки нет.
    n_val = int(len(rows) * a.val)
    for split, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        with open(os.path.join(a.out, f"{split}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "plate_text"])
            w.writerows(part)
    print(f"{a.out}: обучение {len(rows) - n_val}, проверка {n_val}")
    if a.sheet:
        sheet(a.out, rows, a.sheet)


if __name__ == "__main__":
    main()
