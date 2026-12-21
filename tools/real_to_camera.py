"""Настоящие номера РК (выровненные вырезки Nomeroff Net) → вырезки «как с камеры 23».

Вырезки Nomeroff — ровные, крупные (~250 px) и чистые, а сервис получает тугую рамку детектора
на повёрнутом номере шириной 50–110 px, серую и мутную. Учить на них как есть — учить не той картинке.
Поэтому каждый номер идёт через тот же путь, что синтетика в gen_synth.py: перспектива и поворот
(scene), рамка «как у детектора» (detector_crop), сжатие и порча (degrade). Шрифт и печать — настоящие.

    python tools/real_to_camera.py ext/nomeroff/autoriaNumberplateOcrKz-2022-11-29 --out real_kz --copies 4

Берутся только форматы РК `000AAA00` и `000AA00` (TASK.md). Номера, что есть в train Nomeroff, из val
выкидываются: делим по номерам, а не по картинкам. На выходе real_kz/images, train.csv, val.csv, sheet.jpg.
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_synth  # noqa: E402
from gen_synth import PLATE_H, PLATE_W, degrade, detector_crop, mm, scene, sheet  # noqa: E402

FORMAT = re.compile(r"^\d{3}[A-Z]{2,3}\d{2}$")


def load(split_dir):
    """[(путь к картинке, номер)] для форматов РК из папки train/val/test Nomeroff."""
    out = []
    for ann in glob.glob(os.path.join(split_dir, "ann", "*.json")):
        j = json.load(open(ann, encoding="utf-8"))
        text = (j.get("description") or "").strip().upper()
        if not FORMAT.match(text):
            continue
        stem = os.path.basename(ann)[: -len(".json")]
        img = os.path.join(split_dir, "img", stem if os.path.splitext(stem)[1] else stem + ".png")
        if not os.path.exists(img):
            cands = glob.glob(os.path.join(split_dir, "img", os.path.splitext(stem)[0] + ".*"))
            if not cands:
                continue
            img = cands[0]
        out.append((img, text))
    return out


def set_width(width):
    gen_synth.WIDTH = tuple(width)  # в каждом процессе пула: модуль у них свой


def make(args):
    k, (path, text), copy, seed, out = args
    rng = random.Random(seed * 1_000_003 + k * 31 + copy)
    nrng = np.random.default_rng(seed * 1_000_003 + k * 31 + copy)
    src = cv2.imread(path)
    if src is None:
        return None
    W, H = mm(PLATE_W), mm(PLATE_H)
    plate = cv2.cvtColor(cv2.resize(src, (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB).astype(np.float32)
    # Неровное освещение — как в render_plate; грязь и снег не добавляем: настоящие номера уже не стерильны.
    shade = cv2.resize(nrng.uniform(0.7, 1.0, (3, 6)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    plate *= shade[..., None]
    frame, corners = scene(rng, nrng, plate)
    crop, w = detector_crop(rng, frame, corners)
    img = degrade(rng, nrng, crop, w)
    name = f"images/{k:05d}_{copy}.png"
    cv2.imwrite(os.path.join(out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return name, text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="папка набора Nomeroff с train/ val/ test/")
    ap.add_argument("--out", default="real_kz")
    ap.add_argument("--copies", type=int, default=4, help="вариантов на номер в обучении (в проверке — 1)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--sheet", type=int, default=48)
    ap.add_argument("--val-only", type=int, default=0, metavar="N",
                    help="только проверка, по N рамок на номер со столбцом pass — проезды для impostor_test.py")
    ap.add_argument("--width", type=float, nargs=2, default=gen_synth.WIDTH, metavar=("MIN", "MAX"),
                    help="ширина номера, px (по умолчанию 50 110 — как в обучении); узкие — проверить порог MIN_W")
    a = ap.parse_args()

    train = load(os.path.join(a.root, "train"))
    seen = {t for _, t in train}
    val = [x for s in ("val", "test") for x in load(os.path.join(a.root, s)) if x[1] not in seen]
    print(f"номеров РК: обучение {len(train)}, проверка {len(val)} (без номеров из обучения)")
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)

    if a.val_only:
        # Сид другой, чем у основного прогона: рамки не повторяют real_kz/val.
        jobs = [(len(train) + k, x, c, a.seed + 1000, a.out) for k, x in enumerate(val) for c in range(a.val_only)]
        with Pool(a.workers, initializer=set_width, initargs=(a.width,)) as pool:
            rows = pool.map(make, jobs, chunksize=32)
        with open(os.path.join(a.out, "val.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "plate_text", "pass"])
            w.writerows((n, t, f"p{j[0]}") for j, r in zip(jobs, rows) if r for n, t in [r])
        print(f"{a.out}: проездов {len(val)} по {a.val_only} рамки")
        return

    jobs = [(k, x, c, a.seed, a.out) for k, x in enumerate(train) for c in range(a.copies)]
    jobs += [(len(train) + k, x, 0, a.seed, a.out) for k, x in enumerate(val)]
    with Pool(a.workers, initializer=set_width, initargs=(a.width,)) as pool:
        rows = pool.map(make, jobs, chunksize=32)
    n_tr = len(train) * a.copies
    parts = {"train": [r for r in rows[:n_tr] if r], "val": [r for r in rows[n_tr:] if r]}
    for split, part in parts.items():
        with open(os.path.join(a.out, f"{split}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "plate_text"])
            w.writerows(part)
    print(f"{a.out}: обучение {len(parts['train'])}, проверка {len(parts['val'])}")
    if a.sheet:
        sheet(a.out, parts["train"], a.sheet)


if __name__ == "__main__":
    main()
