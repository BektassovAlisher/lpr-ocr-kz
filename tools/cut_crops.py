"""Вырезки номеров из кадров, которые хранит сервис распознавания (kept/<день>/), — набор для OCR.

Вырезка — ровно та, что получает OCR в сервисе: рамка детектора на кадре полного разрешения,
без полей и без поворота (lpr/src/lpr/recognize.py, Recognizer.read). Модель, обученная на
вырезках с полями или выровненных руками, в работе видела бы другую картинку. Вырезки пишутся
в PNG: повторное JPEG-сжатие добавило бы артефактов, которых в работе нет.

Метку номер получает сам только в принятом проезде (ACCEPTED: номер из справочника с отрывом
в сотни). Но в одном проезде может проехать и вторая машина, поэтому рамка с меткой, которая
плохо сходится с номером проезда (разрыв ниже CHECK_GAP) или слишком мелкая, помечается
check=1: её смотрят глазами. Рамки остальных проездов идут без метки, с подсказками reading
(что прочитала модель) и candidate (ближайший номер справочника). Рамки стоящих машин (still)
не режутся: это одна и та же машина в каждом проезде.

    python cut_crops.py kept/2026-12-05 kept/2026-12-06 --out crops [--sheet]

На выходе crops/images/*.png, crops/labels.csv и с --sheet листы crops/sheet_*.jpg для
проверки глазами: на плитке номер строки labels.csv и метка (или «?» и чтение модели).
Для fast-plate-ocr из labels.csv берутся столбцы image_path и plate_text строк с меткой.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

# Копия norm() из lpr/src/lpr/rule.py: скрипт работает и без репозитория.
LOOKALIKE = str.maketrans("АВЕКМНОРСТХУ", "ABEKMHOPCTXY")
MIN_W = 50  # lpr/src/lpr/recognize.py: рамки уже идут в решение сервиса
# На верных рамках 17.11 разрыв с номером проезда не опускался ниже −17 (рамки от 50 px).
CHECK_GAP = -25.0
FIELDS = ["row", "image_path", "plate_text", "label_source", "check", "day", "pass", "camera", "status", "width",
          "used", "box_gap", "reading", "candidate", "frame_file"]


def norm(s):
    return re.sub(r"[\s_\-]", "", (s or "").upper().translate(LOOKALIKE))


def cut(days, out):
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rows = []
    for day_dir in days:
        day = os.path.basename(os.path.normpath(day_dir))
        for path in sorted(glob.glob(os.path.join(day_dir, "*.json"))):
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
            if "frames" not in doc:
                continue
            accepted = doc.get("status") == "ACCEPTED" and doc.get("plateText")
            label = norm(doc["plateText"]) if accepted else ""
            candidate = norm(doc.get("candidatePlate"))
            for fi, fr in enumerate(doc["frames"], 1):
                if not fr["boxes"]:
                    continue
                img = cv2.imread(os.path.join(day_dir, fr["file"]))
                if img is None:
                    print(f"не читается {day}/{fr['file']} — пропущен", file=sys.stderr)
                    continue
                for bi, b in enumerate(fr["boxes"], 1):
                    crop = img[max(b["y1"], 0):b["y2"], max(b["x1"], 0):b["x2"]]
                    if crop.size == 0:
                        continue
                    name = f"{day}_{doc['tag']}_{fi:03d}_{bi}.png"
                    cv2.imwrite(os.path.join(out, "images", name), crop)
                    gap = b.get("gap")
                    check = bool(label) and (b["width"] < MIN_W or gap is None or gap < CHECK_GAP)
                    rows.append({
                        "image_path": f"images/{name}", "plate_text": label,
                        "label_source": "auto" if label else "", "check": int(check), "day": day,
                        "pass": f"{day}/{doc['tag']}", "camera": doc.get("camera", ""), "status": doc.get("status"),
                        "width": b["width"], "used": int(b["used"]), "box_gap": "" if gap is None else gap,
                        "reading": b["free"], "candidate": candidate, "frame_file": fr["file"],
                    })
    for i, r in enumerate(rows, 2):  # номер строки в labels.csv, как в редакторе: 1 — заголовок
        r["row"] = i
    with open(os.path.join(out, "labels.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def sheets(rows, out, per_page=48, cols=6, tile_w=300, tile_h=110):
    """Листы для проверки глазами: вырезка, увеличенная до высоты 70 px, под ней строка и метка."""
    pages = [rows[i:i + per_page] for i in range(0, len(rows), per_page)]
    for n, page in enumerate(pages, 1):
        lines = (len(page) + cols - 1) // cols
        sheet = np.full((lines * tile_h, cols * tile_w, 3), 255, np.uint8)
        for k, r in enumerate(page):
            crop = cv2.imread(os.path.join(out, r["image_path"]))
            h, w = crop.shape[:2]
            s = min(70 / h, (tile_w - 10) / w)
            crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_NEAREST)
            y, x = (k // cols) * tile_h, (k % cols) * tile_w
            sheet[y + 5:y + 5 + crop.shape[0], x + 5:x + 5 + crop.shape[1]] = crop
            if r["plate_text"]:
                text, color = f"{r['row']}: {r['plate_text']}", ((0, 0, 200) if r["check"] else (0, 120, 0))
            else:
                text, color = f"{r['row']}: ? {r['reading']}", (90, 90, 90)
            cv2.putText(sheet, text, (x + 5, y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            cv2.putText(sheet, f"{r['width']:.0f}px", (x + tile_w - 60, y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (120, 120, 120), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, f"sheet_{n:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return len(pages)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("days", nargs="+", help="папки kept/<ГГГГ-ММ-ДД>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", action="store_true", help="листы для проверки глазами")
    args = ap.parse_args()
    rows = cut(args.days, args.out)
    labeled = [r for r in rows if r["plate_text"]]
    print(f"рамок {len(rows)}: с меткой {len(labeled)} (проверить глазами {sum(r['check'] for r in labeled)}), "
          f"без метки {len(rows) - len(labeled)}; проездов {len({r['pass'] for r in rows})}, "
          f"номеров с меткой {len({r['plate_text'] for r in labeled})}")
    if args.sheet and rows:
        print(f"листов: {sheets(rows, args.out)}")


if __name__ == "__main__":
    main()
