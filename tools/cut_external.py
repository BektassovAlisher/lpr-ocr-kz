"""Вырезки номеров из внешних фото (Mendeley и т.п.) тем же детектором, что у сервиса.

Вырезка — как в сервисе и в cut_crops.py: рамка детектора `yolo-v9-t-640-license-plate-end2end`
на фото полного разрешения, без полей и без поворота, PNG. Метки ставятся глазами по листам:
plate_text в labels.csv пустой, на плитке листа — номер строки.

    python tools/cut_external.py ext/mendeley/data/training/KZ ext/mendeley/data/validation/KZ \
        --out ext/mendeley_kz --sheet

Детектор — пакет open-image-models (отдельный venv `.venv-det`, CLAUDE.md), не окружение обучения.
"""

import argparse
import csv
import glob
import os
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
from open_image_models import LicensePlateDetector  # noqa: E402

FIELDS = ["row", "image_path", "plate_text", "split", "source", "width", "conf"]


def imread(path):
    # cv2.imread не открывает пути с не-ASCII на Windows.
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def sheets(rows, out, per_page=40, cols=5, tile_w=360, tile_h=130):
    for p in range(0, len(rows), per_page):
        page = rows[p:p + per_page]
        nrows = (len(page) + cols - 1) // cols
        sheet = np.full((nrows * tile_h, cols * tile_w, 3), 255, np.uint8)
        for i, r in enumerate(page):
            x, y = (i % cols) * tile_w, (i // cols) * tile_h
            crop = cv2.imread(os.path.join(out, r["image_path"]))
            h, w = crop.shape[:2]
            s = min((tile_w - 10) / w, (tile_h - 35) / h)
            crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            sheet[y + 5:y + 5 + crop.shape[0], x + 5:x + 5 + crop.shape[1]] = crop
            cv2.putText(sheet, f"{r['row']}  w{r['width']}", (x + 5, y + tile_h - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, f"sheet_{p // per_page + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=None, help="порог детектора (по умолчанию — как у модели)")
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()

    det = LicensePlateDetector(detection_model="yolo-v9-t-640-license-plate-end2end", conf_thresh=a.conf)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    rows = []
    n_img = n_none = 0
    for d in a.dirs:
        split = "val" if "validation" in d.replace("\\", "/").split("/") else "train"
        for path in sorted(glob.glob(os.path.join(d, "*"))):
            img = imread(path)
            if img is None:
                continue
            n_img += 1
            dets = det.predict(img)
            if not dets:
                n_none += 1
            for k, dres in enumerate(dets):
                b = dres.bounding_box
                crop = img[max(b.y1, 0):b.y2, max(b.x1, 0):b.x2]
                if crop.size == 0:
                    continue
                row = len(rows) + 1
                name = f"{row:04d}.png"
                cv2.imwrite(os.path.join(a.out, "images", name), crop)
                rows.append({"row": row, "image_path": f"images/{name}", "plate_text": "", "split": split,
                             "source": os.path.relpath(path).replace("\\", "/"), "width": b.x2 - b.x1,
                             "conf": round(float(dres.confidence), 3)})
    with open(os.path.join(a.out, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"фото {n_img}, без номера {n_none}, вырезок {len(rows)} → {a.out}/labels.csv")
    if a.sheet:
        sheets(rows, a.out)


if __name__ == "__main__":
    main()
