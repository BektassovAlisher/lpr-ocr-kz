"""Оценка OCR-моделей на размеченных вырезках номеров — приёмка дообученной модели.

    python eval_ocr.py crops/labels.csv --lpr-src <репозиторий>/lpr/src \\
        --model cct-s-v1-global-model --model run1/best.onnx:run1/plate_config.yaml [--fleet fleet.txt]

--model — имя модели из хаба fast-plate-ocr или пара «.onnx:plate_config.yaml»; можно несколько.

Считается то, от чего зависит решение сервиса (lpr/src/lpr/rule.py), а не только точность строки:
- чтение «как есть» (argmax по позициям) — верно ли целиком, по ширине рамки;
- разрыв: правдоподобие верного номера минус правдоподобие чтения «как есть». Сервис сравнивает
  его среднее по рамкам проезда с GAP (−15): у своей машины он должен быть около нуля;
- со справочником (--fleet) — решение по проезду, как decide_pass: сумма рамок от MIN_W, пороги
  MARGIN и GAP. Чужой номер (принят не тот) — провал приёмки при любой точности.

Запускать в окружении сервиса (lpr/requirements.txt или образ fida-piles-lpr-test): вероятности
зависят от версий onnxruntime, numpy и OpenCV, а модель обязана грузиться fast-plate-ocr 1.1.0.
"""
import argparse
import csv
import math
import os
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

BUCKETS = [(0, 50), (50, 64), (64, 80), (80, 10_000)]


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_model(spec):
    import onnxruntime as ort
    from fast_plate_ocr import LicensePlateRecognizer
    # Как в сервисе (lpr/src/lpr/recognize.py): CPU, один поток — время на вырезку сравнимо с сервером.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    kw = {"device": "cpu", "providers": ["CPUExecutionProvider"], "sess_options": opts}
    if spec.endswith(".yaml") and ":" in spec:
        onnx_path, cfg_path = spec.rsplit(":", 1)
        return os.path.basename(os.path.dirname(onnx_path)) or onnx_path, LicensePlateRecognizer(
            onnx_model_path=onnx_path, plate_config_path=cfg_path, **kw)
    return spec.replace("-global-model", ""), LicensePlateRecognizer(spec, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("labels", help="labels.csv из cut_crops.py (нужны image_path и plate_text)")
    ap.add_argument("--lpr-src", required=True, help="каталог lpr/src репозитория fida-piles")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--fleet", help="справочник: номер в строке; без него — только рамки")
    ap.add_argument("--all", action="store_true", help="брать и строки с check=1 (по умолчанию — только проверенные)")
    args = ap.parse_args()

    sys.path.insert(0, args.lpr_src)
    from lpr.recognize import MIN_W
    from lpr.rule import GAP, MARGIN, best_kz, char_probs, free_read, norm, score_string, verdict

    root = os.path.dirname(os.path.abspath(args.labels))
    with open(args.labels, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("plate_text")]
    if not args.all:
        rows = [r for r in rows if str(r.get("check", "0")) in ("", "0")]
    fleet = []
    if args.fleet:
        with open(args.fleet, encoding="utf-8") as f:
            fleet = [norm(x) for x in f if x.strip()]
    crops = []
    for r in rows:
        img = cv2.imread(os.path.join(root, r["image_path"]))
        if img is None:
            print(f"не читается {r['image_path']} — пропущен", file=sys.stderr)
            continue
        width = float(r["width"]) if r.get("width") else float(img.shape[1])
        crops.append((r, img, norm(r["plate_text"]), width, r.get("pass") or r["image_path"]))
    print(f"вырезок с меткой {len(crops)}, номеров {len({c[2] for c in crops})}, "
          f"проездов {len({c[4] for c in crops})}; справочник {len(fleet) or '—'}\n")

    for spec in args.model:
        name, rec = load_model(spec)
        al, pad = rec.config.alphabet, rec.config.pad_char
        stats = defaultdict(lambda: [0, 0, 0])  # корзина → [рамок, верно как есть, верно в формате KZ]
        gaps, cer, conf, per_pass, spent = [], [], Counter(), defaultdict(list), []
        for r, img, label, width, pas in crops:
            t0 = time.perf_counter()
            logp, _, _ = char_probs(rec, img)
            spent.append(time.perf_counter() - t0)
            free, fll = free_read(logp, al, pad)
            kz = best_kz(logp, al, pad)[1]
            b = next(k for k in BUCKETS if k[0] <= width < k[1])
            s = stats[b]
            s[0] += 1
            s[1] += free == label
            s[2] += kz == label
            if width >= MIN_W:
                t = score_string(logp, al, pad, label)
                gaps.append(t - fll if math.isfinite(t) else -math.inf)
                cer.append(levenshtein(free, label) / len(label))
                if len(free) == len(label):
                    conf.update((a, c) for a, c in zip(label, free) if a != c)
                per_pass[pas].append((label, logp, fll))
        print(f"=== {name}: слотов {rec.config.max_plate_slots}, вход {rec.config.img_width}x{rec.config.img_height}, "
              f"{1000 * np.median(spent[1:] or spent):.1f} мс на вырезку (CPU, 1 поток)")
        for b in BUCKETS:
            n, ok, ok_kz = stats[b]
            if n:
                hi = "" if b[1] > 9999 else f"{b[1]}"
                print(f"   рамки {b[0]:>2}–{hi:<3} px: {n:4d}, как есть верно {ok / n:6.1%}, в формате KZ {ok_kz / n:6.1%}")
        if gaps:
            g = np.array(gaps)
            fin = g[np.isfinite(g)]
            print(f"   рамки от {MIN_W} px: ошибок на символ {np.mean(cer):.1%}; разрыв верного номера: медиана "
                  f"{np.median(fin):.1f}, 10-й перцентиль {np.percentile(fin, 10):.1f}, худший {fin.min():.1f}"
                  + (f", не помещается в слоты {len(g) - len(fin)}" if len(fin) < len(g) else ""))
            if conf:
                print("   путаница (верный→прочитан):", ", ".join(f"{a}→{c}×{k}" for (a, c), k in conf.most_common(10)))
        if fleet:
            right = wrong = missed = foreign_ok = foreign = 0
            for pas, items in per_pass.items():
                label = Counter(x[0] for x in items).most_common(1)[0][0]
                logp = sum(x[1] for x in items)
                fsum = sum(x[2] for x in items)
                scores = {p: score_string(logp, al, pad, p) for p in fleet}
                got, p1, _, margin, gap = verdict(scores, fsum, fleet, len(items))
                if label in fleet:
                    right += got == label
                    wrong += got is not None and got != label
                    missed += got is None
                    if got != label:
                        print(f"   {pas}: {label} — {'ЧУЖОЙ ' + got if got else 'не принят'}, лучший {p1}, "
                              f"отрыв {margin:.1f}, разрыв {gap:.1f}")
                else:
                    foreign += 1
                    foreign_ok += got is None
                    if got:
                        wrong += 1
                        print(f"   {pas}: машина не из справочника ({label}) принята как {got} — ЧУЖОЙ НОМЕР")
            print(f"   проезды (MARGIN {MARGIN}, GAP {GAP}): свои приняты {right}, не приняты {missed}; "
                  f"не из справочника отклонены {foreign_ok} из {foreign}; ЧУЖИХ НОМЕРОВ: {wrong}")
        print()


if __name__ == "__main__":
    main()
