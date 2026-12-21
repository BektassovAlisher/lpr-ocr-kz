"""Быстрая оценка моделей в окружении обучения, без lpr/src — между прогонами, до `eval_ocr.py`.

    python tools/eval_local.py <labels.csv> --model cct-s-v1-global-model \
        --model runs/run1/<дата>/best.onnx:configs/kz_plate_config.yaml [--model ...]

Печатает **только сводные числа**: долю верных номеров по ширине рамки, ошибки на символ, частые
замены символов и время. Сами номера и картинки не выводятся — скрипт можно гонять на настоящих
вырезках, и в вывод (а значит, и в беседу с Claude) номера перевозчиков не попадают (TASK.md, CLAUDE.md).

Разрыв здесь — упрощённый: сумма по 10 позициям log p(верная строка с паддингом) − log p(чтение
«как есть»). Точное значение и решения по проездам даёт только `eval_ocr.py` с rule.py сервиса.

Берутся строки с непустым plate_text. Ширина рамки — столбец width, если есть, иначе ширина картинки.
"""

import argparse
import csv
import os
import time
from collections import Counter

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer

BUCKETS = [(0, 50), (50, 64), (64, 80), (80, 10_000)]


def load_model(spec: str) -> LicensePlateRecognizer:
    if ":" in spec and spec.split(":", 1)[0].endswith(".onnx"):
        onnx, cfg = spec.split(":", 1)
        return LicensePlateRecognizer(onnx_model_path=onnx, plate_config_path=cfg, device="cpu")
    if spec.endswith(".onnx"):
        return LicensePlateRecognizer(
            onnx_model_path=spec,
            plate_config_path=os.path.join(os.path.dirname(spec), "plate_config.yaml"),
            device="cpu",
        )
    return LicensePlateRecognizer(spec, device="cpu")


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("labels")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--limit", type=int, default=0, help="взять первые N строк (0 — все)")
    a = ap.parse_args()

    base = os.path.dirname(os.path.abspath(a.labels))
    rows = [r for r in csv.DictReader(open(a.labels, encoding="utf-8")) if (r.get("plate_text") or "").strip()]
    if a.limit:
        rows = rows[: a.limit]
    crops = []
    for r in rows:
        path = r["image_path"] if os.path.isabs(r["image_path"]) else os.path.join(base, r["image_path"])
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        width = float(r["width"]) if r.get("width") else float(img.shape[1])
        crops.append((img, r["plate_text"].strip().upper().replace(" ", ""), width))
    print(f"{a.labels}: вырезок с меткой {len(crops)}")

    for spec in a.model:
        rec = load_model(spec)
        cfg = rec.config
        slots, alphabet, pad = cfg.max_plate_slots, cfg.alphabet, cfg.pad_char
        ok = Counter()
        tot = Counter()
        cer_err = cer_len = 0
        conf = Counter()
        gaps = []
        t0 = time.perf_counter()
        for img, label, width in crops:
            pred = rec.run(img, return_confidence=False)[0]
            plate = pred.plate.replace(pad, "")
            b = next(k for k in BUCKETS if k[0] <= width < k[1])
            tot[b] += 1
            ok[b] += plate == label
            if width >= 50:
                cer_err += edit_distance(plate, label)
                cer_len += len(label)
                if len(plate) == len(label):
                    conf.update(f"{t}→{p}" for t, p in zip(label, plate) if t != p)
            # Упрощённый разрыв по вероятностям позиций.
            x = cv2.resize(img, (cfg.img_width, cfg.img_height), interpolation=cv2.INTER_LINEAR)[None]
            probs = rec.model.run([rec.plate_output_name], {"input": x})[0].reshape(slots, len(alphabet))
            logp = np.log(np.clip(probs, 1e-12, 1.0))
            target = (label + pad * slots)[:slots]
            if all(c in alphabet for c in target):
                gaps.append(sum(logp[i, alphabet.index(c)] for i, c in enumerate(target)) - logp.max(1).sum())
        dt = (time.perf_counter() - t0) / max(len(crops), 1) * 1000

        print(f"\n=== {spec}")
        line = "   номер целиком верно по ширине рамки: " + ", ".join(
            f"{lo}–{hi if hi < 10_000 else '∞'} px {ok[(lo, hi)]}/{tot[(lo, hi)]}"
            for lo, hi in BUCKETS if tot[(lo, hi)]
        )
        print(line)
        big = [k for k in BUCKETS if k[0] >= 64]
        n64 = sum(tot[k] for k in big)
        if n64:
            print(f"   рамки от 64 px: {sum(ok[k] for k in big)}/{n64} = {sum(ok[k] for k in big) / n64:.1%}")
        if cer_len:
            print(f"   рамки от 50 px: ошибок на символ {cer_err / cer_len:.1%}")
        if gaps:
            g = np.array(gaps)
            print(f"   разрыв (упрощённый), все рамки: медиана {np.median(g):.1f}, 10-й перцентиль {np.percentile(g, 10):.1f}")
        if conf:
            print("   частые замены (верно→прочитано): " + ", ".join(f"{k} ×{v}" for k, v in conf.most_common(10)))
        print(f"   время: {dt:.1f} мс на вырезку (вместе с разрывом), CPU")


if __name__ == "__main__":
    main()
