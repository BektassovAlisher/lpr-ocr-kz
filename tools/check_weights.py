"""Проверка, что базовые веса реально встают в модель для дообучения.

`fast-plate-ocr train` грузит веса через `model.load_weights(..., skip_mismatch=True)`: несовпавшие слои
пропускаются молча (CLAUDE.md). Скрипт повторяет это и сравнивает слой за слоем с базой, загруженной
строго, а затем считает точность до обучения на проверочной синтетике — с весами базы и со случайными.

    python tools/check_weights.py --weights weights/cct_xs_v2_global.keras \
        --base-plate-config weights/cct_xs_v2_global_plate_config.yaml --val synth/val.csv

Код выхода 1, если хоть один слой номера не совпал с базой.
"""

import argparse
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402
import numpy as np  # noqa: E402

from fast_plate_ocr.train.data.dataset import PlateRecognitionPyDataset  # noqa: E402
from fast_plate_ocr.train.model.config import load_plate_config_from_yaml  # noqa: E402
from fast_plate_ocr.train.model.model_builders import build_model  # noqa: E402
from fast_plate_ocr.train.model.model_schema import load_model_config_from_yaml  # noqa: E402


def layer_weights(model: keras.Model) -> dict[str, list[np.ndarray]]:
    return {
        w.path: keras.ops.convert_to_numpy(w.value)
        for w in model.weights
    }


def accuracy(model: keras.Model, ds: PlateRecognitionPyDataset, slots: int, vocab: int) -> tuple[float, float]:
    plate_ok = chars_ok = chars = 0
    for i in range(len(ds)):
        x, y = ds[i]
        out = model.predict(x, verbose=0)
        p = out["plate"] if isinstance(out, dict) else (out[0] if isinstance(out, (list, tuple)) else out)
        p = np.asarray(p).reshape(len(x), slots, vocab).argmax(-1)
        t = np.asarray(y["plate"]).reshape(len(x), slots, vocab).argmax(-1)
        eq = p == t
        plate_ok += int(eq.all(1).sum())
        chars_ok += int(eq.sum())
        chars += eq.size
    n = len(ds.annotations)
    return plate_ok / n, chars_ok / chars


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", default="weights/cct_xs_v2_global.keras")
    ap.add_argument("--model-config", default="configs/cct_xs_v2_model_config.yaml")
    ap.add_argument("--plate-config", default="configs/kz_plate_config.yaml")
    ap.add_argument("--base-plate-config", default="weights/cct_xs_v2_global_plate_config.yaml",
                    help="конфиг номера из релиза (с plate_regions) — для строгой загрузки базы")
    ap.add_argument("--val", default="synth/val.csv")
    a = ap.parse_args()

    model_cfg = load_model_config_from_yaml(a.model_config)
    kz = load_plate_config_from_yaml(a.plate_config)
    base_cfg = load_plate_config_from_yaml(a.base_plate_config)

    base = build_model(model_cfg, base_cfg, enable_region_head=True)
    base.load_weights(a.weights)  # строго: упадёт, если файл не от этой архитектуры
    ours = build_model(model_cfg, kz, enable_region_head=False)
    ours.load_weights(a.weights, skip_mismatch=True)  # как в cli/train.py
    fresh = build_model(model_cfg, kz, enable_region_head=False)

    # Имена переменных у двух моделей разные (Keras нумерует слои сквозным счётчиком: conv2d_5 против
    # conv2d_0), поэтому сверяем по содержимому: переменная встала, если в базе есть точно такая же.
    def key(v: np.ndarray) -> tuple:
        return v.shape, v.dtype.str, v.tobytes()

    bw, ow = layer_weights(base), layer_weights(ours)
    base_keys = {key(v): k for k, v in bw.items()}
    matched = {k: base_keys[key(v)] for k, v in ow.items() if key(v) in base_keys}
    diff = [k for k in ow if k not in matched]
    unused = sorted(set(bw) - set(matched.values()))
    print(f"переменных в модели РК: {len(ow)}, совпали с базой: {len(matched)}, не совпали: {len(diff)}")
    for k in diff:
        print("  НЕ совпало:", k, ow[k].shape)
    print(f"переменных базы, не попавших в модель РК (ожидается только голова страны): {len(unused)}")
    for k in unused:
        print("  ", k)

    ds = PlateRecognitionPyDataset(annotations_file=a.val, plate_config=kz, batch_size=128, shuffle=False)
    vocab = len(kz.alphabet)
    for name, m in (("веса базы", ours), ("случайные", fresh)):
        pa, ca = accuracy(m, ds, kz.max_plate_slots, vocab)
        print(f"{name:10s}: номер целиком {pa:6.1%}, символ {ca:6.1%}  ({len(ds.annotations)} вырезок {a.val})")

    raise SystemExit(1 if diff else 0)


if __name__ == "__main__":
    main()
