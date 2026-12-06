"""`fast-plate-ocr export` для Windows: те же опции, что у CLI 1.1.0, и вариант по умолчанию (uint8, channels_last).

На Windows штатный экспорт не работает по двум причинам (06.12, fast-plate-ocr 1.1.0, keras 3.16, torch 2.6):
- с KERAS_BACKEND=torch падает torch.onnx: «ONNX export of convolution for kernel of unknown shape»;
- с KERAS_BACKEND=tensorflow (tf2onnx, CPU) модель конвертируется, но пакет пишет её во временный файл
  `NamedTemporaryFile`, который на Windows нельзя открыть второй раз по имени, — PermissionError.

Поэтому здесь бэкенд — tensorflow (файл .keras от бэкенда не зависит), а временный файл создаётся с
delete_on_close=False. Сам пакет не правится.

    python tools/export_onnx.py --model runs/run1/<...>/best.keras \
        --plate-config-file configs/kz_plate_config.yaml --format onnx --save-dir runs/run1/<...>
"""

import functools
import os
import tempfile

os.environ["KERAS_BACKEND"] = "tensorflow"

from fast_plate_ocr.cli import export as export_mod  # noqa: E402

export_mod.NamedTemporaryFile = functools.partial(tempfile.NamedTemporaryFile, delete_on_close=False)

if __name__ == "__main__":
    export_mod.export()  # pylint: disable=no-value-for-parameter
