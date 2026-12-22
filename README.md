# lpr-ocr-kz: license-plate OCR for Kazakhstan

English · [Русский](README.ru.md)

Fine-tuning of [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) on Kazakhstan plates for a gate camera at a pile plant. The stock model `cct-s-v1` was not trained for these plates and confused B→8, J→3, J→0 and D→0: on the labelled camera crops at least 64 px wide it read 2 plates out of 10 correctly.

The result is **run5**, based on `cct-xs-v2`: a 3 MB ONNX model that runs on CPU with fast-plate-ocr 1.1.0 and onnxruntime 1.32.0.

![Synthetic training crops](docs/img/synth_samples.jpg)

*Synthetic training crops from `tools/gen_synth.py`. The plate numbers are random.*

## Results

| | cct-s-v1 (previous) | cct-xs-v2 (base) | **run5** |
|---|---|---|---|
| whole plate correct, camera crops ≥ 64 px | 2 of 10 | 2 of 10 | **9 of 10** |
| character error rate, camera crops ≥ 50 px | 19.8% | 18.8% | **2.1%** |
| whole plate correct, 731 public plates through a simulated camera, ≥ 64 px | not measured | 47.2% | **92.2%** |
| time per crop, CPU | 43 ms | not measured | **3 ms** |

### How far to trust these numbers

- The camera rows come from 12 labelled crops of two truck passes (10 of them ≥ 64 px). Treat them as preliminary.
- The 731 plates are public Nomeroff plates degraded to look like the gate camera, not plant footage. They were never trained on, but they were used to pick the best epoch and run. This is a validation set, not an untouched test set, so 92.2% may be slightly optimistic.
- The model is integrated into the recognition service, but the old and new models have not yet been compared on real plant days.

## Training data

- ~190K synthetic plates from `tools/gen_synth.py`: perspective, detector-style crops, blur, noise, dirt and snow, 12 fonts.
- 7,455 real public plates, 4 degraded variants each (29,820 crops, 14% of the mix), made by `tools/real_to_camera.py`.
- No plant footage or plant plate numbers were used for training, and none are stored in this repository.

| run | change | camera ≥ 64 px | character error rate | 731 plates |
|---|---|---|---|---|
| base | no fine-tuning | 2/10 | 18.8% | 47.2% |
| run1 | 100K synthetic, 3 fonts | 7/10 | 6.2% | not measured |
| run2 | 12 fonts | 8/10 | 4.2% | not measured |
| run3 | both synthetic sets, lr 1e-4 | 8/10 | 3.1% | 77.1% |
| run4 | + real plates | 9/10 | 2.1% | 90.3% |
| run5 | no label smoothing | 9/10 | 2.1% | 92.2% |

Real plates helped most: 77% → 90%, more than all the changes to the synthetic data together.

## Rejecting look-alike plates

The service matches the model's per-position probabilities against a list of about 35 known trucks. A more accurate OCR model alone made one problem worse: a plate that differs from a known one by a single character was almost always accepted, because the penalty is averaged over the whole plate. I added a per-position check.

Measured on 731 simulated passes (public plates, 3 crops each):

| | own plate accepted | one character changed, accepted | closest look-alike accepted |
|---|---|---|---|
| cct-s-v1, old rule | 84% | 141 of 731 | 80% |
| run5, old rule | 100% | 720 of 731 | 100% |
| **run5, per-position check** | **99.2%** | **1 of 731** | **4.0%** |

The check only works with run5. With the old model it rejects 31% of known trucks.

## Try the generator

```bash
pip install numpy opencv-python-headless pillow
python tools/gen_synth.py --out synth --n 200 --sheet 48
```

This writes crops, `train.csv`, `val.csv` and a preview sheet, `synth/sheet.jpg`. Training and export commands are in `CLAUDE.md`, pinned versions in `requirements-train.txt`, and the task and acceptance criteria in `TASK.md` (all in Russian).

## Next

- Compare the old and new models on stored days from the plant.
- Fine-tune on real crops from the gate camera, split by vehicle.
