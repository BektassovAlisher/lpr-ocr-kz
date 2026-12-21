"""«Чужая машина под своим номером» на публичных номерах РК — без справочника перевозчиков.

Главный риск приёмки (TASK.md) — не точность, а принятый чужой номер: справочник подтягивает номер
чужой машины к ближайшему своему. Настоящий fleet.txt выдаётся лично, поэтому здесь справочник
собирается из публичных номеров (Nomeroff KZ → real_to_camera.py --val-only), а решение по проезду
принимает настоящий verdict() из rule.py сервиса — те же MARGIN и GAP.

На каждый проезд (N рамок одного номера P) — справочник из --fleet-size номеров:
- свой:            P + случайные           → ждём принят P;
- чужой случайный: только случайные        → ждём «не принят»;
- почти свой 1:    случайные + P с 1 заменой символа (цифра на цифру, буква на букву) → «не принят»;
- почти свой 2:    то же, 2 замены;
- худший 1:        случайные + та 1-заменная версия P, которую модель считает самой вероятной.
Любое «принят» в чужих случаях — ЧУЖОЙ НОМЕР. Номера в вывод не печатаются (кроме чужих — это
публичные номера Nomeroff, не перевозчиков).

    .venv-lpr/Scripts/python tools/impostor_test.py real_kz_pass/val.csv \
        --lpr-src C:/Users/user/Desktop/fida-piles/lpr/src --model runs/run4/<дата>/best.onnx:configs/kz_plate_config.yaml
"""

import argparse
import csv
import math
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np

DIGITS, LETTERS = "0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def mutate(rng, p, k):
    s = list(p)
    for i in rng.sample(range(len(s)), k):
        pool = DIGITS if s[i].isdigit() else LETTERS
        s[i] = rng.choice([c for c in pool if c != s[i]])
    return "".join(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("labels")
    ap.add_argument("--lpr-src", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--fleet-size", type=int, default=35)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pos", type=float, default=None,
                    help="порог проверки по позициям — передаётся в verdict(pos=…) из rule.py (fida-piles, ветка с POS)")
    ap.add_argument("--gaps", default="-15,-10,-8,-6,-5,-4,-3,-2",
                    help="какие пороги GAP перебрать (средний разрыв на рамку)")
    a = ap.parse_args()

    sys.path.insert(0, a.lpr_src)
    from fast_plate_ocr import LicensePlateRecognizer
    from lpr.rule import GAP, MARGIN, char_probs, free_read, norm, score_string, verdict

    base = os.path.dirname(os.path.abspath(a.labels))
    passes = defaultdict(list)
    for r in csv.DictReader(open(a.labels, encoding="utf-8")):
        img = cv2.imread(os.path.join(base, r["image_path"]))
        if img is not None:
            passes[r["pass"]].append((norm(r["plate_text"]), img))
    plates = sorted({v[0][0] for v in passes.values()})
    print(f"проездов {len(passes)}, рамок {sum(map(len, passes.values()))}, номеров {len(plates)}; "
          f"справочник {a.fleet_size}; MARGIN {MARGIN}, GAP {GAP}")

    for spec in a.model:
        onnx, cfg = spec.split(":", 1) if ":" in spec and spec.split(":", 1)[0].endswith(".onnx") else (None, None)
        rec = (LicensePlateRecognizer(onnx_model_path=onnx, plate_config_path=cfg, device="cpu") if onnx
               else LicensePlateRecognizer(spec, device="cpu"))
        rng = random.Random(a.seed)
        res = defaultdict(lambda: [0, 0, 0])  # случай → [проездов, принят верно/«не принят», ЧУЖОЙ]
        shown = []
        own_gap, twin_gap = [], []  # средний разрыв на рамку: свой номер / худший однозаменный двойник
        own_pos, twin_pos = [], []  # то же, но в худшей позиции номера (проверка «по позициям»)
        for pas, items in sorted(passes.items()):
            P = items[0][0]
            logp = fll = 0
            for _, img in items:
                lp, al, pad = char_probs(rec, img)
                logp = logp + lp
                fll += free_read(lp, al, pad)[1]
            n = len(items)
            others = [p for p in plates if p != P]

            def decide(fleet):
                scores = {p: score_string(logp, al, pad, p) for p in fleet}
                if a.pos is None:
                    return verdict(scores, fll, fleet, n)[0]
                return verdict(scores, fll, fleet, n, logp, al, pad, a.pos)[0]

            rand = rng.sample(others, a.fleet_size - 1)
            # Худший однозаменный двойник: самый вероятный для модели номер на расстоянии 1 от P.
            worst = max((P[:i] + c + P[i + 1:] for i in range(len(P))
                         for c in (DIGITS if P[i].isdigit() else LETTERS) if c != P[i]),
                        key=lambda s: score_string(logp, al, pad, s))
            own_gap.append((score_string(logp, al, pad, P) - fll) / n)
            twin_gap.append((score_string(logp, al, pad, worst) - fll) / n)

            def worst_pos(s):
                # Худшая позиция: средний на рамку лог-разрыв символа s[i] с самым вероятным в этой позиции.
                idx = {c: j for j, c in enumerate(al)}
                t = (s + pad * len(al))[:logp.shape[0]]
                return min((logp[i, idx[c]] - logp[i].max()) / n for i, c in enumerate(t))

            own_pos.append(worst_pos(P))
            twin_pos.append(worst_pos(worst))
            cases = {
                "свой": (rand + [P], P),
                "чужой случайный": (rng.sample(others, a.fleet_size), None),
                "почти свой, 1 символ": (rand + [mutate(rng, P, 1)], None),
                "почти свой, 2 символа": (rand + [mutate(rng, P, 2)], None),
                "худший двойник, 1 символ": (rand + [worst], None),
            }
            for name, (fleet, want) in cases.items():
                got = decide(fleet)
                r = res[name]
                r[0] += 1
                r[1] += got == want
                if got is not None and got != P:
                    r[2] += 1
                    if len(shown) < 10:
                        shown.append(f"{name}: {P} принят как {got}")
        print(f"\n=== {spec}")
        for name, (tot, ok, bad) in res.items():
            what = "принят верно" if name == "свой" else "не принят"
            print(f"   {name:26s}: {what} {ok}/{tot} ({ok / tot:.1%}), ЧУЖОЙ НОМЕР {bad}")
        for s in shown:
            print("     ", s)
        og, tg = np.array(own_gap), np.array(twin_gap)
        q = lambda x: " / ".join(f"{np.percentile(x, p):.1f}" for p in (1, 10, 50, 90, 99))  # noqa: E731
        print(f"   разрыв на рамку, перцентили 1/10/50/90/99: свой {q(og)}; худший двойник {q(tg)}")
        print("   если бы GAP был другим (MARGIN прежний; двойник — когда своего номера в справочнике нет):")
        for g in (float(x) for x in a.gaps.split(",")):
            print(f"     GAP {g:6.1f}: свой отсечён {np.mean(og < g):6.1%}, худший двойник принят {np.mean(tg >= g):6.1%}")
        op, tp = np.array(own_pos), np.array(twin_pos)
        print(f"   по позициям (худшая позиция, на рамку), перцентили 1/10/50/90/99: свой {q(op)}; двойник {q(tp)}")
        print("   если бы отказывали, когда в любой позиции символ справочника хуже прочитанного на POS и больше:")
        for g in (-8, -6, -5, -4, -3, -2, -1):
            print(f"     POS {g:4d}: свой отсечён {np.mean(op < g):6.1%}, худший двойник принят {np.mean(tp >= g):6.1%}")


if __name__ == "__main__":
    main()
