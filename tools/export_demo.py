"""Export the trained digits network and its test set for the web demo.

    python tools/export_demo.py

Reads models/digits.npz (the weights `nnscratch train --save models/digits` wrote), scores it on the
360 held-out digits, and writes docs/data/. Nothing in the demo's accuracy figures is typed by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnscratch.datasets import digits  # noqa: E402
from nnscratch.network import mlp  # noqa: E402
from nnscratch.optimisers import SGD, Adam  # noqa: E402

SIZES = [64, 128, 64, 10]


def main() -> None:
    out = ROOT / "docs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test, _ = digits(seed=0)
    net = mlp(SIZES, dropout=0.1)
    net.load(ROOT / "models" / "digits.npz")
    np.concatenate([w.ravel() for w in net.get_weights()]).astype("<f4").tofile(out / "digits-model.bin")

    truth, proba = y_test.argmax(axis=1), net.predict_proba(x_test)
    guess = proba.argmax(axis=1)
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (truth, guess), 1)

    # the same run the README reports, for the training curve, and Adam beside it
    curves = {}
    for name, optimiser in (("sgd", SGD(0.05, momentum=0.9)), ("adam", Adam(0.005))):
        run = mlp(SIZES, dropout=0.1, seed=0, optimiser=optimiser)
        h = run.fit(x_train, y_train, epochs=30, batch_size=32, validation=(x_test, y_test), seed=0)
        curves[name] = {k: [round(v, 4) for v in getattr(h, k)] for k in ("loss", "val_loss", "val_accuracy")}

    data = {
        "sizes": SIZES,
        "trained_on": len(x_train),
        "test_accuracy": round(net.score(x_test, y_test), 4),
        "train_accuracy": round(net.score(x_train, y_train), 4),
        "wrong": [int(i) for i in np.flatnonzero(truth != guess)],
        "confusion": confusion.tolist(),
        # each image as 64 characters, one per pixel, 0 to 16 written in base 17
        "images": ["".join("0123456789abcdefg"[int(v)] for v in np.rint(row * 16)) for row in x_test],
        "labels": "".join(map(str, truth)),
        "guesses": "".join(map(str, guess)),
        "confidence": [round(float(p.max()), 4) for p in proba],
        "curves": curves,
    }
    (out / "digits.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"test accuracy {data['test_accuracy']:.4f}, {len(data['wrong'])} wrong of {len(truth)}; wrote {out}")


if __name__ == "__main__":
    main()
