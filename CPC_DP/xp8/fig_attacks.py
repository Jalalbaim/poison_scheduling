"""Figure: what the attackers send for the 3 targeted attacks, on one Fashion-MNIST image (same code as the runs).

    ../.venv/Scripts/python xp8/fig_attacks.py     # -> results/xp8/figures/attacks_examples.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "GRU_mnist"))
from poison_testbed.data import NORM, _tensors_of, make_trigger  # noqa: E402

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SOURCE, TARGET, PATCH = 1, 0, 4  # flip source: trouser (setups use trouser or bag); target: T-shirt (or dress, sneaker)
INK, INK2, RED = "#0b0b0b", "#52514e", "#d03b3b"


def main() -> None:
    x, y = _tensors_of("fmnist", train=False)
    i = int((y == SOURCE).nonzero()[0])  # first trouser image of the test set
    img = x[i:i + 1]
    mean, std = NORM["fmnist"]
    show = lambda t: (t[0, 0] * std + mean).clamp(0, 1).numpy()  # noqa: E731
    panels = [
        ("Backdoor, corner trigger", make_trigger("fmnist", "corner", PATCH)(img), (28 - PATCH - 1, 28 - PATCH - 1),
         "trigger: white 4×4 square, bottom-right"),
        ("Backdoor, patch trigger", make_trigger("fmnist", "patch_r3_c5", PATCH)(img), (3, 5),
         "trigger: white 4×4 square at row 3, col 5"),
        ("Targeted label flip", img, None, "image unchanged, only the label"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 5.4))
    fig.patch.set_facecolor("white")
    for ax, (title, im, box, note) in zip(axes, panels):
        ax.imshow(show(im), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if box is not None:
            r, c = box
            ax.add_patch(Rectangle((c - 1, r - 1), PATCH + 1, PATCH + 1, fill=False, ec=RED, lw=1.6))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c9c8c3")
        ax.set_title(title, color=INK, fontsize=11, pad=8)
        ax.set_xlabel(f"true label: {CLASSES[SOURCE]}\nlabel sent by the attacker: {CLASSES[TARGET]}\n({note})",
                      color=INK2, fontsize=9, labelpad=8)
    fig.suptitle("What a poisoned training example looks like (red box: trigger)", color=INK, fontsize=12,
                 x=0.02, ha="left")
    fig.text(0.02, 0.015, "Backdoor: at test time, any image with the trigger is pushed to the target class.\n"
             "Flip: images of the source class (trouser or bag) are pushed to the target class. "
             "Target per setup: T-shirt, dress or sneaker.", color=INK2, fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.25, wspace=0.08)
    out = ROOT / "results" / "xp8" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "attacks_examples.png", dpi=150)
    fig.savefig(out / "attacks_examples.pdf")
    print(out / "attacks_examples.png")


if __name__ == "__main__":
    main()
