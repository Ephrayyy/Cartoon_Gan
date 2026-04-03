import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RAW_DIR = DATA_DIR / "raw"
CARTOON_DIR = DATA_DIR / "cartoon"
HISTORY_PATH = OUTPUTS_DIR / "training_history.json"


def load_history():
    with HISTORY_PATH.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def get_example_filenames(limit=3):
    candidates = []
    for filename in sorted(os.listdir(RAW_DIR)):
        raw_path = RAW_DIR / filename
        cartoon_path = CARTOON_DIR / filename
        if raw_path.is_file() and cartoon_path.is_file():
            candidates.append(filename)
        if len(candidates) == limit:
            break
    if len(candidates) < limit:
        raise RuntimeError("Not enough matched raw/cartoon pairs to build the gallery.")
    return candidates


def add_panel_label(image, text):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((10, 10, 120, 42), radius=10, fill=(15, 23, 42))
    draw.text((22, 18), text, fill=(255, 255, 255))
    return canvas


def build_dataset_gallery():
    examples = get_example_filenames(limit=3)
    fig, axes = plt.subplots(len(examples), 2, figsize=(8, 10))
    fig.patch.set_facecolor("#f7f4ea")

    for row, filename in enumerate(examples):
        raw_img = Image.open(RAW_DIR / filename).convert("RGB").resize((256, 256))
        cartoon_img = Image.open(CARTOON_DIR / filename).convert("RGB").resize((256, 256))

        raw_img = add_panel_label(raw_img, "Raw input")
        cartoon_img = add_panel_label(cartoon_img, "Cartoon target")

        axes[row, 0].imshow(raw_img)
        axes[row, 1].imshow(cartoon_img)
        axes[row, 0].set_ylabel(f"Example {row + 1}\n{filename}", fontsize=10, rotation=90, labelpad=12)

        for col in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)

    axes[0, 0].set_title("Original photo", fontsize=13, fontweight="bold")
    axes[0, 1].set_title("OpenCV-generated cartoon target", fontsize=13, fontweight="bold")
    fig.suptitle("Custom Dataset Creation: Real Before/After Pairs", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUTPUTS_DIR / "dataset_creation_gallery.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_results_dashboard():
    history = load_history()
    epochs = np.arange(1, len(history["loss_G"]) + 1)

    initial_g = history["loss_G"][0]
    final_g = history["loss_G"][-1]
    initial_d = history["loss_D"][0]
    final_d = history["loss_D"][-1]
    initial_l1 = history["loss_G_l1"][0]
    final_l1 = history["loss_G_l1"][-1]

    generator_drop = ((initial_g - final_g) / initial_g) * 100
    discriminator_drop = ((initial_d - final_d) / initial_d) * 100
    l1_drop = ((initial_l1 - final_l1) / initial_l1) * 100
    best_epoch = int(np.argmin(history["loss_G_l1"]) + 1)

    fig = plt.figure(figsize=(14, 8), facecolor="#fcfbf7")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 2], hspace=0.35, wspace=0.3)

    metric_specs = [
        ("Generator loss", initial_g, final_g, generator_drop, "#1d4ed8"),
        ("Discriminator loss", initial_d, final_d, discriminator_drop, "#b91c1c"),
        ("L1 reconstruction", initial_l1, final_l1, l1_drop, "#047857"),
    ]

    for index, (title, start, end, change, color) in enumerate(metric_specs):
        ax = fig.add_subplot(grid[0, index])
        ax.set_facecolor("#ffffff")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.03, 0.78, title, fontsize=13, fontweight="bold", color="#111827", transform=ax.transAxes)
        ax.text(0.03, 0.48, f"{end:.2f}", fontsize=28, fontweight="bold", color=color, transform=ax.transAxes)
        ax.text(0.03, 0.24, f"Start: {start:.2f}", fontsize=11, color="#4b5563", transform=ax.transAxes)
        ax.text(0.03, 0.10, f"Reduction: {change:.1f}%", fontsize=11, color="#4b5563", transform=ax.transAxes)

    ax_loss = fig.add_subplot(grid[1, :2])
    ax_loss.plot(epochs, history["loss_G"], label="Generator total", linewidth=2.5, color="#1d4ed8")
    ax_loss.plot(epochs, history["loss_D"], label="Discriminator", linewidth=2.5, color="#b91c1c")
    ax_loss.plot(epochs, history["loss_G_l1"], label="L1 reconstruction", linewidth=2.5, color="#047857")
    ax_loss.set_title("Observed Training Convergence", fontsize=14, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.25)
    ax_loss.legend(frameon=False)

    ax_summary = fig.add_subplot(grid[1, 2])
    ax_summary.set_facecolor("#fffef8")
    for spine in ax_summary.spines.values():
        spine.set_visible(False)
    ax_summary.set_xticks([])
    ax_summary.set_yticks([])
    ax_summary.set_title("Quantitative Summary", fontsize=14, fontweight="bold", loc="left")
    summary_lines = [
        f"Epochs trained: {len(epochs)}",
        f"Best L1 epoch: {best_epoch}",
        f"Final generator loss: {final_g:.2f}",
        f"Final discriminator loss: {final_d:.2f}",
        f"Final GAN loss: {history['loss_G_gan'][-1]:.2f}",
        "",
        "These metrics come from the",
        "actual project training log.",
        "",
        "No FID or user-study score was",
        "recorded in this codebase, so the",
        "dashboard stays limited to real",
        "observed optimization metrics.",
    ]
    y = 0.92
    for line in summary_lines:
        ax_summary.text(0.02, y, line, fontsize=11, color="#1f2937", transform=ax_summary.transAxes)
        y -= 0.075 if line else 0.045

    fig.suptitle("Results Section: Project-Specific Metrics Dashboard", fontsize=17, fontweight="bold", y=0.98)
    fig.savefig(OUTPUTS_DIR / "results_metrics_dashboard.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    build_dataset_gallery()
    build_results_dashboard()
    print("Saved report visuals to outputs/")


if __name__ == "__main__":
    main()
