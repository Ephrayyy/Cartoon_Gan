import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from model import Discriminator, Generator


def describe_generator():
    return [
        ("Input", "RGB image\n3 x 256 x 256", "#D7EAF3"),
        ("Encoder 1", "Conv2d 3 -> 64\nk4 s2 p1\n64 x 128 x 128", "#A9D6E5"),
        ("Encoder 2", "Conv2d 64 -> 128\nBatchNorm + ReLU\n128 x 64 x 64", "#89C2D9"),
        ("Encoder 3", "Conv2d 128 -> 256\nBatchNorm + ReLU\n256 x 32 x 32", "#61A5C2"),
        ("Bottleneck", "Feature map\n256 x 32 x 32", "#468FAF"),
        ("Decoder 1", "ConvT 256 -> 128\nBatchNorm + ReLU\n128 x 64 x 64", "#76C893"),
        ("Decoder 2", "ConvT 128 -> 64\nBatchNorm + ReLU\n64 x 128 x 128", "#52B69A"),
        ("Output", "ConvT 64 -> 3\nTanh\n3 x 256 x 256", "#34A0A4"),
    ]


def describe_discriminator():
    return [
        ("Inputs", "Source + target/fake\n6 x 256 x 256", "#FDE2E4"),
        ("Block 1", "Conv2d 6 -> 64\nLeakyReLU\n64 x 128 x 128", "#F9BEC7"),
        ("Block 2", "Conv2d 64 -> 128\nBatchNorm + LeakyReLU\n128 x 64 x 64", "#F7A8B8"),
        ("Block 3", "Conv2d 128 -> 256\nBatchNorm + LeakyReLU\n256 x 32 x 32", "#F38BA0"),
        ("Patch Output", "Conv2d 256 -> 1\nSigmoid\n1 x 31 x 31", "#EF476F"),
    ]


def draw_diagram(blocks, title, output_path):
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.set_xlim(0, len(blocks) * 2.4)
    ax.set_ylim(0, 3)
    ax.axis("off")

    for index, (name, details, color) in enumerate(blocks):
        x = index * 2.2 + 0.3
        y = 1.0
        width = 1.6
        height = 1.0

        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            linewidth=1.5,
            edgecolor="#1f2933",
            facecolor=color
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + 0.63, name, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x + width / 2, y + 0.28, details, ha="center", va="center", fontsize=9)

        if index < len(blocks) - 1:
            ax.annotate(
                "",
                xy=(x + width + 0.45, y + height / 2),
                xytext=(x + width, y + height / 2),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#334E68")
            )

    ax.set_title(title, fontsize=16, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs("outputs", exist_ok=True)

    # Instantiate models so the script stays aligned with the current codebase.
    Generator()
    Discriminator()

    draw_diagram(
        describe_generator(),
        "Generator Encoder-Decoder Architecture",
        "outputs/generator_architecture.png"
    )
    draw_diagram(
        describe_discriminator(),
        "Discriminator PatchGAN Architecture",
        "outputs/discriminator_architecture.png"
    )
    print("Saved architecture diagrams to outputs/")


if __name__ == "__main__":
    main()
