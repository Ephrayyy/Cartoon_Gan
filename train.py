import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import CartoonDataset
from model import Generator, Discriminator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

dataset = CartoonDataset()
loader = DataLoader(dataset, batch_size=4, shuffle=True)

G = Generator().to(device)
D = Discriminator().to(device)

criterion_gan = nn.BCELoss()
criterion_l1 = nn.L1Loss()

optimizer_G = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

epochs = 20
history = {
    "loss_D": [],
    "loss_G": [],
    "loss_G_gan": [],
    "loss_G_l1": []
}


def save_training_curves(training_history, output_path="outputs/training_metrics.png"):
    epochs_axis = range(1, len(training_history["loss_G"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_axis, training_history["loss_G"], label="Generator total", linewidth=2)
    axes[0].plot(epochs_axis, training_history["loss_D"], label="Discriminator", linewidth=2)
    axes[0].set_title("Adversarial Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs_axis, training_history["loss_G_gan"], label="GAN loss", linewidth=2)
    axes[1].plot(epochs_axis, training_history["loss_G_l1"], label="L1 reconstruction", linewidth=2)
    axes[1].set_title("Generator Loss Breakdown")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


for epoch in range(epochs):
    loop = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
    epoch_loss_D = 0.0
    epoch_loss_G = 0.0
    epoch_loss_G_gan = 0.0
    epoch_loss_G_l1 = 0.0
    batch_count = 0

    for real_img, target_cartoon in loop:
        real_img = real_img.to(device)
        target_cartoon = target_cartoon.to(device)

        fake_cartoon = G(real_img)

        real_label = torch.ones((real_img.size(0), 1, 31, 31), device=device)
        fake_label = torch.zeros((real_img.size(0), 1, 31, 31), device=device)

        optimizer_D.zero_grad()

        pred_real = D(real_img, target_cartoon)
        loss_real = criterion_gan(pred_real, real_label)

        pred_fake = D(real_img, fake_cartoon.detach())
        loss_fake = criterion_gan(pred_fake, fake_label)

        loss_D = (loss_real + loss_fake) / 2
        loss_D.backward()
        optimizer_D.step()

        optimizer_G.zero_grad()

        pred_fake = D(real_img, fake_cartoon)
        loss_G_gan = criterion_gan(pred_fake, real_label)
        loss_G_l1 = criterion_l1(fake_cartoon, target_cartoon) * 100
        loss_G = loss_G_gan + loss_G_l1

        loss_G.backward()
        optimizer_G.step()

        epoch_loss_D += loss_D.item()
        epoch_loss_G += loss_G.item()
        epoch_loss_G_gan += loss_G_gan.item()
        epoch_loss_G_l1 += loss_G_l1.item()
        batch_count += 1

        loop.set_postfix(loss_D=loss_D.item(), loss_G=loss_G.item())

    history["loss_D"].append(epoch_loss_D / batch_count)
    history["loss_G"].append(epoch_loss_G / batch_count)
    history["loss_G_gan"].append(epoch_loss_G_gan / batch_count)
    history["loss_G_l1"].append(epoch_loss_G_l1 / batch_count)

    with torch.no_grad():
        sample = fake_cartoon[:4]
        save_image((sample + 1) / 2, f"outputs/epoch_{epoch+1}.png")

    torch.save(G.state_dict(), "models/generator.pth")

with open("outputs/training_history.json", "w", encoding="utf-8") as fp:
    json.dump(history, fp, indent=2)

save_training_curves(history)

print("Training finished.")
