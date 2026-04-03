# Cartoon GAN

A deep learning project for generating cartoon-style images from real photos with PyTorch.  
The goal is to train a conditional GAN capable of learning a `photo -> cartoon` transformation from a small paired dataset.

## Overview

This project implements a simple image-to-image translation pipeline:

- building a paired `real image / cartoon target` dataset
- training an encoder-decoder generator
- using a PatchGAN discriminator
- saving intermediate outputs at every epoch
- running inference on a test image
- generating architecture and metrics visualizations

The repository already includes:

- a local dataset of `96` paired images in `data/raw` and `data/cartoon`
- a trained generator checkpoint in `models/generator.pth`
- training curves and multiple generated outputs in `outputs/`

## Result

Example output generated after training:

![Generation result](outputs/result.png)

Additional project visuals are already available:

- dataset gallery: `outputs/dataset_creation_gallery.png`
- generator architecture: `outputs/generator_architecture.png`
- discriminator architecture: `outputs/discriminator_architecture.png`
- metrics dashboard: `outputs/results_metrics_dashboard.png`

## Model Architecture

### Generator

The generator is a convolutional encoder-decoder network:

- input: RGB image `256 x 256`
- encoder: `Conv2d -> ReLU -> BatchNorm`
- bottleneck: compact feature representation
- decoder: `ConvTranspose2d -> ReLU -> BatchNorm`
- output: RGB image normalized with `Tanh`

### Discriminator

The discriminator receives the source image concatenated with either the target or generated image:

- input: tensor `6 x 256 x 256`
- several convolutional blocks with `LeakyReLU`
- output: PatchGAN decision map `1 x 31 x 31`

## Dataset

The dataset is built from aligned image pairs:

- `data/raw/`: real photos
- `data/cartoon/`: cartoonized target images

The cartoon targets are prepared with OpenCV in `prepare_data.py`, using:

- color smoothing
- edge detection
- saturation enhancement
- final detail enhancement

## Tech Stack

- Python
- PyTorch
- Torchvision
- OpenCV
- Pillow
- NumPy
- Matplotlib
- tqdm

## Installation

```bash
git clone https://github.com/your-username/cartoon-gan.git
cd cartoon-gan
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

This script:

- loads the dataset with `DataLoader`
- trains the generator and discriminator for `20` epochs
- saves preview outputs in `outputs/epoch_*.png`
- stores the model weights in `models/generator.pth`
- exports the training history to `outputs/training_history.json`

## Inference

Place a test image in the project root as `test.jpg`, then run:

```bash
python inference.py
```

The generated result will be saved to:

```bash
outputs/result.png
```

## Generate Project Visuals

To generate the architecture diagrams:

```bash
python visualize_model.py
```

To generate the report visuals from the training logs:

```bash
python build_report_visuals.py
```

## Observed Metrics

Based on the latest training run included in the repository:

- `20` epochs
- generator loss: `35.07 -> 16.97`
- discriminator loss: `0.672 -> 0.102`
- L1 reconstruction loss: `34.31 -> 13.83`

These values show real improvement during training, even though the project remains intentionally simple and experimental.

## Project Structure

```text
Cartoon_Gan/
├── data/
│   ├── raw/
│   └── cartoon/
├── models/
│   └── generator.pth
├── outputs/
│   ├── result.png
│   ├── training_metrics.png
│   └── training_history.json
├── dataset.py
├── model.py
├── train.py
├── inference.py
├── prepare_data.py
├── visualize_model.py
├── build_report_visuals.py
└── requirements.txt
```

## Limitations and Possible Improvements

- the dataset is still small for GAN training
- the architecture is simple and does not use U-Net style skip connections
- no advanced perceptual metrics such as FID are included
- there is no automated evaluation pipeline yet
- `prepare_data.py` contains the cartoonization logic but not a complete CLI data preparation workflow

## Project Goal

This project was built as a deep learning experiment focused on:

- understanding conditional GANs
- building a custom supervised dataset
- visualizing training behavior
- setting up a small end-to-end image generation pipeline

## Author

You can replace this section with your own information:

**Name / Alias**  
GitHub: `Ephraïm KOSSONOU`
