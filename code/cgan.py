"""Conditional GAN (cGAN) for class-controlled handwritten digit generation on MNIST.

Final training script for the cGAN experiments reported in:

    Hongzhi Zeng, "Handwriting Digital Image Generation based on GAN:
    A Comparative Study of Basic GAN and CGAN Models",
    ITM Web of Conferences 70, 03019 (2025).
    https://doi.org/10.1051/itmconf/20257003019

Architecture
------------
Generator:      label embedding (10 -> 10) concatenated with the 100-d noise
                vector, then 110 -> 128 -> 256 -> 512 -> 1024 -> 32x32
                (BatchNorm + LeakyReLU; Tanh output).
Discriminator:  (1024 + 10) -> 512 -> 512 -> 512 -> 1 (Dropout + LeakyReLU;
                no Sigmoid), MSELoss on the validity score.

Each saved 10x10 grid has one digit class per row (row 0 = digit "0", ...,
row 9 = digit "9") and 10 samples per column. Snapshots are written to
``results/cgan/`` every ``--sample_interval`` batches, i.e.
``generated_<iter>.png`` and ``real_<iter>.png``.

Usage
-----
    python code/cgan.py                    # paper settings (200 epochs)
    python code/cgan.py --n_epochs 5       # quick smoke test
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.autograd import Variable
from torchvision import datasets
from torchvision.utils import save_image

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "mnist"
OUT_DIR = ROOT_DIR / "results" / "cgan"

parser = argparse.ArgumentParser(description="Train a conditional GAN (cGAN) on MNIST.")
parser.add_argument("--n_epochs", type=int, default=200, help="number of epochs of training")
parser.add_argument("--batch_size", type=int, default=64, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of second order momentum of gradient")
parser.add_argument("--latent_dim", type=int, default=100, help="dimensionality of the latent space")
parser.add_argument("--n_classes", type=int, default=10, help="number of classes for dataset")
parser.add_argument("--img_size", type=int, default=32, help="size of each image dimension")
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=400, help="interval between image sampling")
parser.add_argument("--out_dir", type=str, default=str(OUT_DIR), help="directory for saved samples and loss curve")
opt = parser.parse_args()
print(opt)

OUT_DIR = Path(opt.out_dir)

img_shape = (opt.channels, opt.img_size, opt.img_size)

cuda = True if torch.cuda.is_available() else False

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        self.label_emb = nn.Embedding(opt.n_classes, opt.n_classes)

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(opt.latent_dim + opt.n_classes, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(img_shape))),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        # Concatenate label embedding and noise to produce input
        gen_input = torch.cat((self.label_emb(labels), noise), -1)
        img = self.model(gen_input)
        img = img.view(img.size(0), *img_shape)
        return img


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.label_embedding = nn.Embedding(opt.n_classes, opt.n_classes)

        self.model = nn.Sequential(
            nn.Linear(opt.n_classes + int(np.prod(img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.Dropout(0.4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.Dropout(0.4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, img, labels):
        # Concatenate flattened image and label embedding to produce input
        d_in = torch.cat((img.view(img.size(0), -1), self.label_embedding(labels)), -1)
        validity = self.model(d_in)
        return validity


# Loss function
adversarial_loss = torch.nn.MSELoss()

# Initialize generator and discriminator
generator = Generator()
discriminator = Discriminator()

if cuda:
    generator.cuda()
    discriminator.cuda()
    adversarial_loss.cuda()

# Configure data loader (MNIST is downloaded automatically on first run)
transform = transforms.Compose(
    [transforms.Resize(opt.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
)

dataloader = torch.utils.data.DataLoader(
    datasets.MNIST(str(DATA_DIR), train=True, download=True, transform=transform),
    batch_size=opt.batch_size,
    shuffle=True,
)

# Configure data loader for the test set
test_dataloader = torch.utils.data.DataLoader(
    datasets.MNIST(str(DATA_DIR), train=False, download=True, transform=transform),
    batch_size=opt.batch_size,
    shuffle=True,
)

# Optimizers
optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))

FloatTensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor


def save_images(batches_done):
    """Save a class-ordered 10x10 grid of generated digits and a matching grid of real digits."""
    # Sample noise and labels (10 samples per class, rows ordered 0..9)
    z = Variable(FloatTensor(np.random.normal(0, 1, (opt.n_classes * 10, opt.latent_dim))))
    labels = np.array([num for num in range(opt.n_classes) for _ in range(10)])
    labels = Variable(LongTensor(labels))

    # Generate images
    gen_imgs = generator(z, labels)
    save_image(gen_imgs.data, str(OUT_DIR / f"generated_{batches_done}.png"), nrow=10, normalize=True)

    # Prepare real images grid from the test set
    real_imgs = []
    for i in range(opt.n_classes):
        label_imgs = []
        while len(label_imgs) < 10:  # Ensure we get 10 images for each label
            imgs, lbls = next(iter(test_dataloader))  # Load from the test set
            for img, lbl in zip(imgs, lbls):
                if lbl == i:
                    label_imgs.append(img)
                if len(label_imgs) == 10:
                    break
        real_imgs.append(torch.stack(label_imgs))

    # Combine all real images into one grid
    real_imgs = torch.cat(real_imgs)
    save_image(real_imgs.data, str(OUT_DIR / f"real_{batches_done}.png"), nrow=10, normalize=True)


# ----------
#  Training
# ----------

# Initialize lists to store loss values
g_losses = []
d_losses = []

for epoch in range(opt.n_epochs):
    for i, (imgs, labels) in enumerate(dataloader):
        batch_size = imgs.shape[0]

        # Adversarial ground truths
        valid = Variable(FloatTensor(batch_size, 1).fill_(1.0), requires_grad=False)
        fake = Variable(FloatTensor(batch_size, 1).fill_(0.0), requires_grad=False)

        # Configure input
        real_imgs = Variable(imgs.type(FloatTensor))
        labels = Variable(labels.type(LongTensor))

        # -----------------
        #  Train Generator
        # -----------------

        optimizer_G.zero_grad()

        # Sample noise and labels as generator input
        z = Variable(FloatTensor(np.random.normal(0, 1, (batch_size, opt.latent_dim))))
        gen_labels = Variable(LongTensor(np.random.randint(0, opt.n_classes, batch_size)))

        # Generate a batch of images
        gen_imgs = generator(z, gen_labels)

        # Loss measures generator's ability to fool the discriminator
        validity = discriminator(gen_imgs, gen_labels)
        g_loss = adversarial_loss(validity, valid)

        g_loss.backward()
        optimizer_G.step()

        # ---------------------
        #  Train Discriminator
        # ---------------------

        optimizer_D.zero_grad()

        # Loss for real images
        validity_real = discriminator(real_imgs, labels)
        d_real_loss = adversarial_loss(validity_real, valid)

        # Loss for fake images
        validity_fake = discriminator(gen_imgs.detach(), gen_labels)
        d_fake_loss = adversarial_loss(validity_fake, fake)

        # Total discriminator loss
        d_loss = (d_real_loss + d_fake_loss) / 2

        d_loss.backward()
        optimizer_D.step()

        # Store the loss values
        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())

        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), d_loss.item(), g_loss.item())
        )

        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            save_images(batches_done)

# Plot the loss curves
plt.figure(figsize=(10, 5))
plt.plot(g_losses[::1000], label="G loss")
plt.plot(d_losses[::1000], label="D loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Generator and Discriminator Loss During Training")
plt.savefig(str(OUT_DIR / "loss_curve.png"), dpi=150, bbox_inches="tight")
plt.show()
