# Handwriting Digital Image Generation based on GAN: A Comparative Study of Basic GAN and CGAN Models

**English** | [简体中文](#简体中文)

> **Paper**: Hongzhi Zeng, “Handwriting Digital Image Generation based on GAN: A Comparative Study of Basic GAN and CGAN Models,” *ITM Web of Conferences* **70**, 03019 (2025), DAI 2024.
> **DOI**: [10.1051/itmconf/20257003019](https://doi.org/10.1051/itmconf/20257003019) · Open access (CC BY 4.0)
> **Affiliation**: Guangdong University of Technology, Guangzhou City, Guangdong Province, China

This repository is the official archive for the paper above: the final PyTorch code, the MNIST dataset used, the training snapshots and the published PDF are all included here.

## Abstract

The vast application of artificial intelligence in numerous fields—image generation being one of them—has been made possible by the quick development of deep learning. Generative Adversarial Networks (GAN) can generate high-quality images through an adversarial training mechanism. The use and performance of GAN and its conditional variation, CGAN, in the field of handwritten digital image generation, are thoroughly examined in this research. The basic GAN and CGAN models, based on the PyTorch deep learning framework and the Modified National Institute of Standards and Technology (MNIST) dataset, are applied to generate handwritten digital images respectively. To assess and compare the variations between the two models concerning the fineness of image generation, the loss changes, and other relevant factors, the generation outcomes and the loss changes that occur during the training phase are documented. The experimental results demonstrate that, compared with the basic GAN, CGAN exhibits notable advantages in terms of image quality stability, the avoidance of model collapse, and the control of image categories. Furthermore, an investigation of other cutting-edge generating models indicates that there is still room for optimization in the CGAN network structure to improve its performance for increasingly intricate generative tasks.

## Author and contact

The paper lists the author's university e-mail address **3122010006@mail2.gdut.edu.cn** as the corresponding author e-mail. That address is used for paper correspondence only and is **not** associated with the GitHub account hosting this repository. This repository is maintained under the author's personal GitHub account **[@JimmyZengPersonal](https://github.com/JimmyZengPersonal)**. Personal contact: **[3010887325@qq.com](mailto:3010887325@qq.com)**. For questions, bug reports, or reproducibility requests, please open a GitHub issue or send an e-mail.

## Repository layout

```text
.
├── code/
│   ├── gan.py                  # Final basic GAN training script (paper Section 2.2 & 2.4)
│   └── cgan.py                 # Final CGAN training script (paper Section 2.3 & 2.4)
├── data/
│   └── mnist/MNIST/raw/        # Official MNIST raw archives (4 .gz files, ~11.4 MB)
├── results/
│   ├── gan/                    # 469 generated_*.png + 469 real_*.png snapshots
│   └── cgan/                   # 469 generated_*.png + 469 real_*.png snapshots
├── assets/
│   ├── eq_gan.png              # GAN objective rendered from LaTeX
│   └── eq_cgan.png             # CGAN objective rendered from LaTeX
├── itmconf_dai2024_03019.pdf   # Published paper (open access)
├── requirements.txt
├── .gitignore
└── README.md
```

- `data/mnist/MNIST/raw/`: the four official MNIST `.gz` archives (`train-images`, `train-labels`, `t10k-images`, `t10k-labels`), matching the dataset described in Section 2.1 of the paper (60,000 training samples and 10,000 test samples, 10 classes, 28×28 grayscale). They are included so the repository is self-contained and runs offline; `torchvision` decompresses them to `.idx` files on first use, and the decompressed files are ignored by Git.
- `results/<model>/generated_<iter>.png`: a 10×10 grid of generated digits saved after `<iter>` training iterations (`iter` is a multiple of 400, from 0 to 187200).
- `results/<model>/real_<iter>.png`: a 10×10 grid of real MNIST test digits sampled at the same iteration, used as a reference for comparison.
- For CGAN, the 10×10 grid covers classes 0–9 with 10 samples per class (in the saved files, row 0 = digit “0”, row 1 = digit “1”, …, row 9 = digit “9”).

## Methodology (summary of the paper)

### 2.1 Dataset

The Modified National Institute of Standards and Technology (MNIST) database contains 10 categories (handwritten digits 0–9), consisting of 60,000 training samples and 10,000 test samples, each a 28×28 pixel grayscale image. The experiments load MNIST through `torchvision` under the PyTorch framework; during training the images are resized to 32×32 (`img_size = 32` in Table 1).

### 2.2 Basic GAN model

A GAN consists of a generator and a discriminator trained in a min–max game:

![Basic GAN objective](assets/eq_gan.png)

- **Generator**: samples from a noise vector and generates an image; fully connected layers with Batch Normalization (BN) and LeakyReLU, followed by a Tanh output that maps pixel values to [−1, 1].
- **Discriminator**: several fully connected layers with LeakyReLU and a final Sigmoid that outputs the probability that an image is real.
- **Loss**: Binary Cross Entropy Loss (BCELoss), with separate terms for real and fake images averaged into the total discriminator loss.
- **Implementation**: generator `100 → 128 → 256 → 512 → 1024 → 1024` (32×32 output); discriminator `1024 → 512 → 256 → 1`.

### 2.3 CGAN model

The Conditional GAN adds a conditional variable *y* (the digit class) to the inputs of both the generator and the discriminator, turning the unsupervised game into a conditional/supervised one:

![CGAN objective](assets/eq_cgan.png)

- **Generator**: the class label is encoded by an embedding layer (10 → 10) and concatenated with the noise vector as input; the rest follows linear layers, BN layers and LeakyReLU, ending with a Tanh output.
- **Discriminator**: the image is concatenated with the corresponding label embedding, then passed through linear layers with LeakyReLU to produce a validity score.
- **Loss**: Mean Square Error Loss (MSELoss) against target 1 for real and 0 for fake, which is more sensitive to changes in the output and helps reduce mode collapse and stabilize training.
- **Implementation**: generator `(100 + 10) → 128 → 256 → 512 → 1024 → 1024`; discriminator `(1024 + 10) → 512 → 512 → 512 → 1`.
- CGAN shares all hyperparameters with the basic GAN except for the extra `n_classes = 10`.

### 2.4 Experimental design

Table 1 of the paper (default arguments of `code/gan.py` and `code/cgan.py`):

| Parameter | Value |
|---|---|
| Number of training rounds (`n_epochs`) | 200 |
| Batch size (`batch_size`) | 64 |
| Learning rate (`lr`) | 0.0002 |
| Adam first-order momentum decay (`b1`) | 0.5 |
| Adam second-order momentum decay (`b2`) | 0.999 |
| Latent space dimension (`latent_dim`) | 100 |
| Image size (`img_size`) | 32 × 32 (MNIST resized from 28 × 28) |
| Number of channels | 1 |
| Iterations per saved image (`sample_interval`) | 400 |
| Number of classes (`n_classes`, CGAN) | 10 |

## Results (as reported in the paper)

| Basic GAN — epoch = 200 (iteration 187200)<br>`results/gan/generated_187200.png` | CGAN — epoch = 200 (iteration 187200, paper Fig. 6(f))<br>`results/cgan/generated_187200.png` |
|:---:|:---:|
| ![Basic GAN](results/gan/generated_187200.png) | ![CGAN](results/cgan/generated_187200.png) |

Both images are taken from **the same final training round (epoch = 200, iteration 187200)**, one from the basic GAN run and one from the CGAN run, so the two models are compared at the same training progress. The CGAN panel is identical to paper Fig. 6(f); the basic GAN panel is the archived epoch-200 snapshot of the GAN run.

### 3.1 Visualisation results

- **Basic GAN (Figs. 4–5)**: the generated handwritten digits become clearer as training progresses, and very clear images are produced at epoch = 200 (Fig. 4). However, the generated images are random and cannot be assigned to a specific class; they are blurry and distorted, with unstable quality (Fig. 5).
- **CGAN (Figs. 6–7)**: with the label information as input, CGAN can generate a specific handwritten digit of a chosen class, and the images become clearer as training progresses. Compared with the basic GAN, the CGAN images have more consistent quality, show less distortion and blurring, and resemble the real test images considerably better.

### 3.2 Performance metrics

- **Basic GAN (Fig. 8)**: the loss remains highly variable, ranging from **0.19 to 6.91**. This reflects the training instability of GAN for handwritten digit generation, its tendency to loss fluctuations and mode collapse, and the inconsistent quality of the generated images.
- **CGAN (Fig. 9)**: the loss variation is significantly smaller, lying only in the range of **0.06 to 1.17**. This reflects the higher training stability of CGAN and its higher-quality, more stable generated images.

### Discussion and conclusion

Compared with the basic GAN, the paper summarises three advantages of CGAN: (1) **more stable training** – the adversarial training is more orderly and reduces instability and mode collapse; (2) **higher image quality** – generated digits are better in clarity, detail richness and consistency; (3) **higher controllability** – digits of a specific class can be generated accurately, avoiding randomness. The paper also notes that CGAN still has room for improvement (e.g. Conditional Batch Normalization, CBN, and replacing fully connected layers with convolutional layers) and plans to extend the model to more complex datasets and generation tasks.

## Getting started

Requirements: Python ≥ 3.8 and PyTorch ≥ 2.0 (GPU recommended).

```bash
pip install -r requirements.txt

# Train the basic GAN with the paper settings (200 epochs)
python code/gan.py

# Train the CGAN with the paper settings (200 epochs)
python code/cgan.py

# Quick smoke test (2 epochs)
python code/gan.py --n_epochs 2

# Write outputs to another folder without overwriting archived results
python code/gan.py --out_dir /tmp/gan_test
```

- MNIST is already included in `data/mnist/MNIST/raw/` as the four official `.gz` archives, so no download is required. `torchvision` automatically decompresses them to `.idx` files on the first run; if the data folder is removed, the scripts re-download it automatically (`download=True`).
- New snapshots are written to `results/gan/` and `results/cgan/` as `generated_<iter>.png` / `real_<iter>.png`, and the loss curve is saved as `loss_curve.png` at the end of training. Use `--out_dir` to redirect all outputs to another folder.
- All hyperparameters are exposed as command-line arguments; run `python code/gan.py --help` for the full list.

## Reproducibility notes

- The archived results were produced by `code/gan.py` and `code/cgan.py` with their default arguments (the paper settings in Section 2.4). Archived images were checked pixel-by-pixel against the published figures:
  - Paper Fig. 4(c) (basic GAN, “epoch = 50”) matches `results/gan/generated_63200.png`.
  - Paper Fig. 6(a)–(f) (CGAN training process) match `results/cgan/generated_400.png`, `generated_5200.png`, `generated_50000.png`, `generated_100000.png`, `generated_150000.png`, and `generated_187200.png`.
  - Paper Fig. 7(a) (real test images in the CGAN comparison) matches `results/cgan/real_180000.png`.
- Each saved snapshot corresponds to one iteration (batch) index; because an epoch contains 938 iterations, the iteration indices do not fall on exact epoch boundaries. The “epoch = 0, 25, 50, 100, 150, 200” labels in the paper are approximate stage labels for the selected snapshots.
- The side-by-side comparison above uses **epoch = 200 (iteration 187200)** for **both** models: the CGAN panel is the verified paper Fig. 6(f), and the basic GAN panel is the archived epoch-200 snapshot `results/gan/generated_187200.png` (the paper's Fig. 4 also presents the basic GAN at epoch = 200; its other panels in Fig. 4 were sampled at earlier stages, e.g. Fig. 4(c) = epoch 50 = `results/gan/generated_63200.png`).
- The scripts do not set a random seed, so a fresh run follows the same training procedure but is not bitwise reproducible.

## Citation

```bibtex
@inproceedings{zeng2025handwriting,
  title     = {Handwriting Digital Image Generation based on GAN: A Comparative Study of Basic GAN and CGAN Models},
  author    = {Zeng, Hongzhi},
  booktitle = {ITM Web of Conferences},
  volume    = {70},
  pages     = {03019},
  year      = {2025},
  publisher = {EDP Sciences},
  doi       = {10.1051/itmconf/20257003019}
}
```

## License

© The Authors, published by EDP Sciences. This is an open access article distributed under the terms of the [Creative Commons Attribution License 4.0](https://creativecommons.org/licenses/by/4.0/). The code and result images in this repository are shared for academic and educational use; if you use them, please cite the paper.

---

# 简体中文

[English](#handwriting-digital-image-generation-based-on-gan-a-comparative-study-of-basic-gan-and-cgan-models) | **简体中文**

## 基于 GAN 与 CGAN 的手写数字图像生成：基础 GAN 与 CGAN 模型对比研究

> **论文**：Hongzhi Zeng, “Handwriting Digital Image Generation based on GAN: A Comparative Study of Basic GAN and CGAN Models,” *ITM Web of Conferences* **70**, 03019 (2025), DAI 2024.
> **DOI**：[10.1051/itmconf/20257003019](https://doi.org/10.1051/itmconf/20257003019) · 开放获取（CC BY 4.0）
> **作者单位**：广东工业大学（Guangdong University of Technology），广东省广州市

本仓库是上述论文的官方存档，包含最终版 PyTorch 代码、所用 MNIST 数据集、训练过程快照以及已发表论文的 PDF。

## 摘要

人工智能在众多领域的广泛应用——图像生成便是其中之一——得益于深度学习的快速发展。生成对抗网络（GAN）能够通过对抗训练机制生成高质量图像。本研究深入考察了 GAN 及其条件变体 CGAN 在手写数字图像生成领域中的使用与性能。本文基于 PyTorch 深度学习框架和修改版美国国家标准与技术研究院（MNIST）数据集，分别采用基础 GAN 与 CGAN 模型生成手写数字图像。为评估并比较两种模型在图像生成精细度、损失变化及其他相关因素上的差异，本文记录了训练阶段的生成结果与损失变化。实验结果表明，与基础 GAN 相比，CGAN 在图像质量稳定性、避免模型坍塌以及控制图像类别方面具有明显优势。此外，对其他前沿生成模型的研究表明，CGAN 的网络结构仍有优化空间，以提升其在日益复杂的生成任务中的性能。

## 作者与联系方式

论文中列出的通讯作者邮箱为论文作者的学校邮箱 **3122010006@mail2.gdut.edu.cn**，该邮箱仅用于论文通信，与托管本仓库的 GitHub 账号**无关**。本仓库由作者的个人 GitHub 账号 **[@JimmyZengPersonal](https://github.com/JimmyZengPersonal)** 维护。个人联系邮箱：**[3010887325@qq.com](mailto:3010887325@qq.com)**。如有问题、Bug 反馈或复现相关需求，请通过 GitHub Issues 或邮件联系。

## 仓库结构

```text
.
├── code/
│   ├── gan.py                  # 最终版基础 GAN 训练脚本（论文 2.2、2.4 节）
│   └── cgan.py                 # 最终版 CGAN 训练脚本（论文 2.3、2.4 节）
├── data/
│   └── mnist/MNIST/raw/        # MNIST 官方原始压缩包（4 个 .gz 文件，约 11.4 MB）
├── results/
│   ├── gan/                    # 469 张 generated_*.png + 469 张 real_*.png 快照
│   └── cgan/                   # 469 张 generated_*.png + 469 张 real_*.png 快照
├── assets/
│   ├── eq_gan.png              # 由 LaTeX 渲染的 GAN 目标函数
│   └── eq_cgan.png             # 由 LaTeX 渲染的 CGAN 目标函数
├── itmconf_dai2024_03019.pdf   # 已发表论文（开放获取）
├── requirements.txt
├── .gitignore
└── README.md
```

- `data/mnist/MNIST/raw/`：MNIST 官方的 4 个 `.gz` 压缩包（`train-images`、`train-labels`、`t10k-images`、`t10k-labels`），与论文 2.1 节所述的 MNIST 数据集一致（60,000 个训练样本、10,000 个测试样本、10 个类别、28×28 灰度图）。随仓库提供以保证自包含、可离线运行；`torchvision` 首次使用时自动解压为 `.idx` 文件，解压出的文件已被 Git 忽略。
- `results/<model>/generated_<iter>.png`：训练到第 `<iter>` 次迭代后保存的 10×10 生成数字网格（`iter` 为 400 的倍数，从 0 到 187200）。
- `results/<model>/real_<iter>.png`：同一迭代时刻采样的 10×10 真实 MNIST 测试数字网格，用于对比参考。
- CGAN 的 10×10 网格覆盖 0–9 共 10 个类别、每类 10 个样本（在保存的图片中，第 0 行为数字“0”，第 1 行为“1”，……，第 9 行为“9”）。

## 方法（论文内容概要）

### 2.1 数据集

修改版美国国家标准与技术研究院（MNIST）数据库包含 10 个类别（手写数字 0–9），由 60,000 个训练样本和 10,000 个测试样本组成，每个样本为 28×28 灰度图像。实验在 PyTorch 框架下通过 `torchvision` 加载 MNIST；训练时图像被缩放为 32×32（对应表 1 中的 `img_size = 32`）。

### 2.2 基础 GAN 模型

GAN 由生成器与判别器组成，通过极小极大博弈进行训练：

![Basic GAN objective](assets/eq_gan.png)

- **生成器**：从噪声向量采样并生成图像；由多个全连接层组成，层内使用批归一化（BN）和 LeakyReLU，最后通过 Tanh 激活将输出像素值标准化到 [−1, 1]。
- **判别器**：由多个全连接层组成，使用 LeakyReLU，最后一层通过 Sigmoid 输出图像为真实样本的概率。
- **损失函数**：二元交叉熵损失（BCELoss），分别计算真实图像与生成图像的损失，取平均作为判别器总损失。
- **代码实现**：生成器 `100 → 128 → 256 → 512 → 1024 → 1024`（输出 32×32）；判别器 `1024 → 512 → 256 → 1`。

### 2.3 CGAN 模型

条件生成对抗网络（CGAN）在生成器和判别器的输入中同时加入条件变量 *y*（数字类别），使无监督学习转变为条件监督学习：

![CGAN objective](assets/eq_cgan.png)

- **生成器**：类别标签先经嵌入层（10 → 10）编码，再与噪声向量拼接作为输入；网络由线性层、BN 层与 LeakyReLU 组成，最后由 Tanh 输出图像。
- **判别器**：将图像与对应类别标签拼接后，经多个线性层与 LeakyReLU 输出有效性得分。
- **损失函数**：均方误差损失（MSELoss），真实样本目标为 1、生成样本目标为 0；它对输出变化更敏感，有助于减少模式坍塌并使训练更稳定。
- **代码实现**：生成器 `(100 + 10) → 128 → 256 → 512 → 1024 → 1024`；判别器 `(1024 + 10) → 512 → 512 → 512 → 1`。
- CGAN 除新增类别数参数 `n_classes = 10` 外，其余超参数与基础 GAN 相同。

### 2.4 实验设计

论文表 1（即 `code/gan.py` 与 `code/cgan.py` 的默认参数）：

| 参数 | 取值 |
|---|---|
| 训练轮数（`n_epochs`） | 200 |
| 批大小（`batch_size`） | 64 |
| 学习率（`lr`） | 0.0002 |
| Adam 一阶动量衰减系数（`b1`） | 0.5 |
| Adam 二阶动量衰减系数（`b2`） | 0.999 |
| 潜在空间维度（`latent_dim`） | 100 |
| 图像尺寸（`img_size`） | 32 × 32（MNIST 由 28 × 28 缩放） |
| 通道数 | 1 |
| 每保存一张生成图像所需的迭代次数（`sample_interval`） | 400 |
| 类别数（`n_classes`，CGAN） | 10 |

## 实验结果（对应论文内容）

| 基础 GAN — epoch = 200（第 187200 次迭代）<br>`results/gan/generated_187200.png` | CGAN — epoch = 200（第 187200 次迭代，论文 Fig. 6(f)）<br>`results/cgan/generated_187200.png` |
|:---:|:---:|
| ![基础 GAN](results/gan/generated_187200.png) | ![CGAN](results/cgan/generated_187200.png) |

两张图均取自**同一个最终训练轮次（epoch = 200，第 187200 次迭代）**，分别来自基础 GAN 与 CGAN 的训练结果，便于在同一训练进度下对两个模型进行对比。其中 CGAN 一侧即论文 Fig. 6(f)，基础 GAN 一侧为 GAN 训练在 epoch = 200 时的存档快照。

### 3.1 可视化结果分析

- **基础 GAN（Fig. 4–5）**：随着训练轮数增加，生成的手写数字图像越来越清晰，在 epoch = 200 时生成非常清晰的图像（Fig. 4）。但生成图像具有随机性，无法指定生成某一类别的手写数字；图像模糊、失真，质量不稳定（Fig. 5）。
- **CGAN（Fig. 6–7）**：在输入标签信息后，CGAN 能够生成指定类别的手写数字，且图像随训练进行越来越清晰。与基础 GAN 相比，CGAN 生成的图像质量更一致，失真和模糊更少，与测试集中的真实图像更为相似。

### 3.2 性能指标

- **基础 GAN（Fig. 8）**：损失波动很大，范围为 **0.19 至 6.91**。这反映出 GAN 在手写数字生成任务中训练不稳定，容易发生损失波动与模式坍塌，生成图像质量不一致。
- **CGAN（Fig. 9）**：损失变化明显小于 GAN，仅在 **0.06 至 1.17** 范围内。这反映出 CGAN 具有更高的训练稳定性，能够生成更高质量、更稳定的图像。

### 讨论与结论

与基础 GAN 相比，论文总结了 CGAN 的三点优势：（1）**训练更稳定**——生成器与判别器的对抗训练更有秩序，减少模型不稳定和模式坍塌；（2）**图像质量更高**——生成的手写数字在清晰度、细节丰富度和一致性上优于 GAN；（3）**可控性更高**——能够准确生成指定类别的手写数字，避免生成结果的随机性。论文同时指出 CGAN 仍有改进空间（如引入条件批归一化 CBN、以卷积层替代全连接层），未来将把改进模型应用到更复杂的数据集与生成任务中。

## 快速开始

环境要求：Python ≥ 3.8，PyTorch ≥ 2.0（推荐使用 GPU）。

```bash
pip install -r requirements.txt

# 按论文设置训练基础 GAN（200 轮）
python code/gan.py

# 按论文设置训练 CGAN（200 轮）
python code/cgan.py

# 快速冒烟测试（2 轮）
python code/gan.py --n_epochs 2

# 将输出写到其他目录，避免覆盖仓库中存档的结果
python code/gan.py --out_dir /tmp/gan_test
```

- MNIST 数据已随仓库提供（`data/mnist/MNIST/raw/` 下的 4 个官方 `.gz` 压缩包），无需手动下载；`torchvision` 会在首次运行时自动解压为 `.idx` 文件。若删除 `data/` 目录，脚本也会自动重新下载（`download=True`）。
- 新的采样结果会以 `generated_<iter>.png` / `real_<iter>.png` 写入 `results/gan/` 和 `results/cgan/`，训练结束后还会保存损失曲线 `loss_curve.png`。可通过 `--out_dir` 将全部输出重定向到其他目录。
- 所有超参数均可通过命令行参数调整，运行 `python code/gan.py --help` 查看完整列表。

## 复现说明

- 仓库中的结果由 `code/gan.py` 与 `code/cgan.py` 使用默认参数（论文 2.4 节的实验设置）训练得到。已存档的图片与论文插图经过逐像素比对验证：
  - 论文 Fig. 4(c)（基础 GAN，“epoch = 50”）对应 `results/gan/generated_63200.png`。
  - 论文 Fig. 6(a)–(f)（CGAN 训练过程）对应 `results/cgan/generated_400.png`、`generated_5200.png`、`generated_50000.png`、`generated_100000.png`、`generated_150000.png`、`generated_187200.png`。
  - 论文 Fig. 7(a)（CGAN 对比中的真实测试图）对应 `results/cgan/real_180000.png`。
- 每张快照对应一个迭代（batch）编号；由于每个 epoch 包含 938 次迭代，迭代编号并不落在整 epoch 边界上。论文中“epoch = 0, 25, 50, 100, 150, 200”的标注是对所选快照的近似阶段标注。
- 上面的对比图统一使用 **epoch = 200（第 187200 次迭代）**：CGAN 一侧即已核对一致的论文 Fig. 6(f)，基础 GAN 一侧为 GAN 训练在 epoch = 200 的存档快照 `results/gan/generated_187200.png`（论文 Fig. 4 同样以 epoch = 200 展示基础 GAN 的最终效果，其其余面板采自更早阶段，如 Fig. 4(c) = epoch 50 = `results/gan/generated_63200.png`）。
- 脚本未固定随机种子，因此重新运行遵循相同的训练流程，但无法保证逐位复现。

## 引用

```bibtex
@inproceedings{zeng2025handwriting,
  title     = {Handwriting Digital Image Generation based on GAN: A Comparative Study of Basic GAN and CGAN Models},
  author    = {Zeng, Hongzhi},
  booktitle = {ITM Web of Conferences},
  volume    = {70},
  pages     = {03019},
  year      = {2025},
  publisher = {EDP Sciences},
  doi       = {10.1051/itmconf/20257003019}
}
```

## 许可协议

© The Authors, published by EDP Sciences. 本文为开放获取文章，依据 [知识共享署名 4.0 国际许可协议（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/) 发布。本仓库中的代码与结果图像仅供学术与教学使用，使用请引用上述论文。
