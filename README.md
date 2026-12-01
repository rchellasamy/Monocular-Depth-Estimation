# Monocular Depth Estimation and 3D Reconstruction

An independent PyTorch computer vision project exploring depth prediction from a single RGB image and 3D point-cloud reconstruction from RGB-D data.

## Overview

- **Depth model:** A custom **U-Net-inspired** encoder-decoder with **ResNet-inspired residual blocks** in the encoder, skip connections, bilinear upsampling, and a Softplus depth output. Trained **from scratch**, without pretrained weights.
- **3D reconstruction:** Projects image pixels into colored 3D points using depth and camera intrinsics. The reconstruction script uses **ground-truth depth** from the dataset, not predictions from the network.
- **Dataset:** [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), with **1,145 training images** and **304 validation images** split by scene. Images are resized to 320 × 240 for training.

## Loss Function

The training objective combines depth-weighted mean absolute error (MAE) with horizontal and vertical depth-gradient losses:

$$
\mathcal{L} =
\frac{\sum_{p \in V} w_p |\hat{d}_p-d_p|}{\sum_{p \in V} w_p}
+\mathrm{MAE}(\nabla_x\hat{d},\nabla_x d)
+\mathrm{MAE}(\nabla_y\hat{d},\nabla_y d)
$$

$$
w_p = 1 + \frac{d_p}{5}
$$

Here, $d$ and $\hat d$ are ground-truth and predicted depths; $V$ is the set of valid depth pixels. Gradient terms use only valid adjacent pixel pairs.

## Results

The primary metric is **pixelwise MAE in meters** on the held-out, scene-disjoint validation set.

| Experiment | Training MAE | Validation MAE |
| --- | ---: | ---: |
| Full dataset, best validation checkpoint (epoch 33) | 0.729 m | **0.944 m** |
| Full dataset, epoch 50 | 0.474 m | 0.967 m |
| 10-image overfitting test | 0.109 m | 1.235 m |

The 10-image test was intentionally trained and evaluated on the same ten training examples; its low *training* error is **not** evidence of performance on unseen images. A separate one-image test reached approximately 0.03 m training MAE.

On held-out images, predictions capture some coarse depth structure but often miss object boundaries and depth discontinuities. Continued training reduced training error without sustained improvement in validation MAE, indicating a growing generalization gap.

### Qualitative Validation Examples

The figures below use **held-out validation images** and the model checkpoint selected by validation MAE. Each compares the RGB input, ground-truth depth, and predicted depth on the same color scale. Image numbers refer to the original NYU Depth V2 dataset indices.

**Dataset image 4 — Partial recovery of coarse scene structure**

![RGB input, ground-truth depth, and predicted depth for dataset image 4](results/image_4.png)

**Dataset image 10 — Partial recovery of coarse scene structure**

![RGB input, ground-truth depth, and predicted depth for dataset image 10](results/image_10.png)

**Dataset image 9 — Failure case: missed scene geometry and depth discontinuities**

![RGB input, ground-truth depth, and predicted depth for dataset image 9](results/image_9.png)

These examples are qualitative illustrations, not a substitute for the validation-set MAE reported above.

### 3D Point-Cloud Reconstruction

The following point clouds reconstruct **the same scenes as validation images 4 and 10**, using **ground-truth NYU Depth V2 depth maps and camera intrinsics**. These point clouds are not generated from the model's predicted depths.

**Dataset image 4 — 3D reconstruction**

![Colored 3D point-cloud reconstruction of dataset image 4 using ground-truth depth](results/reconstruction_idx_4.png)

**Dataset image 10 — 3D reconstruction**

![Colored 3D point-cloud reconstruction of dataset image 10 using ground-truth depth](results/reconstruction_idx_10.png)

## Code

- [depth_model.py](depth_model.py) — depth network architecture
- [dataset.py](dataset.py) — NYU Depth V2 loading and preprocessing
- [train.py](train.py) — training, evaluation, and checkpointing
- [reconstruction.py](reconstruction.py) — 3D point-cloud reconstruction with camera intrinsics

**Note:** The scripts currently reference a Google Colab/Drive dataset path. Download NYU Depth V2 separately and adjust the paths before running them. Model checkpoints and the dataset are not included.

## References and Credits

- **Dataset:** [NYU Depth V2 — Silberman et al. (2012)](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
- **Architecture inspiration:** [U-Net — Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597)
- **Residual blocks:** [Deep Residual Learning for Image Recognition — He et al. (2016)](https://arxiv.org/abs/1512.03385)
