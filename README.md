# Monocular Depth Estimation and 3D Reconstruction

An independent PyTorch computer vision project exploring depth prediction from a single RGB image, self-supervised CNN pretraining, and 3D point-cloud reconstruction from RGB-D data.

## Overview

- **Depth model:** A custom **U-Net-inspired** encoder-decoder with **ResNet-inspired residual blocks** in the encoder, skip connections, bilinear upsampling, and a Softplus depth output.
- **Self-supervised pretraining:** A **SparK-inspired** masked-image reconstruction model trained on 30,000 indoor images from Places365. Its encoder uses residual convolutions and its hierarchical decoder uses additive feature fusion.
- **Transfer learning:** The pretrained CNN encoder weights are transferred to the depth model, which is then fine-tuned for metric depth estimation. All model weights were trained within this project; no externally pretrained checkpoints were used.
- **3D reconstruction:** Projects image pixels into colored 3D points using depth and camera intrinsics. The reconstruction script uses **ground-truth depth** from the dataset, not predictions from the network.
- **Dataset:** [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), with **1,145 training images** and **304 validation images** split by scene. Images are resized to 320 × 240 for training.

## Self-Supervised Pretraining

The pretraining approach is inspired by **SparK** (*Designing BERT for Convolutional Networks: Sparse and Hierarchical Masked Modeling*, Tian et al., ICLR 2023). A subset of 30,000 Places365 indoor images was split into 27,000 training images and 3,000 validation images.

Each 240 × 320 image contains 300 patches of size 16 × 16. The encoder receives 40% of the patches while the remaining 60% are masked. A hierarchical decoder reconstructs the image, with mean squared error calculated on the masked pixels against patch-normalized RGB targets. The encoder was pretrained for seven epochs before its convolutional weights were transferred to the depth model.

The original SparK method uses sparse convolutions for masked-image modeling. This implementation instead uses standard convolutions with masking reapplied throughout the encoder, together with learned mask tokens and multiscale decoding. It is therefore a **SparK-inspired adaptation**, not an exact reproduction of the original method.

## Loss Function

The depth training objective combines depth-weighted mean absolute error (MAE) with horizontal and vertical depth-gradient losses:

$$
\mathcal{L} =
\frac{\sum_{p \in V} w_p |\hat{d}_p-d_p|}{\sum_{p \in V} w_p}
+5\left[
\mathrm{MAE}(\nabla_x\hat{d},\nabla_x d)
+\mathrm{MAE}(\nabla_y\hat{d},\nabla_y d)
\right]
$$

$$
w_p = 1 + \frac{d_p}{5}
$$

Here, $d$ and $\hat d$ are ground-truth and predicted depths; $V$ is the set of valid depth pixels. Gradient terms use only valid adjacent pixel pairs.

## Results

The primary metric is **pixelwise MAE in meters** on the held-out, scene-disjoint validation set.

| Experiment | Validation MAE |
| --- | ---: |
| Original CNN, best scratch-trained checkpoint | 0.8999 m |
| SparK-inspired encoder initialization, best checkpoint (epoch 43) | **0.7998 m** |

The transferred encoder reduced validation MAE by approximately **0.10 m (11.1%)** relative to the original model. The training configurations also differ in learning-rate settings, so this comparison does not isolate the effect of pretraining alone.

On the same ten held-out validation images, the original and SparK-inspired models achieved average MAEs of 0.972 m and 0.856 m, respectively. The SparK-inspired model also produced lower mean horizontal and vertical depth-gradient errors on this sample, although both models still miss object boundaries and depth discontinuities. Continued training reduced training error without sustained improvement in validation MAE, indicating a generalization gap.

### Qualitative Validation Examples

The figures below use **held-out validation images**. Each compares the RGB input, ground-truth depth, and predicted depth on the same color scale. Scene numbers identify the ten selected examples; they are not original NYU Depth V2 dataset indices.

**Scene 01 — Conference room**

| Original CNN | SparK-inspired CNN |
| --- | --- |
| ![Original CNN depth prediction for conference room](results/scene_01_conference_room_original.png) | ![SparK-inspired CNN depth prediction for conference room](results/scene_01_conference_room_spark.png) |

**Scene 03 — Long hallway**

| Original CNN | SparK-inspired CNN |
| --- | --- |
| ![Original CNN depth prediction for hallway](results/scene_03_long_hallway_original.png) | ![SparK-inspired CNN depth prediction for hallway](results/scene_03_long_hallway_spark.png) |

**Scene 08 — Classroom**

| Original CNN | SparK-inspired CNN |
| --- | --- |
| ![Original CNN depth prediction for classroom](results/scene_08_classroom_aquarium_original.png) | ![SparK-inspired CNN depth prediction for classroom](results/scene_08_classroom_aquarium_spark.png) |

The remaining validation comparisons are available in the [results folder](results/). These examples are qualitative illustrations, not a substitute for the validation-set MAE reported above.

Earlier baseline visualizations are also retained for [dataset image 4](results/baseline_nyu_idx_004.png), [dataset image 9](results/baseline_nyu_idx_009.png), and [dataset image 10](results/baseline_nyu_idx_010.png).

### 3D Point-Cloud Reconstruction

The example below shows the **original RGB image and its corresponding 3D point cloud** for **NYU Depth V2 dataset image 0**. The point cloud is reconstructed with the **ground-truth depth map and camera intrinsics**, not the network's predicted depth.

| Original RGB image | 3D point-cloud reconstruction |
| --- | --- |
| ![Original RGB input for NYU Depth V2 dataset image 0](results/nyu_idx_000_rgb.png) | ![3D reconstruction of dataset image 0 using ground-truth depth](results/nyu_idx_000_point_cloud.png) |

Additional point-cloud reconstructions are available for dataset images [4](results/nyu_idx_004_point_cloud.png), [9](results/nyu_idx_009_point_cloud.png), and [10](results/nyu_idx_010_point_cloud.png).

## Code

- [depth_model.py](scripts/depth_model.py) — CNN depth network architecture
- [spark_model.py](scripts/spark_model.py) — masked-image reconstruction model
- [dataset.py](scripts/dataset.py) — NYU Depth V2 loading and preprocessing
- [places_dataset.py](scripts/places_dataset.py) — Places365 image loading and preprocessing
- [pretrain.py](scripts/pretrain.py) — self-supervised pretraining and checkpointing
- [transfer.py](scripts/transfer.py) — encoder weight transfer
- [train.py](scripts/train.py) — original depth training and evaluation
- [spark_depth_train.py](scripts/spark_depth_train.py) — transferred-encoder fine-tuning
- [visualize.py](scripts/visualize.py) — validation visualizations and model comparisons
- [reconstruction.py](scripts/reconstruction.py) — 3D point-cloud reconstruction with camera intrinsics

**Note:** The scripts currently reference Google Colab/Drive dataset and checkpoint paths. Download the datasets separately and adjust the paths before running them. Model checkpoints and datasets are not included.

## References and Credits

- **Depth dataset:** [NYU Depth V2 — Silberman et al. (2012)](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
- **Pretraining dataset:** [Places: A 10 Million Image Database for Scene Recognition — Zhou et al. (2017)](https://doi.org/10.1109/TPAMI.2017.2723009)
- **Self-supervised pretraining inspiration:** [Designing BERT for Convolutional Networks: Sparse and Hierarchical Masked Modeling — Keyu Tian, Yi Jiang, Qishuai Diao, Chen Lin, Liwei Wang, and Zehuan Yuan (ICLR 2023)](https://arxiv.org/abs/2301.03580). [Official SparK implementation](https://github.com/keyu-tian/SparK).
- **Architecture inspiration:** [U-Net — Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597)
- **Residual blocks:** [Deep Residual Learning for Image Recognition — He et al. (2016)](https://arxiv.org/abs/1512.03385)
