# Monocular Depth Estimation and 3D Reconstruction

An independent PyTorch computer vision project exploring metric depth prediction from a single RGB image, self-supervised CNN pretraining, and 3D point-cloud reconstruction from RGB-D data. The current depth model uses an HRNet-inspired architecture; the earlier CNN results are retained for comparison.

## Overview

- **Depth model:** A custom **HRNet-inspired** network with four parallel resolution branches, residual blocks, repeated multiscale feature fusion, and a decoder that combines features from all four branches to predict depth. The earlier model used a U-Net-inspired encoder-decoder.
- **Self-supervised pretraining:** A **SparK-inspired** masked-image reconstruction model trained on 30,000 indoor images from Places365. Its encoder uses residual convolutions and its hierarchical decoder uses additive feature fusion.
- **Transfer learning:** Selected convolutional weights from the SparK-inspired encoder initialize matching layers in the current depth model. Batch normalization, fusion layers, and the decoder are initialized separately. No externally pretrained model checkpoints are used.
- **3D reconstruction:** Projects image pixels into colored 3D points using depth and camera intrinsics. The reconstruction script uses **ground-truth depth** from the dataset, not predictions from the network.
- **Dataset:** [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), with **1,145 training images** and **304 validation images** split by scene. Images are resized to 320 × 240 for training.

## Current Depth Architecture

The current depth network is inspired by **HRNet** (*High-Resolution Network*), but is a smaller custom implementation rather than a reproduction of the original architecture.

The network starts with two stride-2 convolutions, reducing the input resolution to one quarter of its original size. It progressively adds four parallel branches with the following channel sizes:

| Branch | Resolution relative to input | Channels |
| --- | --- | ---: |
| 1 | 1/4 | 32 |
| 2 | 1/8 | 64 |
| 3 | 1/16 | 128 |
| 4 | 1/32 | 256 |

Three fusion stages combine information across the available branches. For each target branch, features from the other branches are transformed to the appropriate resolution and channel count, summed, and passed through a ReLU. Residual blocks process each branch between fusion stages.

The decoder upsamples the lower-resolution branches to the highest-resolution branch, concatenates all four feature maps (480 channels), and applies convolutions reducing the channels from 480 to 256, then 64, then 1. The depth map is upsampled to the input resolution, with a Softplus activation to produce nonnegative depth predictions.

## Self-Supervised Pretraining

The pretraining approach is inspired by **SparK** (*Designing BERT for Convolutional Networks: Sparse and Hierarchical Masked Modeling*, Tian et al., ICLR 2023). A subset of 30,000 Places365 indoor images was split into 27,000 training images and 3,000 validation images.

Each 240 × 320 image contains 300 patches of size 16 × 16. The encoder receives 40% of the patches while the remaining 60% are masked. A hierarchical decoder reconstructs the image, with mean squared error calculated on the masked pixels against patch-normalized RGB targets. The encoder was pretrained for seven epochs. Selected convolutional weights were subsequently used to initialize the depth model.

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

## Current Training Setup

The current scripts support two training configurations on the scene-disjoint NYU Depth V2 split:

- **From scratch:** `train.py` trains the HRNet-inspired network using Adam with a learning rate of 0.001.
- **SparK-initialized:** `transfer.py` copies ten compatible convolutional layers from the self-supervised encoder into the HRNet-inspired network. `spark_depth_train.py` then uses separate Adam learning rates of 0.0001 for the transferred convolutional parameters and 0.001 for the remaining parameters.

Both training scripts use a batch size of 8, reduce the learning rate by a factor of 10 after epoch 35, and evaluate unweighted pixelwise depth MAE on held-out scenes. The training loss combines depth-weighted MAE and horizontal/vertical gradient error, as described above. The scripts also save checkpoints and use early stopping when validation error stops improving after the learning-rate reduction.

## Results

The primary metric is unweighted pixelwise **mean absolute error (MAE), in meters**, evaluated on 304 held-out NYU Depth V2 images from scenes excluded from training.

### HRNet-inspired experiments

| Experiment | Best epoch | Validation MAE |
| --- | ---: | ---: |
| HRNet-inspired, SparK-initialized, Adam | 38 | 0.7373 m |
| HRNet-inspired, SparK-initialized, AdamW (weight decay 0.01) | 47 | **0.7262 m** |

The AdamW run improved validation MAE by approximately **0.0111 m (1.5%)** over the initial HRNet run. The best HRNet result is approximately **9.2% lower in MAE** than the previous SparK-initialized CNN result (0.7998 m). These experiments were not run with identical random seeds, and the earlier CNN also differs in architecture and training settings, so the comparisons do not isolate the effect of any one change.

Additional validation diagnostics for the **AdamW checkpoint**:

| Ground-truth depth | Validation MAE |
| --- | ---: |
| 0–2 m | 0.6365 m |
| 2–4 m | 0.5339 m |
| 4–6 m | 1.0011 m |
| 6–10 m | 3.0163 m |

The predicted mean absolute spatial gradients were approximately **37% of the ground truth horizontally** and **47% vertically**. This is consistent with the smooth predictions shown below. Distant geometry remains difficult: pixels at 6–10 m have an average error of about 3.02 m. The network also exhibits a substantial training–validation performance gap, suggesting limited generalization to unseen scenes.

### HRNet qualitative validation examples

The following seven figures were generated from the **SparK-initialized HRNet model trained with Adam** (best checkpoint: epoch 38, 0.7373 m validation MAE). Each figure shows the RGB input, ground-truth depth, and predicted depth with the same fixed color range (0–10 m). The plot title *SparK Predicted Depth* refers to the SparK-initialized HRNet model, **not** the earlier CNN. Updated qualitative figures for the AdamW checkpoint have not yet been added.

**01 — Conference room**

![HRNet depth prediction for conference room](results/hrnet_adam_01_conference_room.webp)

**02 — Office workroom**

![HRNet depth prediction for office workroom](results/hrnet_adam_02_office_workroom.webp)

**03 — Hallway**

![HRNet depth prediction for hallway](results/hrnet_adam_03_hallway.webp)

**04 — Laboratory shelves**

![HRNet depth prediction for laboratory shelving](results/hrnet_adam_04_laboratory_shelves.webp)

**05 — Printer room**

![HRNet depth prediction for printer room](results/hrnet_adam_05_printer_room.webp)

**06 — Office reception area**

![HRNet depth prediction for office reception area](results/hrnet_adam_06_reception_area.webp)

**07 — Green-screen room**

![HRNet depth prediction for green screen room](results/hrnet_adam_07_green_screen_room.webp)

These images illustrate the model's qualitative limitations; the validation-set MAE, not these selected examples, is the quantitative comparison.

### Previous CNN experiments

The primary metric is **pixelwise MAE in meters** on the held-out, scene-disjoint validation set.

| Experiment | Validation MAE |
| --- | ---: |
| Original CNN, best scratch-trained checkpoint | 0.8999 m |
| SparK-inspired encoder initialization, best checkpoint (epoch 43) | **0.7998 m** |

For the previous CNN architecture, using the transferred encoder reduced validation MAE by approximately **0.10 m (11.1%)** relative to the scratch-trained model. The training configurations also differ in learning-rate settings, so this comparison does not isolate the effect of pretraining alone.

On the same ten held-out validation images, the original and SparK-inspired models achieved average MAEs of 0.972 m and 0.856 m, respectively. The SparK-inspired model also produced lower mean horizontal and vertical depth-gradient errors on this sample, although both models still miss object boundaries and depth discontinuities. Continued training reduced training error without sustained improvement in validation MAE, indicating a generalization gap.

### Qualitative Validation Examples

The figures below show predictions from the **previous CNN models**, using **held-out validation images**. They do not show predictions from the new HRNet-inspired model. Each compares the RGB input, ground-truth depth, and predicted depth on the same color scale. Scene numbers identify the ten selected examples; they are not original NYU Depth V2 dataset indices.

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

- [depth_model.py](scripts/depth_model.py) — HRNet-inspired depth network, residual blocks, and multiscale fusion
- [spark_model.py](scripts/spark_model.py) — masked-image reconstruction model
- [dataset.py](scripts/dataset.py) — NYU Depth V2 loading and preprocessing
- [places_dataset.py](scripts/places_dataset.py) — Places365 image loading and preprocessing
- [pretrain.py](scripts/pretrain.py) — self-supervised pretraining and checkpointing
- [transfer.py](scripts/transfer.py) — transfer selected SparK encoder convolutional weights to the current depth model
- [transfer_config.py](scripts/transfer_config.py) — mapping between SparK and depth-model layers
- [train.py](scripts/train.py) — HRNet-inspired depth training from scratch and evaluation
- [spark_depth_train.py](scripts/spark_depth_train.py) — HRNet-inspired depth training with transferred encoder weights and separate learning rates
- [visualize.py](scripts/visualize.py) — earlier-model validation visualizations and comparisons (legacy checkpoints require the corresponding earlier network definition)
- [reconstruction.py](scripts/reconstruction.py) — 3D point-cloud reconstruction with camera intrinsics

**Note:** The scripts currently reference Google Colab/Drive dataset and checkpoint paths. Download the datasets separately and adjust the paths before running them. Model checkpoints and datasets are not included.

## References and Credits

- **Depth dataset:** [NYU Depth V2 — Silberman et al. (2012)](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
- **Pretraining dataset:** [Places: A 10 Million Image Database for Scene Recognition — Zhou et al. (2017)](https://doi.org/10.1109/TPAMI.2017.2723009)
- **Self-supervised pretraining inspiration:** [Designing BERT for Convolutional Networks: Sparse and Hierarchical Masked Modeling — Keyu Tian, Yi Jiang, Qishuai Diao, Chen Lin, Liwei Wang, and Zehuan Yuan (ICLR 2023)](https://arxiv.org/abs/2301.03580). [Official SparK implementation](https://github.com/keyu-tian/SparK).
- **Current architecture inspiration:** [Deep High-Resolution Representation Learning for Visual Recognition — Wang et al. (2019)](https://arxiv.org/abs/1908.07919)
- **Earlier architecture inspiration:** [U-Net — Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597)
- **Residual blocks:** [Deep Residual Learning for Image Recognition — He et al. (2016)](https://arxiv.org/abs/1512.03385)
