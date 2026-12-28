# Monocular Depth Estimation and 3D Reconstruction

An independent PyTorch computer vision project investigating **metric depth prediction from a single RGB image**, self-supervised convolutional pretraining, and RGB-D point-cloud reconstruction. The main model is a compact, custom **HRNet-inspired network** trained on NYU Depth V2. The project includes documented successes, unsuccessful ablations, and diagnostics of the model's remaining boundary-smoothing problem.

## Project summary

- **Best held-out validation MAE:** **0.6819 m**, from the SparK-initialized HRNet trained with AdamW and randomized cropping.
- **Dataset:** [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), using a scene-disjoint split of **1,145 training / 304 validation images**, resized to **240 × 320**.
- **Pretraining:** A SparK-inspired masked-reconstruction CNN trained on 30,000 indoor Places365 images; transferred convolutional weights initialize parts of the depth network. **No third-party pretrained model weights** are used.
- **3D reconstruction:** Uses supplied RGB-D images and camera intrinsics to generate colored point clouds. The example point clouds in this repository use **ground-truth depth**, not depth estimated by the network.
- **Current limitation:** Predictions capture coarse room layout but substantially smooth out object boundaries and underestimate large depth discontinuities.

## Architecture

The depth model is inspired by [HRNet](https://arxiv.org/abs/1908.07919), but is a smaller original implementation, **not a faithful HRNet reproduction**. A two-convolution stride-2 stem first reduces image resolution to 1/4. The network maintains four progressively introduced feature branches:

| Branch | Approximate resolution | Channels |
| --- | --- | ---: |
| 1 | 1/4 input | 32 |
| 2 | 1/8 input | 64 |
| 3 | 1/16 input | 128 |
| 4 | 1/32 input | 256 |

Three cross-resolution fusion modules align source-branch channels and spatial sizes before summing features into each target branch. Residual blocks further process each branch. The decoder upsamples branches 2–4 to branch 1, concatenates all four (**480 channels**), and applies **480 → 256 → 64 → 1** convolutions. Its 60 × 80 depth output is bilinearly resized to 240 × 320, followed by Softplus for positive depth.

A separate high-resolution decoder ablation added a 120 × 160 stem skip connection and refinement convolution. That variant performed worse and is **not** the selected architecture.

## Self-supervised pretraining

The pretraining experiment is inspired by [SparK](https://arxiv.org/abs/2301.03580) (*Designing BERT for Convolutional Networks: Sparse and Hierarchical Masked Modeling*). Of 30,000 selected Places365 indoor images, 27,000 were used for pretraining and 3,000 for validation. A 240 × 320 image contains 300 patches of 16 × 16 pixels, with 60% masked. The model reconstructs masked image content using a hierarchical decoder, with a loss over masked pixels.

Unlike the original SparK implementation, this project uses standard convolutions with masking reapplied throughout the encoder instead of sparse convolutions. It is a **SparK-inspired adaptation**, not an exact reproduction. Selected compatible convolutional weights transfer to the depth network; fusion layers, normalization parameters, and the depth decoder are trained separately.

## Training and loss functions

The best-performing run uses **AdamW (weight decay 0.01)**, batch size 8, two parameter-group learning rates (**1e-4 transferred / 1e-3 other**), and a learning-rate reduction by 10× after epoch 35. Random training augmentations include horizontal flips, brightness and contrast changes, and occasional random resized crops. Validation uses no augmentation. Best checkpoints are selected by **unweighted pixelwise validation MAE**.

The **best cropping baseline** combines depth-weighted L1 with horizontal and vertical finite-difference losses:

$$
\mathcal L_{\mathrm{baseline}} =
\frac{\sum_{p\in V}(1+d_p/5)|\hat d_p-d_p|}{\sum_{p\in V}(1+d_p/5)}
+5\left[
\mathrm{MAE}(\nabla_x\hat d,\nabla_xd)
+\mathrm{MAE}(\nabla_y\hat d,\nabla_yd)
\right].
$$

Here, $V$ contains valid positive finite depth pixels; each gradient term includes only pairs with **both** adjacent depth values valid.

A subsequent **edge-weighted gradient experiment** retained the same depth loss but weighted each gradient error using the corresponding ground-truth gradient magnitude:

$$
w(g)=1+2\min\left(\frac{|g|}{0.2},1\right),\qquad
\mathcal L_{\mathrm{weighted\ grad}}=
\frac{\sum_i w(g_i)|\hat g_i-g_i|}{\sum_i w(g_i)}.
$$

The current checked-in `scripts/spark_depth_train.py` includes this **later experimental loss**, not the original best-run loss. Its separate `newloss` checkpoint filenames should not be confused with the best `crop` checkpoint; model checkpoints are not included in the repository.

## Experimental results

All validation MAEs are in **meters**, evaluated on the **same 304 held-out images from unseen scenes**.

| Experiment | Best epoch | Validation MAE |
| --- | ---: | ---: |
| Original CNN, trained from scratch | — | 0.8999 m |
| Earlier CNN + SparK-inspired initialization | 43 | 0.7998 m |
| HRNet-inspired + SparK, Adam | 38 | 0.7373 m |
| HRNet-inspired + SparK, AdamW | 47 | 0.7262 m |
| **HRNet + SparK + AdamW + random cropping** | **47** | **0.6819 m (best)** |
| HRNet + cropping + high-resolution refinement | 46 | 0.7243 m |
| HRNet + cropping + edge-weighted gradient loss | 49 | 0.6984 m |

The best model reduces MAE by **24.2% relative to the original 0.8999 m CNN**, and by approximately **6.1% relative to the HRNet AdamW run without cropping**. These are comparisons between separate experimental runs, not seed-controlled causal estimates.

### Best cropping model: errors by depth

| Ground-truth depth | MAE |
| --- | ---: |
| 0–2 m | 0.5787 m |
| 2–4 m | 0.5131 m |
| 4–6 m | 0.9824 m |
| 6–10 m | 2.7354 m |

Training MAE at the best crop checkpoint was **0.3221 m**, versus **0.6819 m** on validation. Absolute metric depth is especially difficult for distant surfaces.

### Spatial-gradient and boundary diagnostics

The best cropping model's overall mean absolute gradient magnitude was only **35.1%** of ground truth horizontally and **47.1%** vertically. The discrepancy is substantially greater at strong ground-truth depth discontinuities (adjacent-pixel depth difference **≥ 0.2 m**):

| Strong-boundary metric | Training | Validation |
| --- | ---: | ---: |
| Horizontal predicted/actual gradient magnitude | 3.15% | 2.73% |
| Vertical predicted/actual gradient magnitude | 5.39% | 3.94% |
| Horizontal gradient MAE | 0.5051 | 0.5214 |
| Vertical gradient MAE | 0.4859 | 0.5074 |

The model's predictions remain very smooth even **on training images**. Allowing a 4-pixel localization tolerance increases validation matched-gradient ratios only to **2.75% horizontally** and **4.26% vertically**. This suggests the problem is not merely a small edge-position offset.

An oracle resolution diagnostic averaged **ground-truth** depth to 60 × 80 and bilinearly resized it back to 240 × 320. It yielded **0.0305 m** depth MAE and retained approximately **32.6% / 29.3%** of ground-truth gradient magnitude at strong horizontal/vertical boundaries. This shows that 60 × 80 resolution alone does not explain the learned model's smooth predictions; the oracle's depth MAE is **not** an achievable monocular-model benchmark, since it begins with ground truth.

### What the ablations showed

- **Random cropping helped:** validation MAE fell from **0.7262 to 0.6819 m**.
- **High-resolution refinement did not help:** validation MAE increased to **0.7243 m**, with worse mean gradient error.
- **Edge-weighted gradient supervision did not help overall:** MAE increased to **0.6984 m**. Strong-boundary gradient MAE improved by only **0.26% (X)** and **0.38% (Y)**, while non-boundary gradient MAE worsened by approximately **3.6–3.8%**. The extra weighting did not meaningfully recover object boundaries.

The evidence motivates future work on representation learning, spatial detail in decoding, and data/supervision quality rather than simply increasing gradient-loss weights.

## Latest qualitative validation figures

The ten figures below are the **most recent visualizations**, from the **edge-weighted gradient-loss HRNet** (best epoch **49**, validation MAE **0.6984 m**). **They are not from the best 0.6819 m cropping checkpoint.** Each triptych shows the RGB input, ground-truth depth, and predicted depth using the same fixed **0–10 m** color scale. The title *SparK Predicted Depth* refers to the SparK-initialized HRNet rather than the earlier CNN.

| Scene | RGB / ground truth / predicted depth |
| --- | --- |
| Meeting room | ![Edge-weighted HRNet meeting room depth prediction](results/hrnet_edge_01_meeting_room.webp) |
| Classroom / aquarium | ![Edge-weighted HRNet classroom depth prediction](results/hrnet_edge_02_classroom.webp) |
| Equipment room | ![Edge-weighted HRNet equipment room depth prediction](results/hrnet_edge_03_equipment_room.webp) |
| Green-screen room | ![Edge-weighted HRNet green-screen room depth prediction](results/hrnet_edge_04_green_screen.webp) |
| Office doorway | ![Edge-weighted HRNet office doorway depth prediction](results/hrnet_edge_05_office_doorway.webp) |
| Printer room | ![Edge-weighted HRNet printer room depth prediction](results/hrnet_edge_06_printer_room.webp) |
| Laboratory shelves | ![Edge-weighted HRNet laboratory shelves depth prediction](results/hrnet_edge_07_lab_shelves.webp) |
| Hallway | ![Edge-weighted HRNet hallway depth prediction](results/hrnet_edge_08_hallway.webp) |
| Office reception | ![Edge-weighted HRNet reception depth prediction](results/hrnet_edge_09_office_reception.webp) |
| Conference room | ![Edge-weighted HRNet conference room depth prediction](results/hrnet_edge_10_conference_room.webp) |

The figures illustrate persistent smoothing at chairs, door frames, furniture, and other depth discontinuities. They are qualitative illustrations, not a replacement for full-validation metrics.

### Earlier HRNet qualitative figures (Adam baseline)

These seven images are from the **earlier SparK-initialized HRNet trained with Adam** (epoch 38, validation MAE **0.7373 m**), and are retained for historical comparison. They are **not** from either the 0.6819 m cropping checkpoint or the later edge-weighted checkpoint.

| Scene | Earlier Adam HRNet |
| --- | --- |
| Conference room | ![Earlier Adam HRNet conference room depth estimate](results/hrnet_adam_01_conference_room.webp) |
| Office workroom | ![Earlier Adam HRNet office workroom depth estimate](results/hrnet_adam_02_office_workroom.webp) |
| Hallway | ![Earlier Adam HRNet hallway depth estimate](results/hrnet_adam_03_hallway.webp) |
| Laboratory shelves | ![Earlier Adam HRNet laboratory shelves depth estimate](results/hrnet_adam_04_laboratory_shelves.webp) |
| Printer room | ![Earlier Adam HRNet printer room depth estimate](results/hrnet_adam_05_printer_room.webp) |
| Reception area | ![Earlier Adam HRNet reception area depth estimate](results/hrnet_adam_06_reception_area.webp) |
| Green-screen room | ![Earlier Adam HRNet green-screen room depth estimate](results/hrnet_adam_07_green_screen_room.webp) |

## Earlier CNN experiments and RGB-D reconstruction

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

## Code and repository contents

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
