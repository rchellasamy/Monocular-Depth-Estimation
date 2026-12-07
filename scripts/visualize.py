import os
import torch
import math
import h5py
import random
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from dataset import NYUDataset
from depth_model import DepthModel



def plot(image, actual, predicted, model_name):
  fig, axes = plt.subplots(1, 3, figsize=(15, 4))

  axes[0].imshow(image.permute(1, 2, 0))
  axes[1].imshow(actual, cmap="viridis", vmin=0, vmax=10)
  axes[2].imshow(predicted, cmap="viridis", vmin=0, vmax=10)

  axes[0].set_title("RGB Input")
  axes[1].set_title("Actual Depth")
  axes[2].set_title("%s Predicted Depth" % model_name)

  plt.tight_layout()
  plt.show()

  valid = (actual.isfinite()) & (actual > 0)
  gx_valid = valid[:,1:] & valid[:,:-1]
  gy_valid = valid[1:,:] & valid[:-1,:]

  """
  a_tensor_x	Actual horizontal gradients	(240, 319)
  a_tensor_y	Actual vertical gradients	(239, 320)
  p_tensor_x	Predicted horizontal gradients	(240, 319)
  p_tensor_y	Predicted vertical gradients	(239, 320)
  """
  a_tensor_x = (actual[:,1:] - actual[:,:-1])
  a_tensor_y = (actual[1:,:] - actual[:-1,:])
  
  p_tensor_x = (predicted[:,1:] - predicted[:,:-1])
  p_tensor_y  = (predicted[1:,:] - predicted[:-1,:])

  actual_grad_x = a_tensor_x.abs()[gx_valid].mean()
  actual_grad_y = a_tensor_y.abs()[gy_valid].mean()
  
  predicted_grad_x = p_tensor_x.abs()[gx_valid].mean()
  predicted_grad_y = p_tensor_y.abs()[gy_valid].mean()

  gx_loss = (a_tensor_x-p_tensor_x)[gx_valid].abs().mean()
  gy_loss = (a_tensor_y-p_tensor_y)[gy_valid].abs().mean()

  actual = actual[valid]
  predicted = predicted[valid]

  print("Ground-Truth Depth Map | min: %s, max: %s, mean: %s, std: %s, spg_x: %s, spg_y: %s" % (
    actual.min().item(), 
    actual.max().item(), 
    actual.mean().item(), 
    actual.std().item(),
    actual_grad_x, 
    actual_grad_y,
    ))
  print("%s Predicted Depth Map | min: %s, max: %s, mean: %s, std: %s, spg_x: %s, spg_y: %s" % (
    model_name,
    predicted.min().item(), 
    predicted.max().item(), 
    predicted.mean().item(), 
    predicted.std().item(),
    predicted_grad_x,
    predicted_grad_y,
  ))

  print("MAE: %s" % ((predicted-actual).abs().mean().item()))
  print("Gradient Loss | gx_loss: %s, gy_loss: %s" % (gx_loss.item(), gy_loss.item()))
"""
creating dataset of validation images
"""

scene_names = []
path = "/content/drive/MyDrive/NYU_Depth_V2/nyu_depth_v2_labeled.mat"
with h5py.File(path, "r") as f:
  scenes = f["scenes"][0]
  for i in range(len(scenes)):
    scene_names.append("".join(chr(c) for c in f[scenes[i]][:].flatten()))

unique_scenes = sorted(set(scene_names))
rng = random.Random(42)
rng.shuffle(unique_scenes)

train_scenes = unique_scenes[0:math.floor(len(unique_scenes)*0.8)]
val_scenes = unique_scenes[math.floor(len(unique_scenes)*0.8):]

train_indicies = []
val_indicies = []
for i, name in enumerate(scene_names):
  if name in train_scenes:
    train_indicies.append(i)
  else:
    val_indicies.append(i)


dataset = NYUDataset()

img_dataset = Subset(dataset, val_indicies[:10])
img_load = DataLoader(img_dataset, batch_size=10, shuffle=False)


"""
loading model
"""
best_checkpoint = "/content/drive/MyDrive/Depth_Reconstruction/depth_spark_best_v1.pth"

if not os.path.exists(best_checkpoint):
  raise FileNotFoundError(best_checkpoint)

best = torch.load(best_checkpoint,map_location="cpu",weights_only=False)

model = DepthModel()
model.load_state_dict(best["model"])
model.eval()

original_checkpoint = "/content/drive/MyDrive/Depth_Reconstruction/trash_paths/best_v7.pth"
original = torch.load(original_checkpoint, map_location="cpu", weights_only=False)
original_model = DepthModel()
original_model.load_state_dict(original["model"])
original_model.eval()

"""
plotting
"""
with torch.no_grad():
  for img, depth in iter(img_load):
    pred_depth = model(img)
    ori_pred_depth = original_model(img)

    for i in range(img.shape[0]):
      plot(img[i], depth[i,0], pred_depth[i,0], "Spark")
      plot(img[i], depth[i,0], ori_pred_depth[i,0], "Original")

