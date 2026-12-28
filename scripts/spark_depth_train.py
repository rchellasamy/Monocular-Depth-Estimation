import os
import torch
import h5py
import random
import math
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torch.optim.lr_scheduler import MultiStepLR
from dataset import NYUDataset
from depth_model import DepthModel
from transfer_config import layer_pairs


def plot(image, actual, predicted):
  fig, axes = plt.subplots(1, 3, figsize=(15, 4))

  axes[0].imshow(image.permute(1, 2, 0))
  axes[1].imshow(actual, cmap="viridis", vmin=0, vmax=10)
  axes[2].imshow(predicted, cmap="viridis", vmin=0, vmax=10)

  axes[0].set_title("RGB Input")
  axes[1].set_title("Actual Depth")
  axes[2].set_title("Predicted Depth")

  plt.tight_layout()
  plt.show()

  print("Actual range:", actual.min().item(), actual.max().item())
  print("Predicted range:", predicted.min().item(), predicted.max().item())

  print(actual[-40:, :].min().item())
  print(actual[-40:, :].max().item())

  print("Actual bottom std:", actual[-40:, :].std().item())
  print("Predicted bottom std:", predicted[-40:, :].std().item())

def spatial_gradient_calc(depth):
  """
  1: every column except for the first
  :-1 every column except for the last
  """

  return (depth[:,:,:,1:] - depth[:,:,:,:-1], depth[:,:,1:,:] - depth[:,:,:-1,:])

def evaluate(model, loader, device):
  model.eval()
  total_error = 0
  total_pixels = 0
  with torch.no_grad():
    for image,depth in iter(loader):
      image = image.to(device)
      depth = depth.to(device)
      predicted_depth = model(image)

      valid = (depth.isfinite()) & (depth > 0) #boolean array
      depth = depth[valid]
      predicted_depth = predicted_depth[valid]
      """
      accumulate the absolute error across all valid pixels and divide by the total number of valid pixels
      for batches with < 8 images to not be disproportionally represented
      old:
      loss = (predicted_depth-depth).abs().mean()
      total_loss += loss.item()
      """
      total_error += (predicted_depth-depth).abs().sum().item()
      total_pixels += valid.sum().item()

  return total_error/total_pixels

def val_vis(model, train_loader, val_loader, device):
  print("############# Validation Visualization ############")

  model.eval()

  print("Training MAE:", evaluate(model, train_loader, device))
  print("Validation MAE:", evaluate(model, val_loader, device))

  image, depth = next(iter(val_loader))

  with torch.no_grad():
      predicted_depth = model(image.to(device))

  for i in range(image.shape[0]):
    actual = depth[i,0]
    predicted = predicted_depth[i,0].cpu()
    plot(image[i],actual,predicted)



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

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
dataset_flips = NYUDataset(True,True,True,True)

train_dataset_aug = Subset(dataset, train_indicies)
train_dataset = Subset(dataset_flips, train_indicies)
val_dataset = Subset(dataset, val_indicies)

train_aug_loader = DataLoader(train_dataset_aug,batch_size=8,shuffle=False)
train_loader = DataLoader(train_dataset,batch_size=8,shuffle=True)
val_loader = DataLoader(val_dataset,batch_size=8,shuffle=False)
one_loader = DataLoader(Subset(train_dataset, [0]), batch_size=1, shuffle=False)
small_loader = DataLoader(Subset(train_dataset, range(10)), batch_size=10, shuffle=False)

model = DepthModel()
model = model.to(device)

pretrained_layers = set(layer_pairs.keys())

pretrained_params = []
new_params = []

for name, param in model.named_parameters():
    layer_name = name.rsplit(".", 1)[0]

    if layer_name in pretrained_layers:
        pretrained_params.append(param)
    else:
        new_params.append(param)


optimizer = torch.optim.AdamW([
  {"params": pretrained_params, "lr": 0.0001},
  {"params": new_params, "lr": 0.001}
  ],
  weight_decay=0.01
)

scheduler = MultiStepLR(optimizer, milestones=[35],gamma=0.1)
#paths 
init_path = "/content/drive/MyDrive/Depth_Reconstruction/hrnet_spark_init_v1.pth"
checkpoint_path = "/content/drive/MyDrive/Depth_Reconstruction/hrnet_spark_newloss_v1.pth"
best_path = "/content/drive/MyDrive/Depth_Reconstruction/hrnet_spark_newloss_best_v1.pth"

start_epoch = 0
epochs_no_improvement = 0
min_improve = 0.001
val_ref = float("inf")
val_lowest = float("inf")

if os.path.exists(checkpoint_path):
  checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

  model.load_state_dict(checkpoint["model"])
  optimizer.load_state_dict(checkpoint["optimizer"])
  start_epoch = checkpoint["epoch"]
  scheduler.load_state_dict(checkpoint["scheduler"])
  epochs_no_improvement = checkpoint["epochs_no_improvement"]
  val_ref = checkpoint["val_ref"]
else:
  checkpoint = torch.load(init_path, map_location=device, weights_only=True)
  model.load_state_dict(checkpoint["model"])

if os.path.exists(best_path):
  best = torch.load(best_path, map_location=device,weights_only=True)

  val_lowest = best["val_lowest"]

epochs_per_run = 50 - start_epoch
for i in range(start_epoch + 1, start_epoch + epochs_per_run + 1):
  print("Epoch: %s" % (i))
  model.train()
  total_loss = 0
  total_error = 0
  total_pixels  = 0
  for batch_idx, (image,depth) in enumerate(train_loader):
    image = image.to(device)
    depth = depth.to(device)

    predicted_depth = model(image)

    gx_actual, gy_actual = spatial_gradient_calc(depth)
    gx_pred, gy_pred = spatial_gradient_calc(predicted_depth)

    valid = (depth.isfinite()) & (depth > 0)
    gx_valid = valid[:,:,:,1:] & valid[:,:,:,:-1]
    gy_valid = valid[:,:,1:,:] & valid[:,:,:-1,:]

    depth = depth[valid]
    predicted_depth = predicted_depth[valid]

    """
    loss function
    """

    wi_list = 1+(depth/5)
    mae_loss = (wi_list*(predicted_depth-depth)).abs().mean()/(wi_list.mean())

    gx = gx_pred[gx_valid]-gx_actual[gx_valid]
    gy = gy_pred[gy_valid]-gy_actual[gy_valid]

    w_gx = 1 + 2*torch.clamp(gx_actual[gx_valid].abs()/0.2, max=1.0)
    w_gy = 1 + 2*torch.clamp(gy_actual[gy_valid].abs()/0.2, max=1.0)

    if i == 1 and batch_idx == 0:
      print("Mean horizontal weight:", w_gx.mean().item())
      print("Max-weight fraction:", (w_gx == 3).float().mean().item())
      print("Mean vertical weight:", w_gy.mean().item())
      print("Max-weight fraction (y):", (w_gy == 3).float().mean().item())

    gx_loss = (w_gx*gx.abs()).sum()/w_gx.sum()
    gy_loss = (w_gy*gy.abs()).sum()/w_gy.sum()

    spatial_loss = 5.0*(gx_loss+gy_loss)
    loss = mae_loss + spatial_loss
    total_loss += loss.item()

    """
    unweighted loss function, for comparison
    """
    total_error += (predicted_depth-depth).abs().sum().item()
    total_pixels += valid.sum().item()
    

    """
    zero gradients
    backpropogates
    update weights
    """

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  print("Training Loss (Weighted): ", total_loss/len(train_loader))
  print("Training Loss (Unweighted): %s" % (total_error/total_pixels))

  val_loss = evaluate(model, val_loader, device)
  print("Validation Loss: %s" % (val_loss))

  if val_loss <= val_ref-min_improve:
    epochs_no_improvement = 0
    val_ref = val_loss
  elif i > 35:
    epochs_no_improvement += 1


  if val_loss < val_lowest:
    val_lowest = val_loss
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": i, "val_lowest": val_loss}, best_path)

  scheduler.step()
  torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": i, "epochs_no_improvement" : epochs_no_improvement, "val_ref": val_ref}, checkpoint_path)
  
  if epochs_no_improvement >= 12:
    print("############# Early Stopping ############")
    break

# Best Model Evaluation

print("############# Best Model Evaluation ############")

best = torch.load(best_path,map_location=device,weights_only=True)

print("Best Epoch: %s" % (best["epoch"]))
print("Best Validation: %s" % (best["val_lowest"]))

best_model = DepthModel().to(device)
best_model.load_state_dict(best["model"])

val_vis(best_model, train_aug_loader, val_loader, device)

