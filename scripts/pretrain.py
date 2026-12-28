import torch
import time
import os
from torch.utils.data import random_split
from pathlib import Path
from places_dataset import PlacesDataset
from torch.utils.data import DataLoader
from spark_model import SparkModel



destination_directory = Path("/content/places365_indoor_30k")

dataset = PlacesDataset(destination_directory)


t_set, v_set = random_split(dataset, [27000,3000], generator=torch.Generator().manual_seed(42))

t_gen = torch.Generator()
t_load = DataLoader(t_set,batch_size=8,shuffle=True,generator=t_gen)
v_load = DataLoader(v_set,batch_size=8,shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


model = SparkModel()
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.05)




#paths 
checkpoint_path = "/content/drive/MyDrive/Depth_Reconstruction/spark_v1.pth"
best_path = "/content/drive/MyDrive/Depth_Reconstruction/spark_best_v1.pth"

start_epoch = 1
start_batch = 0
val_lowest = float("inf")

if os.path.exists(checkpoint_path):
  checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
  model.load_state_dict(checkpoint["model"])
  optimizer.load_state_dict(checkpoint["optimizer"])
  start_epoch = checkpoint["epoch"]
  start_batch = checkpoint.get("next_batch_idx", 0)

if os.path.exists(best_path):
  best = torch.load(best_path, map_location=device,weights_only=True)
  val_lowest = best["val_lowest"]

epochs = 3
start = time.perf_counter()
for epoch in range(start_epoch, start_epoch + epochs):
  print("Current Epoch: %s" % (epoch))
  t_gen.manual_seed(42+epoch)
  # ############## TRAIN LOOP ############### #
  t_total, t_count = 0,0
  model.train()
  for batch_idx, img in enumerate(t_load):
    if (epoch == start_epoch) and (batch_idx < start_batch):
      continue
    img = img.to(device)

    pred_img, mask = model(img)

    loss = model.reconstruction_loss(img, pred_img, mask)
    t_total += loss.item()
    t_count += 1

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if ((batch_idx+1) % 100 == 0):
      torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "next_batch_idx": batch_idx+1}, checkpoint_path + ".tmp")
      os.replace(checkpoint_path+".tmp", checkpoint_path)

  t_loss = (t_total/t_count)
  print("Average Train Loss: %s" % t_loss)

  # ############## VAL LOOP ############### #
  val_total, val_count = 0, 0
  model.eval()
  with torch.no_grad():
    for batch_idx, img in enumerate(v_load):
      img = img.to(device)
      pred_img, mask = model(img)
      loss = model.reconstruction_loss(img,pred_img,mask)
      val_total += loss.item()
      val_count += 1
  val_loss = (val_total/val_count)
  print("Average Val Loss: %s" % val_loss)

  if val_loss < val_lowest:
    val_lowest = val_loss
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "val_lowest": val_loss}, best_path+".tmp")
    os.replace(best_path+".tmp", best_path)
  torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch+1, "next_batch_idx": 0}, checkpoint_path+".tmp")
  os.replace(checkpoint_path+".tmp", checkpoint_path)


if device.type == "cuda":
    torch.cuda.synchronize()
elapsed = time.perf_counter() - start
print("Elapsed seconds:", elapsed)





print(len(t_set))
print(len(v_set))