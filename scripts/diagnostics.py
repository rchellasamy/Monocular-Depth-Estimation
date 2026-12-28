

def spatial_gradient_calc(depth):
    return (
        depth[:, :, :, 1:] - depth[:, :, :, :-1],
        depth[:, :, 1:, :] - depth[:, :, :-1, :]
    )
    
def binning(x,y, depth, predicted_depth):

    mask = (depth >= x) & (depth < y) & torch.isfinite(depth)
    depth = depth[mask]
    predicted_depth = predicted_depth[mask]
    total_error += (predicted_depth[maks]-depth[mask]).abs().sum().item()
    total_pixels += mask.sum().item()

    print("For %s, %y: %s, total_pixels: ", x, y, total_error/total_pixels, total_pixels)

def evaluate(model, loader, device):
  model.eval()
  total_error = 0
  total_pixels = 0
  with torch.no_grad():
    for image,depth in iter(loader):
      image = image.to(device)
      depth = depth.to(device)
      predicted_depth = model(image)

      binning(0,2)
      binning(2,4)
      binning(4,6)
      binning(6,10)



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

val_dataset = Subset(dataset, val_indicies)

val_loader = DataLoader(val_dataset,batch_size=8,shuffle=False)


best_checkpoint = "/content/drive/MyDrive/Depth_Reconstruction/hrnet_spark_best_v1.pth"

if not os.path.exists(best_checkpoint):
  raise FileNotFoundError(best_checkpoint)

best = torch.load(best_checkpoint,map_location="cpu",weights_only=False)

model = DepthModel()
model.load_state_dict(best["model"])
model.eval()


with torch.no_grad():
  for img, depth in iter(val_loader):
    pred_depth = model(img)

    for i in range(img.shape[0]):
      plot(img[i], depth[i,0], pred_depth[i,0], "Spark")