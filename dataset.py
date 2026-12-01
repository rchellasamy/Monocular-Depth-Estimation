import numpy as np
import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class NYUDataset(Dataset):
  def __init__(self):
    self.path = "/content/drive/MyDrive/NYU_Depth_V2/nyu_depth_v2_labeled.mat"

  def __len__(self):
    with h5py.File(self.path, "r") as f:
      return len(f["images"])

  def __getitem__(self,idx):
    with h5py.File(self.path,"r") as f:
      image = np.array(f["images"][idx])
      depth = np.array(f["depths"][idx])

    image = image.transpose((0,2,1))
    depth = depth.transpose((1,0))

    image = torch.from_numpy(image)
    depth = torch.from_numpy(depth)

    image = image.float() / 255.0

    image = image.unsqueeze(0)
    depth = depth.unsqueeze(0)
    depth = depth.unsqueeze(0)

    image = F.interpolate(image, scale_factor=0.5, mode="bilinear",align_corners=False)
    depth = F.interpolate(depth, scale_factor=0.5,mode="nearest")

    image = image.squeeze(0)
    depth = depth.squeeze(0)


    return (image,depth)

"""
change to float to match weights datatype
divide by 255.0 to normalize

add dim at 0 index (represents batch dim)
done because PyTorch expects it
"""

if __name__ == "__main__":
  dataset = NYUDataset()
  image, depth = dataset[0]

  print(len(dataset))
  print(image.shape)
  print(depth.shape)

  loader = DataLoader(dataset, batch_size=8, shuffle="True")

  image,depth = next(iter(loader))

  print(image.shape)
  print(depth.shape)

#iter(loader) creates an iterator which is an object that keeps track of where you are in a sequence
#next requests the next batch, first call gets the first batch
