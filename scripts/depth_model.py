import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Refactoring: What am I repeating, and what changes between repetitions?
"""

# residual block
class ResBlock(nn.Module):
  def __init__(self, in_channel, out_channel, stride=1):
    super().__init__();

    self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1)
    self.bn1 = nn.BatchNorm2d(out_channel)
    self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3,stride=1,padding=1)
    self.bn2 = nn.BatchNorm2d(out_channel)

    if (in_channel != out_channel) or (stride != 1):
      self.shortcut = nn.Sequential(
        nn.Conv2d(in_channel, out_channel, kernel_size=1,stride=stride,padding=0),
        nn.BatchNorm2d(out_channel)
      )
    else:
      self.shortcut = nn.Identity()

    self.relu = nn.ReLU()

  def forward(self, x):
    res = x
    x = self.conv1(x)
    x = self.bn1(x)
    x = self.relu(x)
    x = self.conv2(x)
    x = self.bn2(x)
    res = self.shortcut(res)
    x = x + res
    x = self.relu(x)


    return x

"""
given a channel size, and given a target channel size, 
match resolution size and channel size.
"""
class FusionTransform(nn.Module):
  def __init__(self, source_idx, target_idx, channels):
    super().__init__()
    self.s_idx = source_idx
    self.t_idx = target_idx

    if (source_idx > target_idx):
      self.transform = nn.Sequential(
        nn.Conv2d(channels[source_idx], channels[target_idx], kernel_size=3,stride=1,padding=1),
        nn.BatchNorm2d(channels[target_idx])
      )
    elif (source_idx == target_idx):
      self.transform = nn.Identity()
    else:
      layers = []
      for i in range(source_idx,target_idx):
        in_channel = channels[i]
        out_channel = channels[i+1]

        layers.append(nn.Conv2d(in_channel,out_channel,kernel_size=3,stride=2,padding=1))
        layers.append(nn.BatchNorm2d(out_channel))
        if (i != target_idx-1):
          layers.append(nn.ReLU())

      self.transform = nn.Sequential(*layers)

  def forward(self, x, target_size):

    x = self.transform(x)

    if (self.s_idx > self.t_idx):
      x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)

    return x

"""
after source branches have been transformed into compatible shapes, 
adds them together.
"""
class FusionModule(nn.Module):
  def __init__(self, channels):
    super().__init__()
    self.relu = nn.ReLU()
    self.fusions = nn.ModuleList()

    for i in range(len(channels)):
      partial_list = nn.ModuleList()
      for j in range(len(channels)):
        partial_list.append(FusionTransform(j,i,channels))
      
      self.fusions.append(partial_list)
    
  def forward(self, branches):
    new_branches = []
    for i in range(len(branches)):
      combined = 0
      target_size = branches[i].shape[-2:]

      for j in range(len(branches)):
        transformed = self.fusions[i][j](branches[j],target_size)
        combined = combined + transformed

      combined = self.relu(combined)
      new_branches.append(combined)

    return new_branches

class DepthModel(nn.Module):
  def __init__(self):
    super().__init__()

    self.stem = nn.Sequential(
      nn.Conv2d(3, 32, kernel_size=3,stride=2,padding=1),
      nn.BatchNorm2d(32),
      nn.ReLU(),
      nn.Conv2d(32, 32, kernel_size=3,stride=2,padding=1),
      nn.BatchNorm2d(32),
      nn.ReLU()
    )

    self.fusion1 = FusionModule([32,64])
    self.fusion2 = FusionModule([32,64,128])
    self.fusion3 = FusionModule([32,64,128,256])

    self.b1_res1 = ResBlock(32,32)
    self.b1_res2 = ResBlock(32,32)
    self.b1_res3 = ResBlock(32,32)

    # #### BRANCH 2 #### #
    
    self.b2_res1 = ResBlock(32,64,2)
    self.b2_res2 = ResBlock(64,64)
    self.b2_res3 = ResBlock(64,64)
    self.b2_res4 = ResBlock(64,64)

    # #### BRANCH 3 #### #
 
    self.b3_res1 = ResBlock(64,128,2)
    self.b3_res2 = ResBlock(128,128)
    self.b3_res3 = ResBlock(128,128)

    # #### BRANCH 4 #### #

    self.b4_res1 = ResBlock(128,256,2)
    self.b4_res2 = ResBlock(256,256)

    #Decoder

    self.dec_up480to256 = nn.Conv2d(480,256,kernel_size=3,stride=1,padding=1)

    self.dec_up256to64 = nn.Conv2d(256,64,kernel_size=3,stride=1,padding=1)

    self.depth_head = nn.Conv2d(64,1,kernel_size=1,stride=1,padding=0)

    self.relu = nn.ReLU()
    self.softplus = nn.Softplus()


  def forward(self,x):
    #Encoder
    b1 = self.stem(x)

    # ############ FIRST LAYER ############ #

    b2 = self.b2_res1(b1)

    b1,b2 = self.fusion1([b1,b2])
    b1 = self.b1_res1(b1)
    b2 = self.b2_res2(b2)

    # ############ SECOND LAYER ############ #

    b3 = self.b3_res1(b2)

    b1,b2,b3 = self.fusion2([b1,b2,b3])
    b1 = self.b1_res2(b1)
    b2 = self.b2_res3(b2)
    b3 = self.b3_res2(b3)

    # ############ THIRD LAYER ############ #

    b4 = self.b4_res1(b3)

    b1,b2,b3,b4 = self.fusion3([b1,b2,b3,b4])
    b1 = self.b1_res3(b1)
    b2 = self.b2_res4(b2)
    b3 = self.b3_res3(b3)
    b4 = self.b4_res2(b4)

    #Decoder

    b2 = F.interpolate(b2,size=b1.shape[-2:],mode="bilinear",align_corners=False)
    b3 = F.interpolate(b3,size=b1.shape[-2:],mode="bilinear",align_corners=False)
    b4 = F.interpolate(b4,size=b1.shape[-2:],mode="bilinear",align_corners=False)

    final = torch.cat((b1,b2,b3,b4),dim=1)

    final = self.dec_up480to256(final)
    final = self.relu(final)
    final = self.dec_up256to64(final)
    final = self.relu(final)

    final = self.depth_head(final)
    final = F.interpolate(final,size=x.shape[-2:],mode="bilinear",align_corners=False)

    final = self.softplus(final)
    
    return final


if __name__ == "__main__":

  model = DepthModel()
  x = torch.randn(2, 3, 240, 320)

  y = model(x)
  print(y.shape)
  
