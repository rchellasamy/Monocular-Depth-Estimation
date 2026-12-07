import torch
import torch.nn as nn
import torch.nn.functional as F

"""
inherits from nn.Module: 
provides functionality for 
tracking trainable parameters,
moving the network to a GPU, 
and managing training versus evaluation modes.
"""

class DepthModel(nn.Module):
  """
  __init__ called when instance of a class is created
  i.e model = DepthModel()
  used to define layers usually

  super().__init__() calls nn.Modules init

  self -> entire instance or object of the class
  """
  def __init__(self):
    super().__init__()

    self.conv1 = nn.Conv2d(3, 32, kernel_size=3,stride=1,padding=1)

    # self.conv2 = nn.Conv2d(32, 64, kernel_size=3,stride=2,padding=1)
    self.res_conv2_1 = nn.Conv2d(32, 64, kernel_size=3,stride=2,padding=1)
    self.res_conv2_2 = nn.Conv2d(64, 64, kernel_size=3,stride=1,padding=1)
  
    self.res_conv2_x = nn.Conv2d(32,64, kernel_size=1,stride=2,padding=0)

    # self.conv3 = nn.Conv2d(64, 128, kernel_size=3,stride=2,padding=1)
    self.res_conv3_1 = nn.Conv2d(64,128, kernel_size=3,stride=2,padding=1)
    self.res_conv3_2 = nn.Conv2d(128,128, kernel_size=3,stride=1,padding=1)

    self.res_conv3_x = nn.Conv2d(64,128, kernel_size=1,stride=2,padding=0)

    # self.conv4 = nn.Conv2d(128, 256, kernel_size=3,stride=2,padding=1)
    self.res_conv4_1 = nn.Conv2d(128,256, kernel_size=3,stride=2,padding=1)
    self.res_conv4_2 = nn.Conv2d(256,256,kernel_size=3,stride=1,padding=1)

    self.res_conv4_x = nn.Conv2d(128,256, kernel_size=1,stride=2,padding=0)

    # self.conv5 = nn.Conv2d(256, 512, kernel_size=3,stride=2,padding=1)
    self.res_conv5_1 = nn.Conv2d(256,512, kernel_size=3,stride=2,padding=1)
    self.res_conv5_2 = nn.Conv2d(512,512, kernel_size=3,stride=1,padding=1)
    
    self.res_conv5_x = nn.Conv2d(256,512, kernel_size=1,stride=2,padding=0)


    self.dec0_1 = nn.Conv2d(768, 256, kernel_size=3,stride=1,padding=1)
    self.dec0_2 = nn.Conv2d(256,256, kernel_size=3,stride=1,padding=1)

    self.dec1_1 = nn.Conv2d(384,128, kernel_size=3,stride=1,padding=1)
    self.dec1_2 = nn.Conv2d(128, 128, kernel_size=3,stride=1,padding=1)

    self.dec2_1 = nn.Conv2d(192,64, kernel_size=3,stride=1,padding=1)
    self.dec2_2 = nn.Conv2d(64,64, kernel_size=3,stride=1,padding=1)

    self.dec3_1 = nn.Conv2d(96,32, kernel_size=3,stride=1,padding=1)
    self.dec3_2 = nn.Conv2d(32,32, kernel_size=3,stride=1,padding=1)

    self.relu = nn.ReLU()

    self.depth_head = nn.Conv2d(32,1,kernel_size=1,stride=1,padding=0)

  def forward(self,x):
    #Encoder
    x = self.conv1(x)
    x = self.relu(x)

    skip1 = x
    residual1 = x

    #Res Block 1
    x = self.res_conv2_1(x)
    x = self.relu(x)
    x = self.res_conv2_2(x)
    residual1 = self.res_conv2_x(residual1)
    x = x + residual1
    x = self.relu(x)

    skip2 = x
    residual2 = x

    """
    x = self.conv2(x)
    x = self.relu(x)
    """

    #Res Block 2
    x = self.res_conv3_1(x)
    x = self.relu(x)
    x = self.res_conv3_2(x)
    residual2 = self.res_conv3_x(residual2)
    x = x + residual2
    x = self.relu(x)

    skip3 = x
    residual3 = x

    """
    x = self.conv3(x)
    x = self.relu(x)
    """

    #Res Block 3
    x = self.res_conv4_1(x)
    x = self.relu(x)
    x = self.res_conv4_2(x)
    residual3 = self.res_conv4_x(residual3)
    x = x + residual3
    x = self.relu(x)

    skip4 = x
    residual4 = x

    """
    x = self.conv4(x)
    x = self.relu(x)
    """

    #Res Block 4
    x = self.res_conv5_1(x)
    x = self.relu(x)
    x = self.res_conv5_2(x)
    residual4 = self.res_conv5_x(residual4)
    x = x + residual4
    x = self.relu(x)
    
    """
    x = self.conv5(x)
    x = self.relu(x)
    """

    #Decoder
    x = F.interpolate(x, scale_factor=2, mode="bilinear",align_corners=False)
    x = torch.cat((x,skip4),dim=1)
    x = self.dec0_1(x)
    x = self.relu(x)
    x = self.dec0_2(x)
    x = self.relu(x)
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    x = torch.cat((x,skip3),dim=1)
    x = self.dec1_1(x)
    x = self.relu(x)
    x = self.dec1_2(x)
    x = self.relu(x)
    x = F.interpolate(x, scale_factor=2,mode="bilinear",align_corners=False)
    x = torch.cat((x,skip2),dim=1)
    x = self.dec2_1(x)
    x = self.relu(x)
    x = self.dec2_2(x)
    x = self.relu(x)
    x = F.interpolate(x, scale_factor=2,mode="bilinear",align_corners=False)
    x = torch.cat((x,skip1),dim=1)
    x = self.dec3_1(x)
    x = self.relu(x)
    x = self.dec3_2(x)
    x = self.relu(x)

    x = self.depth_head(x)
    x = F.softplus(x)
    """
    softplus similar to relu bun instead of negative values = 0
    softplus is smooth and always produced positive values
    this is neccessary because if we use relu here to get rid
    of negative depth values during backpropogation the gradient 
    for those values will also be 0 giving no update

    
    scale_factor = 2 -> doubles height and width
    bilinear interpolation -> does bilinear interpolation to fill gaps
    align_corners -> true: [0,3.33,6.67,10] vs false: [0,2.5,7.5,10]
    x = F.interpolate(x, scale_factor=2, model="bilinear", align_corners=False)
    """

    return x

"""
model(x) = DepthModel.__call__(model,x) = DepthModel.forward(model,x)
self.conv1(x) = model.conv1(x) = model.conv1.__call__(x) = model.conv1.forward(x) does convolution
"""
if __name__ == "__main__":
  model = DepthModel()
  x = torch.randn(1,3,240,320)
  y = model(x)
  print(y.shape)
  print(y.min().item())
  print(y.max().item())
