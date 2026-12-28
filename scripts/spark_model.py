from os import truncate
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



class SparkModel(nn.Module):

  def __init__(self):
    super().__init__()

    self.conv1 = nn.Conv2d(3, 32, kernel_size=3,stride=1,padding=1)
    self.relu = nn.ReLU()

    self.res1_conv1 = nn.Conv2d(32, 64, kernel_size=3,stride=2,padding=1)
    self.res1_conv2 = nn.Conv2d(64, 64, kernel_size=3,stride=1,padding=1)
    self.res1_skip = nn.Conv2d(32, 64, kernel_size=1,stride=2,padding=0)

    self.res2_conv1 = nn.Conv2d(64,128, kernel_size=3,stride=2,padding=1)
    self.res2_conv2 = nn.Conv2d(128,128, kernel_size=3,stride=1,padding=1)
    self.res2_skip = nn.Conv2d(64,128, kernel_size=1,stride=2,padding=0)

    self.res3_conv1 = nn.Conv2d(128,256, kernel_size=3,stride=2,padding=1)
    self.res3_conv2 = nn.Conv2d(256,256,kernel_size=3,stride=1,padding=1)
    self.res3_skip = nn.Conv2d(128,256, kernel_size=1,stride=2,padding=0)

    self.res4_conv1 = nn.Conv2d(256,512, kernel_size=3,stride=2,padding=1)
    self.res4_conv2 = nn.Conv2d(512,512, kernel_size=3,stride=1,padding=1)
    self.res4_skip = nn.Conv2d(256,512, kernel_size=1,stride=2,padding=0)

    self.dec1_conv1 = nn.Conv2d(512,256,kernel_size=3,stride=1,padding=1)
    self.dec1_conv2 = nn.Conv2d(256,256,kernel_size=3,stride=1,padding=1)
    self.dec1_bn1 = nn.BatchNorm2d(256)
    self.dec1_bn2 = nn.BatchNorm2d(256)

    self.dec2_conv1 = nn.Conv2d(256,128,kernel_size=3,stride=1,padding=1)
    self.dec2_conv2 = nn.Conv2d(128,128,kernel_size=3,stride=1,padding=1)
    self.dec2_bn1 = nn.BatchNorm2d(128)
    self.dec2_bn2 = nn.BatchNorm2d(128)

    self.dec3_conv1 = nn.Conv2d(128,64,kernel_size=3,stride=1,padding=1)
    self.dec3_conv2 = nn.Conv2d(64,64,kernel_size=3,stride=1,padding=1)
    self.dec3_bn1 = nn.BatchNorm2d(64)
    self.dec3_bn2 = nn.BatchNorm2d(64)

    self.dec4_conv1 = nn.Conv2d(64,32,kernel_size=3,stride=1,padding=1)
    self.dec4_conv2 = nn.Conv2d(32,32,kernel_size=3,stride=1,padding=1)
    self.dec4_bn1 = nn.BatchNorm2d(32)
    self.dec4_bn2 = nn.BatchNorm2d(32)

    self.proj1 = nn.Conv2d(256,256,kernel_size=3,stride=1,padding=1)
    self.proj2= nn.Conv2d(128,128,kernel_size=3,stride=1,padding=1)
    self.proj3 = nn.Conv2d(64,64,kernel_size=3,stride=1,padding=1)


    self.rgb_head = nn.Conv2d(32,3,kernel_size=1,stride=1,padding=0)

    """
    shape (1,512,1,1), nn.Parameter -> registers as a trainable parameter of model
    torch.randn -> initilizes random values from normal distribution, 0.02 makes them small
    """
    self.tokens = nn.ParameterList([
      nn.Parameter(torch.randn(1,64,1,1)*0.02),
      nn.Parameter(torch.randn(1,128,1,1)*0.02),
      nn.Parameter(torch.randn(1,256,1,1)*0.02),
      nn.Parameter(torch.randn(1,512,1,1)*0.02),
    ])

  """
  Create a mask for self-supervised learning, 16x16 patches
  means 300 patches in total for 240x320 image, 240/16 = 15
  320/16 = 20 so returns (B,1,15,20)
  """
  def mask(self, batch_size,device):
    
    # select 120 top scores for each image and return their indicies
    scores = torch.rand(batch_size,300,device=device) #300 patches
    top = scores.topk(120, dim=1).indices #topk returns values, indicies

    #Write True into Top indicies
    arr_mask = torch.zeros(batch_size,300,dtype=torch.bool,device=device)
    arr_mask.scatter_(1, top, True) #set values to what you want

    #view changes the shape to anything you want
    return arr_mask.view(batch_size,1,15,20)

  """
  Change the mask from ex. (B,1,15,20) -> (B,1,240,320)
  then we can element wise multiply to mask entire patches
  of the image and return image.
  """
  def apply_mask(self, image, mask):
    """
    repeat_interleave -> just takes a value and repeats it
    for the specified number of times before going to the 
    next number and doing it again
    """
    expanded_mask = self.expansion(image, mask)

    return image*expanded_mask

  """
  We need to make the masking usable for all sizes of the feature maps
  """
  def expansion(self, features, mask):
    features_height, features_width = features.shape[-2:]
    mask_height, mask_width = mask.shape[-2:]

    expand_height = features_height // mask_height
    expand_width = features_width // mask_width

    expanded_mask = mask.repeat_interleave(expand_height,dim=2)
    expanded_mask = expanded_mask.repeat_interleave(expand_width,dim=3)

    return expanded_mask

  """
  For a given feature map, set visible positions to values from feature map,
  set masked positions to values from mask token
  """
  def densify(self, idx, features, mask):
    expanded_mask = self.expansion(features, mask)

    return torch.where(expanded_mask, features, self.tokens[idx])

  """
  Normalizes across each patch, used on image for loss function
  i.e. pred_img - normalized image
  """
  def normalize_patches(self, img):
    patches = F.unfold(img, kernel_size=16, stride=16)
    means = patches.mean(dim=1,keepdim=True)
    var = patches.var(dim=1,keepdim=True,unbiased=False)
    patches = (patches-means)/torch.sqrt(var+(10**-6))
    img = F.fold(patches,output_size=(240,320),kernel_size=16,stride=16)
    return img

  """
  predicted image - normalized ground truth image only at 
  masked positions
  """
  def reconstruction_loss(self, img, pred_img, mask):
    expanded_mask = self.expansion(img, mask)
    inv_mask = ~expanded_mask
    sqr_diff = (pred_img-self.normalize_patches(img))**2

    
    # (B,1,240,320) -> (B,3,240,320) so that they match
    
    expanded = inv_mask.expand_as(sqr_diff)

    sqr_diff = sqr_diff[expanded]
    return sqr_diff.mean()

  '''
  Encoder(skip connections, residual connections) -> Decoder(batch norm, projection)
  # processes one batch at a time ex. (8,3,240,320)
  '''
  def forward(self,x):

    # ######################## ENCODER ######################## #
    mask = self.mask(x.shape[0],x.device)
    x = self.apply_mask(x, mask)
    x = self.conv1(x)
    x = self.relu(x)
    x = self.apply_mask(x, mask)

    # res block 1
    res1 = x
    x = self.res1_conv1(x)
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    x = self.res1_conv2(x)
    x = self.apply_mask(x, mask)
    res1 = self.res1_skip(res1)
    x = x + res1
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    skip1 = x

    # res block 2
    res2 = x
    x = self.res2_conv1(x)
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    x = self.res2_conv2(x)
    x = self.apply_mask(x, mask)
    res2 = self.res2_skip(res2)
    x = x + res2
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    skip2 = x

    # res block 3
    res3 = x
    x = self.res3_conv1(x)
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    x = self.res3_conv2(x)
    x = self.apply_mask(x, mask)
    res3 = self.res3_skip(res3)
    x = x + res3
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    skip3 = x

    # res block 4
    res4 = x
    x = self.res4_conv1(x)
    x = self.relu(x)
    x = self.apply_mask(x, mask)
    x = self.res4_conv2(x)
    x = self.apply_mask(x, mask)
    res4 = self.res4_skip(res4)
    x = x + res4
    x = self.relu(x)
    x = self.apply_mask(x, mask)

    # ######################## DECODER ######################## #
    
    # skip block 1
    x = self.densify(3, x, mask)
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    x = self.dec1_conv1(x)
    x = self.dec1_bn1(x)
    x = self.relu(x)
    x = self.dec1_conv2(x)
    x = self.dec1_bn2(x)

    skip3 = self.densify(2, skip3, mask)
    skip3 = self.proj1(skip3)
    x = x + skip3

    # skip block 2
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    x = self.dec2_conv1(x)
    x = self.dec2_bn1(x)
    x = self.relu(x)
    x = self.dec2_conv2(x)
    x = self.dec2_bn2(x)

    skip2 = self.densify(1, skip2, mask)
    skip2 = self.proj2(skip2)
    x = x + skip2

    # skip block 3
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    x = self.dec3_conv1(x)
    x = self.dec3_bn1(x)
    x = self.relu(x)
    x = self.dec3_conv2(x)
    x = self.dec3_bn2(x)

    skip1 = self.densify(0, skip1, mask)
    skip1 = self.proj3(skip1)
    x = x + skip1

    # skip block 4
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    x = self.dec4_conv1(x)
    x = self.dec4_bn1(x)
    x = self.relu(x)
    x = self.dec4_conv2(x)
    x = self.dec4_bn2(x)

    x = self.rgb_head(x)

    return x, mask

# ################################### TEST CODE ################################ #

if __name__ == "__main__":
  model = SparkModel()
  model.train()

  image = torch.rand(2, 3, 240, 320)

  # Test patch normalization
  normalized = model.normalize_patches(image)
  patches = F.unfold(normalized, kernel_size=16, stride=16)

  means = patches.mean(dim=1)
  variances = patches.var(dim=1, unbiased=False)

  assert torch.allclose(means, torch.zeros_like(means), atol=1e-5)
  assert torch.allclose(variances, torch.ones_like(variances), atol=1e-4)

  print("Patch normalization passed!")

  # Test masked reconstruction loss
  pred, mask = model(image)
  loss = model.reconstruction_loss(image, pred, mask)

  visible = model.expansion(image, mask).expand_as(pred)

  modified_pred = pred.detach().clone()
  modified_pred[visible] += 100

  modified_loss = model.reconstruction_loss(image, modified_pred, mask)

  assert torch.allclose(loss.detach(), modified_loss, atol=1e-5)

  print("Masked-only loss test passed!")

  # Test backpropagation using actual reconstruction loss
  model.zero_grad()
  loss.backward()

  parameters = {
      "Encoder": model.conv1.weight,
      "Deep encoder": model.res4_conv2.weight,
      "Decoder": model.dec1_conv1.weight,
      "Projection": model.proj1.weight,
      "Mask token": model.tokens[3],
      "RGB head": model.rgb_head.weight,
  }

  for name, parameter in parameters.items():
      assert parameter.grad is not None, f"No gradient for {name}"
      assert torch.isfinite(parameter.grad).all(), f"Invalid gradient for {name}"
      print(f"{name}: {parameter.grad.norm().item():.6f}")

  print("All final tests passed!")