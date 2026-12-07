import os
import torch
from spark_model import SparkModel
from depth_model import DepthModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

sm = SparkModel()
dm = DepthModel()

sm.to(device)
dm.to(device)

sm_path = "/content/drive/MyDrive/Depth_Reconstruction/spark_best_v1.pth"
if not os.path.exists(sm_path):
  raise FileNotFoundError(sm_path)

sm_checkpoint = torch.load(sm_path, map_location=device, weights_only=True)
sm.load_state_dict(sm_checkpoint["model"])

layer_pairs = {
    #first conv
    "conv1": "conv1",

    # res block 1
    "res_conv2_1": "res1_conv1", "res_conv2_2": "res1_conv2", "res_conv2_x": "res1_skip",

    # res block 2
    "res_conv3_1": "res2_conv1", "res_conv3_2": "res2_conv2", "res_conv3_x": "res2_skip",

    # res block 3
    "res_conv4_1": "res3_conv1", "res_conv4_2": "res3_conv2", "res_conv4_x": "res3_skip",

    # res block 4
    "res_conv5_1": "res4_conv1", "res_conv5_2": "res4_conv2", "res_conv5_x": "res4_skip"
}


for depth_layer, spark_layer in layer_pairs.items():
  depth_layer = getattr(dm, depth_layer)
  spark_layer = getattr(sm, spark_layer)

  depth_layer.load_state_dict(spark_layer.state_dict())

  print(torch.equal(depth_layer.weight,spark_layer.weight))
  print(torch.equal(depth_layer.bias,spark_layer.bias))


dm_path = "/content/drive/MyDrive/Depth_Reconstruction/depth_spark_init_v1.pth"

torch.save({"model": dm.state_dict()}, dm_path)
  










