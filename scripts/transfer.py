import os
import torch
from spark_model import SparkModel
from depth_model import DepthModel
from transfer_config import layer_pairs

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


for depth_name, spark_name in layer_pairs.items():
  depth_layer = dm.get_submodule(depth_name)
  spark_layer = sm.get_submodule(spark_name)

  depth_layer.load_state_dict(spark_layer.state_dict())

  print(torch.equal(depth_layer.weight,spark_layer.weight))
  print(torch.equal(depth_layer.bias,spark_layer.bias))


dm_path = "/content/drive/MyDrive/Depth_Reconstruction/hrnet_spark_init_v1.pth"

torch.save({"model": dm.state_dict()}, dm_path)
  










