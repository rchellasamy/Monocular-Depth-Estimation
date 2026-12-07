import numpy as np
import h5py
import matplotlib.pyplot as plt
import plotly.graph_objects as go

def load_data(path, idx):

  with h5py.File(path, "r") as img_ar:
      image = np.array(img_ar["images"][idx])
      depth = np.array(img_ar["depths"][idx])

  image = image.transpose(2, 1, 0)
  depth = depth.transpose(1, 0)

  return image, depth

def reconstruct(image, depth):
  img_3D = np.empty((image.shape[0], image.shape[1], 3))

  fx = 518.8579
  fy = 519.4696
  cx = 325.5824
  cy = 253.7362

  for v in range(image.shape[0]):
      for u in range(image.shape[1]):
          Z = depth[v, u]
          X = ((u - cx) * Z) / fx
          Y = ((v - cy) * Z) / fy

          img_3D[v, u] = [X, Y, Z]

  return img_3D

"""
img_3D[v, u, 0] = X
img_3D[v, u, 1] = Y
img_3D[v, u, 2] = Z
"""

path = '/content/drive/MyDrive/NYU_Depth_V2/nyu_depth_v2_labeled.mat'
idx = 0
image, depth = load_data(path, idx)

plt.imshow(image)
plt.axis("off")
plt.savefig("rgb.png", dpi=150, bbox_inches="tight")
plt.show()

print("image shape: %s, depth shape %s" % (image.shape, depth.shape))
img_3D = reconstruct(image, depth)
points = img_3D.reshape((img_3D.shape[0]*img_3D.shape[1],img_3D.shape[2]))
colors = image.reshape((image.shape[0]*image.shape[1],image.shape[2]))

valid = (np.isfinite(points[:,2])) & (points[:,2] > 0)

points = points[valid]
colors = colors[valid]

points = points[::20]
colors = colors[::20]

rgb_colors = []

for r,g,b in colors:
  rgb_colors.append("rgb(%s,%s,%s)" % (r,g,b))


print("number of points: ", len(colors))
print("number of colors: ", len(rgb_colors))
print("unique: ", len(np.unique(colors, axis = 0)))
print("sample colors: ", rgb_colors[100:105])

fig = go.Figure(data=[go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2], mode = "markers",marker = dict(size=5,color=rgb_colors))])
fig.update_layout(
    scene_camera=dict(
        eye=dict(x=0, y=0, z=-2),
        up=dict(x=0, y=-1, z=0)
    )
)
marker=dict(size=2, color=rgb_colors)
fig.show()


