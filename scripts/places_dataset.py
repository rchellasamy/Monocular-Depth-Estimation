import zipfile
import json
from pathlib import Path
from PIL import Image
from io import BytesIO
from torchvision import transforms
from torch.utils.data import Dataset
from torch.utils.data import DataLoader



class PlacesDataset(Dataset):

  def __init__(self, directory):
    super().__init__()

    self.images = []
    self.data_dir = Path(directory)
    self.transform = transforms.Compose([
      transforms.Resize((320, 320)),
      transforms.CenterCrop((240,320)),
      transforms.ToTensor()
    ])




    with open(self.data_dir / "manifest.json", "r") as f:
      manifest = json.load(f)
      for i in range(len(manifest["archives"])):
        zip_name = manifest["archives"][i]["filename"]
        zip_path = self.data_dir / zip_name

        with zipfile.ZipFile(zip_path, "r") as zf:
          metadata = json.loads(zf.read("metadata.json"))
        
        for path in metadata["images"]:
          self.images.append((zip_name, path["archive_path"]))

  def __len__(self):
    return len(self.images)

  def __getitem__(self, idx):
    z_name, img_path = self.images[idx]
    z_path = self.data_dir / z_name
    with zipfile.ZipFile(z_path, "r") as zf:
      img_bytes = zf.read(img_path)

    img = Image.open(BytesIO(img_bytes)).convert("RGB")

    img = self.transform(img)

    return img
    

# ######################## TESTING ######################## #

if __name__ == "__main__":

  destination_directory = Path("/content/places365_indoor_30k")

  dataset = PlacesDataset(destination_directory)

  places_loader = DataLoader(dataset, batch_size=8, shuffle=True)

  img_batch = next(iter(places_loader))

  print(img_batch.shape)
  print(len(dataset))
