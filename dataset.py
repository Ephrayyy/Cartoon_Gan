import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class CartoonDataset(Dataset):
    def __init__(self, raw_dir="data/raw", cartoon_dir="data/cartoon"):
        self.raw_dir = raw_dir
        self.cartoon_dir = cartoon_dir
        self.files = [
            f for f in os.listdir(raw_dir)
            if os.path.isfile(os.path.join(cartoon_dir, f))
        ]

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]

        raw_img = Image.open(os.path.join(self.raw_dir, filename)).convert("RGB")
        cartoon_img = Image.open(os.path.join(self.cartoon_dir, filename)).convert("RGB")

        raw_img = self.transform(raw_img)
        cartoon_img = self.transform(cartoon_img)

        return raw_img, cartoon_img