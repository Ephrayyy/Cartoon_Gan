import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from model import Generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

G = Generator().to(device)
G.load_state_dict(torch.load("models/generator.pth", map_location=device))
G.eval()

img = Image.open("test.jpg").convert("RGB")
x = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    y = G(x)

save_image((y + 1) / 2, "outputs/result.png")
print("Saved to outputs/result.png")