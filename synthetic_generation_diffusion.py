import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
IMG_SIZE = 48
data_dir = "/glade/campaign/univ/uerf0005/scratch/RRP/rippleData/ripple/"

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),  # resize patches
    transforms.ToTensor(),
])

class RippleDataset(Dataset):
    def __init__(self, root, transform=None):
        self.files = []
        for subdir, _, fnames in os.walk(root):
            for f in fnames:
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.files.append(os.path.join(subdir, f))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("L")
        if self.transform:
            img = self.transform(img)
        return img

dataset = RippleDataset(data_dir, transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
print(f"Loaded {len(dataset)} images")

import torch
from diffusers import UNet2DModel, DDPMScheduler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet2DModel(
    sample_size=IMG_SIZE,  # ripple patch size
    in_channels=1,   # grayscale
    out_channels=1,
    layers_per_block=2,
    block_out_channels=(64, 128, 128),
    down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D"),
).to(device)

scheduler = DDPMScheduler(num_train_timesteps=1000)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

import torch.nn.functional as F
from tqdm import tqdm

epochs = 50

for epoch in range(epochs):
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
    for imgs in pbar:
        imgs = imgs.to(device)
        noise = torch.randn_like(imgs)
        timesteps = torch.randint(0, scheduler.num_train_timesteps, (imgs.shape[0],), device=device).long()
        
        noisy_imgs = scheduler.add_noise(imgs, noise, timesteps)
        noise_pred = model(noisy_imgs, timesteps).sample
        
        loss = F.mse_loss(noise_pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        pbar.set_postfix(loss=loss.item())

from diffusers import DDPMPipeline
import matplotlib.pyplot as plt

torch.save(model.state_dict(), "ripple_ddpm.pth")

pipeline = DDPMPipeline(unet=model, scheduler=scheduler).to(device)
samples = pipeline(batch_size=8).images  # generates 8 synthetic ripple crops

for i, img in enumerate(samples):
    img.save(f"syntheticRippleData/synthetic_ripple_{i}.png")

# quick visualization
plt.figure(figsize=(8,2))
for i, img in enumerate(samples):
    plt.subplot(1,8,i+1)
    plt.imshow(img, cmap="gray")
    plt.axis("off")
plt.show()
