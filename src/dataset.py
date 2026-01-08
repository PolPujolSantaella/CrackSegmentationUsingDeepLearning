import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class CrackDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):

        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # Get list of image filenames
        self.images = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        
        # Load Image and Mask
        img_path = os.path.join(self.img_dir, self.images[idx])

        # Replace .jpg with .png for mask filenames
        mask_name = self.images[idx].replace(".jpg", ".png")
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Resize
        image = image.resize((256, 256), Image.BILINEAR)
        mask = mask.resize((256, 256), Image.NEAREST) # Nearest to avoid interpolating labels

        # Transformations
        if self.transform:
            image = self.transform(image)
        
        # Process Mask to Tensor
        mask = np.array(mask)
        mask[mask > 0] = 1.0 # Ensure mask is binary (0 = background, 1 = crack)
        mask = torch.from_numpy(mask).float().unsqueeze(0)

        return image, mask

