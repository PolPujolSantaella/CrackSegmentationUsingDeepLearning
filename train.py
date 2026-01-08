import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from src.dataset import CrackDataset
from src.train import train_fn
from src.model import UNet

from src.utils import plot_training_history

# Hyperparameters
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
NUM_EPOCHS = 20
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256
MODEL_SAVE_PATH = "outputs/best_model.pth"

def train():
    # Transformations
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = CrackDataset(
        img_dir="data/train_img/",
        mask_dir="data/train_lab",
        transform=train_transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )

    # Initializations
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None

    # Training
    best_loss = float("inf")
    train_losses = []

    for epoch in range(NUM_EPOCHS):
        print(f"Epoch: {epoch+1}/{NUM_EPOCHS}")
        avg_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler)
        train_losses.append(avg_loss)

        # Save the best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Model saved to {MODEL_SAVE_PATH}")

    plot_training_history(train_losses)

if __name__ == "__main__":
    train()
