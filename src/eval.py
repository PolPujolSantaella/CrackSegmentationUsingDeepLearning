import torch
import numpy as np
from torch.utils.data import DataLoader
from src.dataset import CrackDataset
from src.model import UNet
import torchvision.transforms as transform

def calculate_metrics(pred, target, threshold=0.5):

    # Binary (0 or 1)
    pred = (torch.sigmoid(pred) > threshold).float()

    # Accuracy
    correct = (pred == target).sum().item()
    total = target.numel()
    accuracy = correct / total

    # IoU (Jaccard Index) e F1-Score (Dice)
    intersection = (pred * target).sum().item()
    union = (pred + target).sum().item() - intersection

    iou = (intersection + 1e-6) / (union + 1e-6) # 1e-6 para evitar división por cero
    f1 = (2 * intersection + 1e-6) / (pred.sum().item() + target.sum().item() + 1e-6)
    
    return accuracy, iou, f1