import torch
import numpy as np
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from src.dataset import CrackDataset
from src.model import UNet
from src.eval import calculate_metrics
from src.utils import visualize_predictions

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def test():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_ds = CrackDataset("data/test_img/", "data/test_lab/", transform=transform)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load("outputs/best_model.pth", map_location=DEVICE))
    model.eval()
    
    metrics = {"acc": [], "iou": [], "f1": []}
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = model(x)
            
            acc, iou, f1 = calculate_metrics(preds, y)
            metrics["acc"].append(acc)
            metrics["iou"].append(iou)
            metrics["f1"].append(f1)
            
    print(f"--- RESULTADOS FINALES ---")
    print(f"Accuracy: {np.mean(metrics['acc']):.4f}")
    print(f"IoU (Jaccard): {np.mean(metrics['iou']):.4f}")
    print(f"F1-Score: {np.mean(metrics['f1']):.4f}")

    # Generate images for report
    visualize_predictions(model, test_loader, DEVICE, num_images=5)

if __name__ == "__main__":
    test()