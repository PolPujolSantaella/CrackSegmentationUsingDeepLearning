import torch
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_training_history(train_losses, title="History of Training"):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Loss Total (BCE + Dice)")
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("outputs/loss_plot.png")
    plt.show()

def visualize_predictions(model, loader, device, num_images=5):
    model.eval()
    images_saved = 0
    
    output_path = "outputs/visuals"
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()

            for i in range(x.shape[0]):
                if images_saved >= num_images:
                    print(f"✅ Se han guardado {num_images} imágenes en {output_path}")
                    return

                # De-normalize
                img = x[i].cpu().numpy().transpose(1, 2, 0)
                img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img = np.clip(img, 0, 1)

                mask = y[i].cpu().numpy().squeeze()
                pred = preds[i].cpu().numpy().squeeze()

                # Plot
                fig, ax = plt.subplots(1, 3, figsize=(15, 5))
                ax[0].imshow(img)
                ax[0].set_title("Imagen Original")
                ax[0].axis("off")

                ax[1].imshow(mask, cmap="gray")
                ax[1].set_title("Ground Truth (Real)")
                ax[1].axis("off")

                ax[2].imshow(pred, cmap="hot")
                ax[2].set_title("Predicción Modelo")
                ax[2].axis("off")

                plt.tight_layout()
                # Store
                plt.savefig(f"{output_path}/result_{images_saved}.png")
                plt.close(fig)
                
                images_saved += 1