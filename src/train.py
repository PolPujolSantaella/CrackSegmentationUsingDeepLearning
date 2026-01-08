import torch
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def dice_loss(pred, target, smooth=1e-6):

    pred = torch.sigmoid(pred)
    
    # Aplanamos los tensores para el cálculo
    pred = pred.view(-1)
    target = target.view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return 1 - dice

def train_fn(loader, model, optimizer, loss_fn, scaler):
    loop = tqdm(loader)
    model.train()
    total_loss = 0

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=DEVICE)
        targets = targets.to(device=DEVICE)

        # 1. Forward Pass with Autocast (only if using CUDA)
        if torch.cuda.is_available():
            with torch.amp.autocast(device_type="cuda"): # Use unified torch.amp
                predictions = model(data)

                loss_bce = loss_fn(predictions, targets)
                loss_dice = dice_loss(predictions, targets)
                loss = loss_bce + loss_dice
        else:
            # Standard CPU forward pass
            predictions = model(data)
            loss_bce = loss_fn(predictions, targets)
            loss_dice = dice_loss(predictions, targets)
            loss = loss_bce + loss_dice

        # Backward pass
        optimizer.zero_grad()

        if scaler is not None and torch.cuda.is_available():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()


        # Update tqdm
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item(), bce=loss_bce.item(), dice=loss_dice.item())

    return total_loss / len(loader)


