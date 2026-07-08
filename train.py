import argparse
from pathlib import Path
 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
 
from dataset import F3HorizonDataset
from models import ViTSegmentation
 
 
def dice_loss(logits, targets, eps=1e-7):
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()
 
 
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
 
    for images, masks in tqdm(loader, desc="Training"):
        images = images.to(device)
        masks = masks.to(device)
 
        optimizer.zero_grad()
        logits = model(images)
 
        loss = bce(logits, masks) + dice_loss(logits, masks)
        loss.backward()
        optimizer.step()
 
        total_loss += loss.item()
 
    return total_loss / len(loader)
 
 
@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_dice = 0.0
 
    for images, masks in tqdm(loader, desc="Validation"):
        images = images.to(device)
        masks = masks.to(device)
 
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
 
        intersection = (preds * masks).sum()
        union = preds.sum() + masks.sum()
        dice = (2 * intersection + 1e-7) / (union + 1e-7)
 
        total_dice += dice.item()
 
    return total_dice / len(loader)
 
 
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
 
    dataset = F3HorizonDataset(args.data_dir, args.image_size)
 
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
 
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
 
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
 
    model = ViTSegmentation(image_size=args.image_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
 
    best_dice = 0.0
 
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
 
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_dice = validate(model, val_loader, device)
 
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Dice: {val_dice:.4f}")
 
        if val_dice > best_dice:
            best_dice = val_dice
            save_path = Path(args.output_dir) / "best_model.pth"
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    # parser.add_argument("--mask_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)
 
    args = parser.parse_args()
    main(args)