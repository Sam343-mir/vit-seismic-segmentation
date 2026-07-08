import argparse
from pathlib import Path
 
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
 
from dataset import F3HorizonDataset
from models import ViTSegmentation
 
 
def compute_metrics(preds, masks, eps=1e-7):
    preds = preds.float()
    masks = masks.float()
 
    tp = (preds * masks).sum()
    fp = (preds * (1 - masks)).sum()
    fn = ((1 - preds) * masks).sum()
 
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
 
    return dice.item(), iou.item()
 
 
@torch.no_grad()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
    dataset = F3HorizonDataset(args.image_dir, args.mask_dir, args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
 
    model = ViTSegmentation(image_size=args.image_size).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
 
    dice_scores = []
    iou_scores = []
 
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
 
    for batch_idx, (images, masks) in enumerate(tqdm(loader, desc="Evaluating")):
        images = images.to(device)
        masks = masks.to(device)
 
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
 
        dice, iou = compute_metrics(preds.cpu(), masks.cpu())
        dice_scores.append(dice)
        iou_scores.append(iou)
 
        if batch_idx < args.num_save:
            image = images[0].cpu().squeeze().numpy()
            mask = masks[0].cpu().squeeze().numpy()
            pred = preds[0].cpu().squeeze().numpy()
 
            panel = np.concatenate([image, mask, pred], axis=1)
            panel = (panel * 255).astype(np.uint8)
 
            cv2.imwrite(str(output_dir / f"prediction_{batch_idx}.png"), panel)
 
    print(f"Mean Dice: {np.mean(dice_scores):.4f}")
    print(f"Mean IoU:  {np.mean(iou_scores):.4f}")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--mask_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_save", type=int, default=5)
 
    args = parser.parse_args()
    main(args)