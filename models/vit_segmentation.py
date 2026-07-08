import torch
import torch.nn as nn
import torch.nn.functional as F
 
 
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=1, embed_dim=256, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
 
    def forward(self, x):
        x = self.proj(x)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        return x, h, w
 
 
class ViTSegmentation(nn.Module):
    def __init__(
        self,
        image_size=256,
        patch_size=16,
        in_channels=1,
        embed_dim=256,
        depth=6,
        num_heads=8,
        mlp_dim=512,
        dropout=0.1,
    ):
        super().__init__()
 
        self.image_size = image_size
        self.patch_size = patch_size
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size)
 
        num_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
 
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
 
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
 
        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
 
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
 
            nn.Conv2d(64, 1, kernel_size=1),
        )
 
    def forward(self, x):
        tokens, h, w = self.patch_embed(x)
        tokens = tokens + self.pos_embed[:, : tokens.shape[1], :]
        tokens = self.transformer(tokens)
 
        features = tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w)
        logits = self.decoder(features)
 
        logits = F.interpolate(
            logits,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
 
        return logits