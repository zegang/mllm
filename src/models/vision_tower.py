import torch
import torch.nn as nn
from torchvision import models

class VisionTower(nn.Module):
    """
    Uses a pre-trained backbone to extract visual features.
    In a 'from zero' project, we often use a frozen backbone initially.
    """
    def __init__(self, model_name='resnet50', freeze=True):
        super().__init__()
        if model_name == 'resnet50':
            backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.feature_dim = 2048
            # Remove the classification head (fc) and pooling (avgpool) 
            # to keep spatial features if desired, or keep avgpool for a single vector.
            self.tower = nn.Sequential(*list(backbone.children())[:-1])
        
        if freeze:
            for param in self.tower.parameters():
                param.requires_grad = False

    def forward(self, x):
        # Output shape: [Batch, feature_dim, 1, 1] -> [Batch, feature_dim]
        return self.tower(x).flatten(1)