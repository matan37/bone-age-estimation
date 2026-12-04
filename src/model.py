import torch
import torch.nn as nn
from torchvision import models


class BoneAgeModel(nn.Module):
    def __init__(self, backbone: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        if backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            feat_dim = net.classifier[1].in_features
            self.features = net.features
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            feat_dim = net.fc.in_features
            self.features = nn.Sequential(*list(net.children())[:-2])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.pool = nn.AdaptiveAvgPool2d(1)
        # sex as extra input
        self.sex_fc = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-1]

    def forward(self, x: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
        img_feat = self.pool(self.features(x)).flatten(1)
        sex_feat = self.sex_fc(male)
        return self.head(torch.cat([img_feat, sex_feat], dim=1)).squeeze(1)
