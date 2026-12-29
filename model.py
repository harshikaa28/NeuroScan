# import torch.nn as nn
# from torchvision.models import resnet50, ResNet50_Weights

# def build_model(num_classes=6, pretrained=True):
#     weights = ResNet50_Weights.DEFAULT if pretrained else None
#     model = resnet50(weights=weights)
#     model.fc = nn.Linear(model.fc.in_features, num_classes)
#     return model
import torch
import torch.nn as nn


class CustomCNN(nn.Module):
    # Four convolutional layers followed by two hidden fully connected layers.
    def __init__(self, num_classes=6):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(num_classes=6):
    return CustomCNN(num_classes=num_classes)