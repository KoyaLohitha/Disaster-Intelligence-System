
import torch
import torch.nn as nn
from torchvision import models


class DisasterDamageModel(nn.Module):

    def __init__(self, num_classes=4):
        super(DisasterDamageModel, self).__init__()

        # Load ResNet18 architecture with pretrained weights
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Replace the final classification layer
        input_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    model = DisasterDamageModel(num_classes=4)

    # Test with a sample batch of images
    sample_input = torch.randn(2, 3, 224, 224)

    output = model(sample_input)

    print("Model created successfully!")
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Number of classes:", output.shape[1])
