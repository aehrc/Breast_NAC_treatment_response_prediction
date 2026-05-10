import torch
import torch.nn as nn

class MetadataEncoder(nn.Module):
    def __init__(self, input_dim=11, latent_dim=4):
        super(MetadataEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),    # First dense layer
            nn.ReLU(),                  # Activation function
            nn.Linear(32, 16),         # Second dense layer
            nn.ReLU(),
            nn.Linear(16, latent_dim)  # Output to latent dimension
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        return encoded