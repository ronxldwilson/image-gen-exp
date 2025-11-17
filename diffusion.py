"""
Denoising Diffusion Probabilistic Model (DDPM) for MNIST Image Generation

Diffusion models are a powerful class of generative models that work by:
1. Forward Process: Gradually adding noise to images over T timesteps
2. Reverse Process: Learning to remove noise step by step to generate new images

Key innovations:
- Diffusion process: q(x_t | x_{t-1}) - adds Gaussian noise at each step
- Denoising network: ε_θ(x_t, t) - predicts the noise added at step t
- Time conditioning: The network knows which timestep it's denoising
- Sampling: Reverse the process to generate new images from pure noise

This implementation uses a convolutional U-Net architecture, which is much more
effective for image generation than fully-connected networks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
import math

# =============================================================================
# CONFIGURATION AND HYPERPARAMETERS
# =============================================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Diffusion hyperparameters
T = 1000  # Total number of diffusion timesteps
beta_start = 0.0001  # Starting noise level
beta_end = 0.02     # Ending noise level

# Network hyperparameters
image_channels = 1    # MNIST has 1 channel
image_size = 28       # 28x28 images
hidden_channels = 64  # Base number of channels in conv layers
time_emb_dim = 128    # Time embedding dimension
num_epochs = 50       # Training epochs
batch_size = 128      # Batch size
learning_rate = 0.0001

# Create directory for generated images
os.makedirs('diffusion_generated_images', exist_ok=True)

# =============================================================================
# DIFFUSION PROCESS SETUP
# =============================================================================

# Pre-compute noise schedule
# beta_t increases linearly from beta_start to beta_end
beta = torch.linspace(beta_start, beta_end, T).to(device)

# alpha_t = 1 - beta_t (probability of keeping original image)
alpha = 1 - beta

# alpha_bar_t = cumulative product of alpha_1 to alpha_t
# This represents how much signal is retained at timestep t
alpha_bar = torch.cumprod(alpha, dim=0)

# For sampling: posterior q(x_{t-1} | x_t, x_0)
# Pre-compute coefficients for efficient sampling
sqrt_alpha_bar = torch.sqrt(alpha_bar)
sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar)

# Posterior mean coefficients (only for t > 0, so we have T-1 coefficients)
# For each timestep t from 1 to T-1:
# coeff1[t-1] = sqrt(α_bar_{t-1}) * β_t / (1 - α_bar_t)
# coeff2[t-1] = sqrt(α_t) * (1 - α_bar_{t-1}) / (1 - α_bar_t)
posterior_mean_coeff1 = beta[1:] * torch.sqrt(alpha_bar[:-1]) / (1 - alpha_bar[1:])
posterior_mean_coeff2 = torch.sqrt(alpha[1:]) * (1 - alpha_bar[:-1]) / (1 - alpha_bar[1:])

print(f"Diffusion setup: T={T}, beta_start={beta_start}, beta_end={beta_end}")
print(f"Alpha bar range: {alpha_bar[0]:.4f} to {alpha_bar[-1]:.4f}")

# =============================================================================
# DATA PREPARATION
# =============================================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5,), std=(0.5,))
])

mnist = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
data_loader = torch.utils.data.DataLoader(dataset=mnist, batch_size=batch_size, shuffle=True)

# =============================================================================
# DIFFUSION NETWORK ARCHITECTURE
# =============================================================================

class DiffusionModel(nn.Module):
    """
    U-Net style denoising network that predicts noise added to images.

    Uses convolutional layers which are much better for image generation than
    fully-connected layers on flattened images.
    """
    def __init__(self, image_channels, image_size, hidden_channels, time_emb_dim):
        super(DiffusionModel, self).__init__()

        # Time embedding
        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

        # Encoder (downsampling)
        self.enc1 = self.conv_block(image_channels, hidden_channels, time_emb_dim)
        self.enc2 = self.conv_block(hidden_channels, hidden_channels * 2, time_emb_dim)
        self.enc3 = self.conv_block(hidden_channels * 2, hidden_channels * 4, time_emb_dim)

        # Bottleneck
        self.bottleneck = self.conv_block(hidden_channels * 4, hidden_channels * 8, time_emb_dim)

        # Decoder (upsampling) with skip connections
        self.dec3 = self.conv_transpose_block(hidden_channels * 12, hidden_channels * 4, time_emb_dim)
        self.dec2 = self.conv_transpose_block(hidden_channels * 6, hidden_channels * 2, time_emb_dim)
        self.dec1 = self.conv_block(hidden_channels * 3, hidden_channels, time_emb_dim)  # No upsampling for final layer

        # Final output layer
        self.final = nn.Conv2d(hidden_channels, image_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels, time_emb_dim):
        """Convolutional block with time conditioning."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

    def conv_transpose_block(self, in_channels, out_channels, time_emb_dim):
        """Transposed convolution block with time conditioning."""
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

    def forward(self, x_t, t):
        """
        U-Net forward pass with time conditioning.

        Args:
            x_t: Noisy image [batch, channels, height, width]
            t: Timestep [batch] or scalar

        Returns:
            predicted_noise: Estimated noise [batch, channels, height, width]
        """
        batch_size = x_t.shape[0]

        # Handle timestep input
        if t.dim() == 0:
            t = t.expand(batch_size)
        elif t.shape[0] != batch_size:
            t = t.expand(batch_size)

        t = t.unsqueeze(1).float()
        t_emb = self.time_embedding(t)  # [batch, time_emb_dim]

        # Encoder path with pooling
        enc1_out = self.enc1(x_t)  # [batch, hidden_channels, 28, 28]
        enc1_pool = nn.functional.max_pool2d(enc1_out, 2)  # [batch, hidden_channels, 14, 14]

        enc2_out = self.enc2(enc1_pool)  # [batch, hidden_channels*2, 14, 14]
        enc2_pool = nn.functional.max_pool2d(enc2_out, 2)  # [batch, hidden_channels*2, 7, 7]

        enc3_out = self.enc3(enc2_pool)  # [batch, hidden_channels*4, 7, 7]

        # Bottleneck (no pooling here)
        bottleneck = self.bottleneck(enc3_out)  # [batch, hidden_channels*8, 7, 7]

        # Decoder path with skip connections
        dec3_in = torch.cat([bottleneck, enc3_out], dim=1)  # [batch, hidden_channels*12, 7, 7]
        dec3_out = self.dec3(dec3_in)  # [batch, hidden_channels*4, 14, 14]

        dec2_in = torch.cat([dec3_out, enc2_out], dim=1)  # [batch, hidden_channels*6, 14, 14]
        dec2_out = self.dec2(dec2_in)  # [batch, hidden_channels*2, 28, 28]

        dec1_in = torch.cat([dec2_out, enc1_out], dim=1)  # [batch, hidden_channels*3, 28, 28]
        dec1_out = self.dec1(dec1_in)  # [batch, hidden_channels, 28, 28]

        # Final prediction
        predicted_noise = self.final(dec1_out)  # [batch, 1, 28, 28]

        return predicted_noise

# =============================================================================
# DIFFUSION UTILITIES
# =============================================================================

def add_noise(x_0, t):
    """
    Forward diffusion process: add noise to image at timestep t.

    q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)

    Args:
        x_0: Original clean image [batch_size, channels, height, width]
        t: Timestep [batch_size] (0 to T-1)

    Returns:
        x_t: Noisy image at timestep t
        noise: The noise that was added (ε ~ N(0,I))
    """
    # Sample random noise ε ~ N(0,I) with same shape as x_0
    noise = torch.randn_like(x_0)

    # Get alpha_bar values for the batch
    alpha_bar_t = alpha_bar[t].view(-1, 1, 1, 1)  # [batch_size, 1, 1, 1]

    # Add noise: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * ε
    x_t = torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1 - alpha_bar_t) * noise

    return x_t, noise

def sample_timesteps(batch_size):
    """Sample random timesteps for a batch."""
    return torch.randint(0, T, (batch_size,)).to(device)

def reverse_sample_step(model, x_t, t):
    """
    Single step of reverse diffusion process.

    Simplified version without time conditioning.

    Args:
        model: The denoising network
        x_t: Current noisy image [batch_size, image_size]
        t: Current timestep (scalar tensor)

    Returns:
        x_{t-1}: Less noisy image
    """
    model.eval()
    with torch.no_grad():
        # Get predicted noise from the model
        predicted_noise = model(x_t, t)

        # Get alpha values for this timestep
        alpha_t = alpha[t]
        alpha_bar_t = alpha_bar[t]
        beta_t = beta[t]

        # Predict x_0 from the noisy x_t
        # x_0 = (x_t - sqrt(1 - alpha_bar_t) * ε_θ) / sqrt(alpha_bar_t)
        alpha_bar_t = alpha_bar_t.view(-1, 1, 1, 1)  # Reshape for broadcasting
        predicted_x0 = (x_t - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)

        # Clamp predicted_x0 to [-1, 1]
        predicted_x0 = torch.clamp(predicted_x0, -1, 1)

        # For the last step (t == 0), just return the predicted x_0
        if t.item() == 0:
            return predicted_x0
        else:
            # Sample additional noise for stochasticity
            noise = torch.randn_like(x_t)

            # Posterior mean computation
            # posterior_mean = (sqrt(alpha_t) * (1 - alpha_bar[t-1]) / (1 - alpha_bar_t)) * x_t +
            #                  (beta_t * sqrt(alpha_bar[t-1]) / (1 - alpha_bar_t)) * predicted_x0

            alpha_t_val = alpha[t]
            alpha_bar_t_prev = alpha_bar[t-1] if t > 0 else 1.0

            coeff1 = torch.sqrt(alpha_t_val) * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t)
            coeff2 = beta_t * torch.sqrt(alpha_bar_t_prev) / (1 - alpha_bar_t)

            posterior_mean = coeff1.view(-1, 1, 1, 1) * x_t + coeff2.view(-1, 1, 1, 1) * predicted_x0

            # Sample from posterior
            posterior_variance = beta_t.view(-1, 1, 1, 1)
            x_prev = posterior_mean + torch.sqrt(posterior_variance) * noise

            return x_prev

# =============================================================================
# MODEL INITIALIZATION AND TRAINING
# =============================================================================

model = DiffusionModel(image_channels, image_size, hidden_channels, time_emb_dim).to(device)
print(f"Diffusion model architecture:\n{model}")

optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# =============================================================================
# TRAINING LOOP
# =============================================================================

print("Starting diffusion model training...")
total_step = len(data_loader)

for epoch in range(num_epochs):
    model.train()
    total_loss = 0

    for i, (images, _) in enumerate(data_loader):
        if i == 0:
            print(f"Images shape: {images.shape}")
        # Get actual batch size (last batch may be smaller)
        actual_batch_size = images.shape[0]
        images = images.to(device)  # Keep as [batch, 1, 28, 28]

        # Sample random timesteps for this batch
        t = sample_timesteps(actual_batch_size)

        # Add noise to images at these timesteps
        x_t, noise = add_noise(images, t)

        # Predict the noise using the model
        predicted_noise = model(x_t, t)

        # Loss: mean squared error between actual and predicted noise
        loss = nn.functional.mse_loss(predicted_noise, noise)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (i+1) % 100 == 0:
            print('Epoch [{}/{}], Step [{}/{}], Loss: {:.6f}'
                  .format(epoch, num_epochs, i+1, total_step, loss.item()))

    # Average loss for the epoch
    avg_loss = total_loss / len(data_loader)
    print('Epoch [{}/{}], Average Loss: {:.6f}'.format(epoch, num_epochs, avg_loss))

    # =====================================================================
    # GENERATE IMAGES EVERY 10 EPOCHS
    # =====================================================================

    if (epoch+1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            print(f"Generating samples at epoch {epoch+1}...")

            # Start with pure noise
            x = torch.randn(16, image_channels, image_size, image_size).to(device)  # Generate 16 images

            # Reverse diffusion process: T steps from noise to clean image
            for timestep in reversed(range(T)):
                t_single = torch.tensor(timestep, dtype=torch.long).to(device)
                x = reverse_sample_step(model, x, t_single)

            # Denormalize from [-1,1] to [0,1] for saving
            x = (x + 1) / 2
            x = x.clamp(0, 1)

            # Save as grid
            save_image(x, f'diffusion_generated_images/gen_epoch_{epoch+1}.png', nrow=4)

print("Diffusion model training completed!")
print("Check 'diffusion_generated_images' for generated samples.")
print("\nDiffusion Model Insights:")
print("- Training loss should decrease steadily over epochs")
print("- Early epochs: noisy, unrecognizable images")
print("- Later epochs: clearer digit-like structures emerge")
print("- Diffusion models excel at capturing fine details and distributions")
print("- The reverse process is like gradually removing layers of noise")
