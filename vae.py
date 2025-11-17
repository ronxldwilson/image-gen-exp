"""
Variational Autoencoder (VAE) for MNIST Image Generation

VAEs are generative models that learn a probabilistic latent space representation.
Unlike standard autoencoders, VAEs learn the parameters of a distribution (mean and variance)
in the latent space, allowing them to generate new samples by sampling from this distribution.

Key components:
- Encoder: Maps input images to latent distribution parameters (mean, log-variance)
- Decoder: Reconstructs images from latent samples
- Reparameterization trick: Enables backpropagation through stochastic sampling
- Loss: Reconstruction loss + KL divergence (regularizes latent space to be normal distribution)

VAEs can be used for both reconstruction (like autoencoders) and generation (like GANs).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

# =============================================================================
# CONFIGURATION AND HYPERPARAMETERS
# =============================================================================

# Device configuration - use GPU if available, otherwise CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Hyperparameters
latent_size = 20      # Dimensionality of latent space (smaller than GAN's 64)
hidden_size = 256     # Number of neurons in hidden layers
image_size = 784      # 28*28 = 784 pixels per MNIST image
num_epochs = 50       # VAEs converge faster than GANs
batch_size = 100      # Number of images processed at once
learning_rate = 0.001 # Higher learning rate works well for VAEs

# Create directories for generated and reconstructed images
os.makedirs('vae_generated_images', exist_ok=True)
os.makedirs('vae_reconstructed_images', exist_ok=True)

# =============================================================================
# DATA PREPARATION
# =============================================================================

# MNIST dataset preprocessing (same as GAN)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5,), std=(0.5,))
])

mnist = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
data_loader = torch.utils.data.DataLoader(dataset=mnist, batch_size=batch_size, shuffle=True)

# =============================================================================
# VARIATIONAL AUTOENCODER ARCHITECTURE
# =============================================================================

class VAE(nn.Module):
    """
    Variational Autoencoder combines Encoder and Decoder into one model.

    Encoder learns to compress images into a probabilistic latent space.
    Decoder learns to reconstruct images from latent representations.
    """
    def __init__(self, image_size, hidden_size, latent_size):
        super(VAE, self).__init__()

        # Encoder network
        # Takes image -> outputs mean and log-variance of latent distribution
        self.encoder = nn.Sequential(
            nn.Linear(image_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Encoder outputs: mean and log-variance for each latent dimension
        self.fc_mu = nn.Linear(hidden_size, latent_size)      # Mean vector
        self.fc_logvar = nn.Linear(hidden_size, latent_size)  # Log-variance vector

        # Decoder network
        # Takes latent sample -> reconstructs image
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, image_size),
            nn.Tanh()  # Output in [-1, 1] range
        )

    def encode(self, x):
        """Encode input to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)        # Mean of latent distribution
        logvar = self.fc_logvar(h)  # Log-variance of latent distribution
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: sample z ~ N(mu, sigma^2) without breaking gradient flow.

        Instead of sampling z directly from N(mu, sigma^2), we sample epsilon ~ N(0,1)
        and compute z = mu + sigma * epsilon.

        This allows gradients to flow through the sampling operation.
        """
        std = torch.exp(0.5 * logvar)  # sigma = exp(0.5 * log(sigma^2))
        eps = torch.randn_like(std)     # epsilon ~ N(0,1) with same shape as std
        z = mu + eps * std              # z ~ N(mu, sigma^2)
        return z

    def decode(self, z):
        """Decode latent sample back to image."""
        return self.decoder(z)

    def forward(self, x):
        """Complete forward pass: encode -> sample -> decode."""
        mu, logvar = self.encode(x)      # Get distribution parameters
        z = self.reparameterize(mu, logvar)  # Sample from distribution
        reconstructed = self.decode(z)       # Reconstruct image
        return reconstructed, mu, logvar

# =============================================================================
# LOSS FUNCTION
# =============================================================================

def vae_loss(reconstructed_x, x, mu, logvar):
    """
    VAE loss combines reconstruction loss and KL divergence regularization.

    Reconstruction Loss: Measures how well we can reconstruct the input
    KL Divergence: Regularizes latent space to be close to N(0,I)

    Total Loss = Reconstruction Loss + KL Divergence
    """

    # Reconstruction loss - Binary Cross Entropy for normalized images
    # Since our images are in [-1,1], we use BCE after scaling to [0,1]
    reconstruction_loss = nn.functional.binary_cross_entropy_with_logits(
        reconstructed_x, (x + 1) / 2, reduction='sum'
    )

    # KL Divergence loss - encourages latent distribution to be N(0,I)
    # KL(N(mu, sigma^2) || N(0,1)) = 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    # Total loss per batch
    total_loss = reconstruction_loss + kl_divergence
    return total_loss, reconstruction_loss, kl_divergence

# =============================================================================
# MODEL INITIALIZATION AND TRAINING
# =============================================================================

# Create VAE model
model = VAE(image_size, hidden_size, latent_size).to(device)
print(f"VAE architecture:\n{model}")

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# =============================================================================
# TRAINING LOOP
# =============================================================================

print("Starting VAE training...")
total_step = len(data_loader)

for epoch in range(num_epochs):
    model.train()  # Set model to training mode
    total_loss = 0
    total_recon_loss = 0
    total_kl_loss = 0

    for i, (images, _) in enumerate(data_loader):
        images = images.reshape(batch_size, -1).to(device)

        # Forward pass
        reconstructed, mu, logvar = model(images)

        # Compute loss
        loss, recon_loss, kl_loss = vae_loss(reconstructed, images, mu, logvar)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate losses for logging
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_kl_loss += kl_loss.item()

        if (i+1) % 200 == 0:
            print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}, Recon: {:.4f}, KL: {:.4f}'
                  .format(epoch, num_epochs, i+1, total_step,
                          loss.item() / batch_size,
                          recon_loss.item() / batch_size,
                          kl_loss.item() / batch_size))

    # Average losses over epoch
    avg_loss = total_loss / len(data_loader.dataset)
    avg_recon = total_recon_loss / len(data_loader.dataset)
    avg_kl = total_kl_loss / len(data_loader.dataset)

    print('Epoch [{}/{}], Average Loss: {:.4f}, Recon: {:.4f}, KL: {:.4f}'
          .format(epoch, num_epochs, avg_loss, avg_recon, avg_kl))

    # =====================================================================
    # SAVE RECONSTRUCTIONS AND GENERATIONS
    # =====================================================================

    if (epoch+1) % 10 == 0:
        model.eval()  # Set model to evaluation mode
        with torch.no_grad():
            # Save reconstructions (original vs reconstructed)
            original_images = images[:8]  # First 8 images from batch
            reconstructed_images, _, _ = model(original_images)
            # Denormalize for saving: [-1,1] -> [0,1]
            original_images = (original_images + 1) / 2
            reconstructed_images = (reconstructed_images + 1) / 2

            comparison = torch.cat([original_images, reconstructed_images], dim=0)
            save_image(comparison, f'vae_reconstructed_images/recon_epoch_{epoch+1}.png', nrow=8)

            # Save generated images (random samples from latent space)
            z = torch.randn(64, latent_size).to(device)  # Sample 64 random latent vectors
            generated_images = model.decode(z)
            # Denormalize: [-1,1] -> [0,1]
            generated_images = (generated_images + 1) / 2
            save_image(generated_images.reshape(64, 1, 28, 28),
                      f'vae_generated_images/gen_epoch_{epoch+1}.png', normalize=True)

print("VAE training completed!")
print("Check 'vae_reconstructed_images' for reconstruction quality.")
print("Check 'vae_generated_images' for generated samples.")
print("\nVAE Insights:")
print("- Reconstructions show how well the model compresses/decompresses images")
print("- Generated images show the model's creativity in the learned latent space")
print("- KL loss starts high, decreases as latent space becomes more regularized")
print("- Lower latent dimensions (like 20) create smoother, more constrained generations")
