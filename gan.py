"""
Simple GAN (Generative Adversarial Network) for MNIST Image Generation

This script implements a basic GAN to generate handwritten digit images similar to MNIST.
A GAN consists of two neural networks that compete against each other:
- Generator: Creates fake images from random noise
- Discriminator: Tries to distinguish real MNIST images from fake ones

The goal is for the Generator to become so good at creating images that the
Discriminator can't tell the difference between real and fake images.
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
# GANs train much faster on GPU due to matrix operations
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Hyperparameters - these control the model architecture and training
latent_size = 64      # Size of the random noise vector input to Generator
hidden_size = 256     # Number of neurons in hidden layers
image_size = 784      # 28*28 = 784 pixels per MNIST image
num_epochs = 100      # How many times to go through the entire dataset
batch_size = 100      # Number of images processed at once
learning_rate = 0.0002  # Learning rate for Adam optimizer

# Create directory for generated images
# exist_ok=True prevents error if directory already exists
os.makedirs('generated_images', exist_ok=True)

# =============================================================================
# DATA PREPARATION
# =============================================================================

# MNIST dataset preprocessing
# transforms.Compose chains multiple image transformations together
transform = transforms.Compose([
    # ToTensor() converts PIL images to PyTorch tensors and scales to [0,1]
    transforms.ToTensor(),
    # Normalize() changes range from [0,1] to [-1,1] for better GAN training
    # Formula: (input - mean) / std = (input - 0.5) / 0.5 = 2*input - 1
    transforms.Normalize(mean=(0.5,), std=(0.5,))
])

# Load MNIST dataset
# root='./data' specifies where to save the downloaded data
# train=True gets the training set (60k images)
# download=True will download if not already present
mnist = datasets.MNIST(root='./data', train=True, transform=transform, download=True)

# DataLoader handles batching, shuffling, and parallel data loading
# shuffle=True randomizes order each epoch to prevent overfitting
data_loader = torch.utils.data.DataLoader(dataset=mnist, batch_size=batch_size, shuffle=True)

# =============================================================================
# NEURAL NETWORK ARCHITECTURES
# =============================================================================

class Generator(nn.Module):
    """
    The Generator network creates fake images from random noise.

    Input: Random noise vector of size latent_size (64)
    Output: Fake image of size 784 (28x28 flattened)
    """
    def __init__(self, latent_size, hidden_size, image_size):
        super(Generator, self).__init__()
        # Sequential defines a sequence of layers
        self.model = nn.Sequential(
            # First layer: latent_size -> hidden_size
            nn.Linear(latent_size, hidden_size),
            # ReLU activation: max(0, x) - introduces non-linearity
            nn.ReLU(),
            # Second hidden layer: hidden_size -> hidden_size
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            # Output layer: hidden_size -> image_size
            nn.Linear(hidden_size, image_size),
            # Tanh activation: output in [-1, 1] range (matches our normalized images)
            nn.Tanh()
        )

    def forward(self, x):
        # Forward pass through the network
        return self.model(x)


class Discriminator(nn.Module):
    """
    The Discriminator network classifies images as real or fake.

    Input: Image of size 784 (28x28 flattened)
    Output: Probability that the image is real (between 0 and 1)
    """
    def __init__(self, image_size, hidden_size):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            # First layer: image_size -> hidden_size
            nn.Linear(image_size, hidden_size),
            # LeakyReLU: allows small negative values (helps with GAN training)
            # slope=0.2 means negative inputs become 0.2 * input
            nn.LeakyReLU(0.2),
            # Second hidden layer: hidden_size -> hidden_size
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(0.2),
            # Output layer: hidden_size -> 1 (single probability value)
            nn.Linear(hidden_size, 1),
            # Sigmoid: squashes output to [0, 1] range for binary classification
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

# =============================================================================
# MODEL INITIALIZATION
# =============================================================================

# Create instances of Generator and Discriminator
# Move models to GPU if available
G = Generator(latent_size, hidden_size, image_size).to(device)
D = Discriminator(image_size, hidden_size).to(device)

print(f"Generator architecture:\n{G}")
print(f"Discriminator architecture:\n{D}")

# =============================================================================
# LOSS FUNCTION AND OPTIMIZERS
# =============================================================================

# Binary Cross Entropy Loss - measures difference between predicted and actual probabilities
# Perfect for binary classification (real vs fake)
criterion = nn.BCELoss()

# Adam optimizers for both networks
# Adam adapts learning rates for each parameter individually
d_optimizer = optim.Adam(D.parameters(), lr=learning_rate)
g_optimizer = optim.Adam(G.parameters(), lr=learning_rate)

# =============================================================================
# TRAINING LOOP
# =============================================================================

print("Starting GAN training...")
total_step = len(data_loader)  # Number of batches per epoch

for epoch in range(num_epochs):
    for i, (images, _) in enumerate(data_loader):
        # images shape: [batch_size, 1, 28, 28]
        # We flatten to [batch_size, 784] for fully connected layers
        images = images.reshape(batch_size, -1).to(device)

        # Create labels for training
        # Real images get label 1, fake images get label 0
        real_labels = torch.ones(batch_size, 1).to(device)   # All 1s
        fake_labels = torch.zeros(batch_size, 1).to(device)  # All 0s

        # =====================================================================
        # TRAIN DISCRIMINATOR
        # =====================================================================

        # Train on REAL images
        outputs = D(images)  # Discriminator's prediction for real images
        d_loss_real = criterion(outputs, real_labels)  # Loss when classifying real images
        real_score = outputs  # Save for logging (how well D classifies real images)

        # Generate FAKE images
        z = torch.randn(batch_size, latent_size).to(device)  # Random noise
        fake_images = G(z)  # Generator creates fake images from noise

        # Train on FAKE images
        outputs = D(fake_images)  # Discriminator's prediction for fake images
        d_loss_fake = criterion(outputs, fake_labels)  # Loss when classifying fake images
        fake_score = outputs  # Save for logging (how well D classifies fake images)

        # Total discriminator loss = loss on real + loss on fake
        d_loss = d_loss_real + d_loss_fake

        # Backpropagation for Discriminator
        d_optimizer.zero_grad()  # Clear previous gradients
        d_loss.backward()        # Compute gradients
        d_optimizer.step()       # Update Discriminator's parameters

        # =====================================================================
        # TRAIN GENERATOR
        # =====================================================================

        # Generate new fake images (we need fresh ones for Generator training)
        z = torch.randn(batch_size, latent_size).to(device)
        fake_images = G(z)

        # Generator wants Discriminator to think its fakes are real
        # So we compute loss using real_labels (1s) as targets
        outputs = D(fake_images)  # Discriminator's opinion on Generator's fakes
        g_loss = criterion(outputs, real_labels)  # Generator loss

        # Backpropagation for Generator
        g_optimizer.zero_grad()  # Clear previous gradients
        g_loss.backward()        # Compute gradients
        g_optimizer.step()       # Update Generator's parameters

        # =====================================================================
        # LOGGING
        # =====================================================================

        if (i+1) % 200 == 0:
            print('Epoch [{}/{}], Step [{}/{}], d_loss: {:.4f}, g_loss: {:.4f}, D(x): {:.2f}, D(G(z)): {:.2f}'
                  .format(epoch, num_epochs, i+1, total_step,
                          d_loss.item(),          # Total discriminator loss
                          g_loss.item(),          # Generator loss
                          real_score.mean().item(),  # Average D score for real images
                          fake_score.mean().item())) # Average D score for fake images

    # =====================================================================
    # SAVE GENERATED IMAGES
    # =====================================================================

    # Every 10 epochs, generate and save sample images to see progress
    if (epoch+1) % 10 == 0:
        with torch.no_grad():  # No gradients needed for inference
            # Generate 64 fake images
            fake_images = G(torch.randn(64, latent_size).to(device))
            # Reshape back to image format: [64, 1, 28, 28]
            fake_images = fake_images.reshape(64, 1, 28, 28)
            # Save as a grid image
            save_image(fake_images, f'gan_generated_images/fake_images-{epoch+1}.png', normalize=True)

print("Training completed!")
print("Check the 'generated_images' folder to see the results.")
print("Early epochs will show noisy images, later epochs should show clearer digits.")
