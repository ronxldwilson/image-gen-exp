"""
Normalizing Flow Model (RealNVP) for MNIST Image Generation

Flow-based models are generative models that use invertible transformations to map
simple distributions to complex data distributions. Key advantages:
- Exact likelihood computation (unlike GANs)
- Invertible generation (unlike VAEs)
- No adversarial training (unlike GANs)
- Can be used for both generation and density estimation

This implementation uses RealNVP (Real-valued Non-Volume Preserving flows):
- Coupling layers: Split input, transform one part using the other
- Affine transformations: Scale and shift operations
- Multiple layers: Compose simple transformations into complex ones

The model learns a bijective mapping f: x ↔ z where z ~ N(0,I)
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Flow model hyperparameters
image_size = 784      # 28*28 flattened
hidden_size = 512     # Hidden layer size for coupling networks
num_flows = 8         # Number of coupling layers
num_epochs = 50       # Training epochs
batch_size = 128      # Batch size
learning_rate = 0.001 # Learning rate

# Create directory for generated images
os.makedirs('flow_generated_images', exist_ok=True)

# =============================================================================
# DATA PREPARATION
# =============================================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5,), std=(0.5,))  # Scale to [-1, 1]
])

mnist = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
data_loader = torch.utils.data.DataLoader(dataset=mnist, batch_size=batch_size, shuffle=True)

# =============================================================================
# COUPLING LAYER COMPONENTS
# =============================================================================

class CouplingNetwork(nn.Module):
    """
    Neural network that computes scale (s) and translation (t) parameters
    for the affine coupling transformation.

    Takes the unchanged part of input and outputs transformation parameters
    for the other part.
    """
    def __init__(self, in_channels, hidden_channels):
        super(CouplingNetwork, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            # Output: scale and translation parameters
            # Scale gets sigmoid to keep it reasonable, translation is unbounded
            nn.Linear(hidden_channels, 2 * in_channels)
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor [batch_size, in_channels]

        Returns:
            s: Scale parameters [batch_size, in_channels]
            t: Translation parameters [batch_size, in_channels]
        """
        out = self.net(x)
        s, t = out.chunk(2, dim=1)  # Split into two equal parts
        s = torch.tanh(s)  # Keep scale factor reasonable (-1, 1)
        return s, t

# =============================================================================
# AFFINE COUPLING LAYER
# =============================================================================

class AffineCouplingLayer(nn.Module):
    """
    Affine coupling layer: y = x * exp(s) + t

    The input is split into two halves:
    - x1 remains unchanged
    - x2 is transformed using x1: x2' = x2 * exp(s(x1)) + t(x1)

    This ensures the transformation is invertible and the Jacobian is easy to compute.
    """

    def __init__(self, in_channels, hidden_channels, reverse=False):
        super(AffineCouplingLayer, self).__init__()
        self.reverse = reverse  # For alternating which half is transformed

        # Coupling network that takes half the input and outputs params for the other half
        self.coupling_net = CouplingNetwork(in_channels // 2, hidden_channels)

    def forward(self, x):
        """
        Forward transformation: x -> y
        Also returns log determinant of Jacobian for likelihood computation.
        """
        x1, x2 = self._split(x)

        # Get transformation parameters from x1
        s, t = self.coupling_net(x1)

        # Apply affine transformation: y2 = x2 * exp(s) + t
        y2 = x2 * torch.exp(s) + t
        y1 = x1  # Unchanged

        y = self._combine(y1, y2)

        # Log determinant: sum of log|exp(s)| = sum(s) over all dimensions
        log_det = s.sum(dim=1)

        return y, log_det

    def inverse(self, y):
        """
        Inverse transformation: y -> x
        Used for generation (sampling from latent space).
        """
        y1, y2 = self._split(y)

        # Get transformation parameters from y1 (which equals x1)
        s, t = self.coupling_net(y1)

        # Inverse transformation: x2 = (y2 - t) * exp(-s)
        x2 = (y2 - t) * torch.exp(-s)
        x1 = y1  # Unchanged

        x = self._combine(x1, x2)
        return x

    def _split(self, x):
        """Split input into two halves along channel dimension."""
        if self.reverse:
            # For alternating layers, reverse which half is transformed
            return x.chunk(2, dim=1)[::-1]
        else:
            return x.chunk(2, dim=1)

    def _combine(self, x1, x2):
        """Combine two halves back into full tensor."""
        if self.reverse:
            return torch.cat([x2, x1], dim=1)
        else:
            return torch.cat([x1, x2], dim=1)

# =============================================================================
# NORMALIZING FLOW MODEL
# =============================================================================

class NormalizingFlow(nn.Module):
    """
    Complete normalizing flow model with multiple coupling layers.

    Learns a bijective mapping: f: x ↔ z where z ~ N(0,I)
    """

    def __init__(self, image_size, hidden_size, num_flows):
        super(NormalizingFlow, self).__init__()

        # Base distribution: Standard multivariate normal
        self.base_dist = torch.distributions.MultivariateNormal(
            loc=torch.zeros(image_size).to(device),
            covariance_matrix=torch.eye(image_size).to(device)
        )

        # Stack of coupling layers
        self.flows = nn.ModuleList()
        for i in range(num_flows):
            # Alternate direction of coupling for better mixing
            reverse = (i % 2 == 1)
            self.flows.append(AffineCouplingLayer(image_size, hidden_size, reverse=reverse))

    def forward(self, x):
        """
        Forward pass: x -> z
        Transform data to latent space and compute log likelihood.

        Returns:
            z: Latent representation
            log_likelihood: Log p(x) = log p(z) + sum log|det|
        """
        log_det_total = 0
        z = x

        # Apply each flow layer
        for flow in self.flows:
            z, log_det = flow(z)
            log_det_total += log_det

        # Final log likelihood: log p(x) = log p_base(z) + sum log|det df/dx|
        log_likelihood = self.base_dist.log_prob(z) + log_det_total

        return z, log_likelihood

    def inverse(self, z):
        """
        Inverse pass: z -> x
        Generate data from latent space samples.

        Used for sampling/generation.
        """
        x = z

        # Apply inverse of each flow layer in reverse order
        for flow in reversed(self.flows):
            x = flow.inverse(x)

        return x

    def sample(self, num_samples):
        """
        Generate new samples by sampling from base distribution and applying inverse flow.
        """
        # Sample from base distribution N(0,I)
        z = self.base_dist.sample((num_samples,))

        # Apply inverse transformation to get data samples
        x = self.inverse(z)

        return x

# =============================================================================
# MODEL INITIALIZATION AND TRAINING
# =============================================================================

model = NormalizingFlow(image_size, hidden_size, num_flows).to(device)
print(f"Normalizing Flow model with {num_flows} coupling layers:")
print(f"Base distribution: {model.base_dist}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# =============================================================================
# TRAINING LOOP
# =============================================================================

print("Starting normalizing flow training...")
total_step = len(data_loader)

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    total_log_likelihood = 0

    for i, (images, _) in enumerate(data_loader):
        # Get actual batch size (last batch may be smaller)
        actual_batch_size = images.shape[0]
        images = images.reshape(actual_batch_size, -1).to(device)

        # Forward pass: compute negative log likelihood
        _, log_likelihood = model(images)

        # Loss: maximize log likelihood = minimize negative log likelihood
        loss = -log_likelihood.mean()

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_log_likelihood += log_likelihood.mean().item()

        if (i+1) % 100 == 0:
            print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}, Log Likelihood: {:.4f}'
                  .format(epoch, num_epochs, i+1, total_step,
                          loss.item(), log_likelihood.mean().item()))

    # Average loss and likelihood for the epoch
    avg_loss = total_loss / len(data_loader)
    avg_log_likelihood = total_log_likelihood / len(data_loader)
    print('Epoch [{}/{}], Average Loss: {:.4f}, Average Log Likelihood: {:.4f}'
          .format(epoch, num_epochs, avg_loss, avg_log_likelihood))

    # =====================================================================
    # GENERATE IMAGES EVERY 10 EPOCHS
    # =====================================================================

    if (epoch+1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            print(f"Generating samples at epoch {epoch+1}...")

            # Sample from the learned distribution
            samples = model.sample(16)  # Generate 16 images

            # Denormalize from [-1,1] to [0,1] for saving
            samples = (samples + 1) / 2
            samples = samples.clamp(0, 1)

            # Reshape and save
            samples = samples.reshape(16, 1, 28, 28)
            save_image(samples, f'flow_generated_images/gen_epoch_{epoch+1}.png', nrow=4)

print("Normalizing flow training completed!")
print("Check 'flow_generated_images' for generated samples.")
print("\nNormalizing Flow Insights:")
print("- Loss should decrease and log likelihood should increase over training")
print("- Exact likelihood computation allows for quantitative evaluation")
print("- Bijective nature enables both generation and density estimation")
print("- Flow models can be used for anomaly detection and data compression")
print("- Unlike GANs/VAEs, there's no latent variable approximation")
