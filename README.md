# Simple Image Generation Project

## What is Image Generation?

Image generation refers to the process of creating new images using machine learning models. Unlike traditional image editing or synthesis, ML-based image generation learns patterns from a dataset of existing images and uses that knowledge to produce novel images that resemble the training data.

### How Does It Work?

At a high level, image generation models learn a representation (or "latent space") of the data distribution. They can then sample from this learned distribution to generate new instances. The key challenge is to create models that produce high-quality, diverse images that aren't just memorizing the training data.

## Methods for Image Generation

There are several popular approaches:

1. **Generative Adversarial Networks (GANs)**: Two neural networks compete - a generator creates fake images, a discriminator tries to tell real from fake. Through training, the generator improves until it can fool the discriminator.

2. **Variational Autoencoders (VAEs)**: Encoder compresses images into a latent space, decoder reconstructs them. By sampling from the latent space, new images can be generated.

3. **Diffusion Models**: Gradually add noise to images, then learn to remove the noise. Very powerful but more complex.

4. **Flow-based Models**: Use normalizing flows to transform simple distributions into complex image distributions.

## What We're Implementing

This project includes four fundamental generative models:

### 1. Generative Adversarial Network (GAN) - `gan.py`

- **Dataset**: MNIST handwritten digits (28x28 grayscale images)
- **Generator**: Takes random noise as input, outputs fake images
- **Discriminator**: Classifies images as real or fake
- **Training**: Alternates between training discriminator and generator

This is one of the simplest yet effective image generation methods. The GAN will learn to generate new handwritten digits that look similar to the MNIST dataset.

**Architecture:**
- **Generator**: Fully connected layers with ReLU activations, final Tanh for image output
- **Discriminator**: Fully connected layers with LeakyReLU, final Sigmoid for binary classification
- **Loss**: Binary Cross Entropy
- **Optimizer**: Adam for both networks

### 2. Variational Autoencoder (VAE) - `vae.py`

- **Dataset**: Same MNIST dataset
- **Encoder**: Maps images to probabilistic latent distribution (mean + variance)
- **Decoder**: Reconstructs images from latent samples
- **Reparameterization Trick**: Enables gradient flow through stochastic sampling
- **Loss**: Reconstruction loss + KL divergence regularization

VAEs learn a smooth latent space and can be used for both reconstruction and generation.

**Architecture:**
- **Encoder**: Maps 784 → 256 → 256 → (mean, log-variance) of latent space
- **Decoder**: Maps latent samples → 256 → 256 → 784
- **Latent Space**: 20-dimensional (much smaller than GAN's 64)
- **Loss**: Binary Cross Entropy + KL Divergence
- **Optimizer**: Adam

### 3. Denoising Diffusion Probabilistic Model (DDPM) - `diffusion.py`

- **Dataset**: Same MNIST dataset
- **Forward Process**: Gradually adds Gaussian noise over T=1000 timesteps
- **Reverse Process**: Learns to remove noise step by step to generate images
- **Denoising Network**: Simplified fully-connected network that predicts noise
- **Simplified Version**: No time conditioning for educational clarity

Diffusion models work by learning to reverse a gradual noising process.

**Architecture:**
- **Time Embedding**: Sinusoidal positional encoding for timestep conditioning
- **U-Net Denoising Network**: Convolutional encoder-decoder with skip connections
- **Diffusion Steps**: T=1000 timesteps with linear noise schedule
- **Loss**: Mean squared error between predicted and actual noise
- **Optimizer**: Adam with low learning rate (0.0001)
- **Features**: Batch normalization, SiLU activation, max pooling, transposed convolutions

### 4. Normalizing Flow (RealNVP) - `flow.py`

- **Dataset**: Same MNIST dataset
- **Coupling Layers**: Split input, transform one half using the other half
- **Affine Transformations**: Scale and shift operations for invertibility
- **Multiple Flows**: Stack 8 coupling layers for complex transformations
- **Bijective Mapping**: Exact invertible transformations between data and latent space

Flow-based models provide exact likelihood computation and invertible generation.

**Architecture:**
- **Coupling Networks**: Neural networks that compute scale/translation parameters
- **Affine Coupling Layers**: y = x * exp(s) + t with easy Jacobian computation
- **Base Distribution**: Standard multivariate normal N(0,I)
- **Flow Layers**: 8 alternating coupling layers for better mixing
- **Loss**: Negative log likelihood (exact, not approximate)
- **Optimizer**: Adam

## How to Run

### GAN Training:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the GAN: `python gan.py`
3. Generated images will be saved in the `generated_images/` directory

### VAE Training:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the VAE: `python vae.py`
3. Reconstructed images: `vae_reconstructed_images/`
4. Generated images: `vae_generated_images/`

### Diffusion Model Training:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the diffusion model: `python diffusion.py`
3. Generated images: `diffusion_generated_images/`

### Flow Model Training:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the flow model: `python flow.py`
3. Generated images: `flow_generated_images/`

## Expected Results

### GAN Results:
After training (may take several minutes on CPU), the generator should produce images that resemble handwritten digits. The quality will improve with more training epochs and potentially a GPU.

### VAE Results:
- **Reconstructions**: Show how well the model compresses/decompresses images
- **Generations**: Show creative samples from the learned latent space
- VAEs typically produce smoother, more consistent results than basic GANs
- The latent space interpolation allows for meaningful "walks" between digits

### Diffusion Model Results:
- **Early Training**: Very noisy, unrecognizable images
- **Mid Training**: Start to see digit-like structures emerging
- **Late Training**: High-quality, detailed digit generations with proper spatial structure
- **Characteristics**: Convolutional architecture captures spatial relationships much better
- **Training Time**: Slower than GAN/VAE due to 1000 diffusion steps per sample
- **Note**: U-Net architecture should produce much clearer digits than fully-connected version

### Flow Model Results:
- **Exact Likelihood**: Can compute precise log probabilities (unlike GANs/VAEs)
- **Invertible Generation**: Perfect reconstruction and generation capability
- **Training**: Log likelihood should increase steadily, loss should decrease
- **Quality**: Often produces clean, well-formed digits
- **Advantages**: No approximation errors, can be used for anomaly detection

## Next Steps

- Experiment with different datasets (CIFAR-10 for color images)
- Try different GAN architectures (DCGAN with convolutional layers)
- Implement convolutional versions of VAE and Diffusion models
- Add evaluation metrics like FID or Inception Score
- Try conditional generation (generate specific digits)
- Experiment with different diffusion schedules (cosine, sigmoid)
- Implement latent space interpolation for VAEs
- Add attention mechanisms to diffusion models
