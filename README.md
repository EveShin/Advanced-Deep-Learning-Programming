# Advanced Deep Learning Programming

This repository contains a comprehensive collection of deep learning implementations using PyTorch, progressing from fundamental optimization principles to state-of-the-art computer vision architectures based on recent research papers.

## Repository Structure and Learning Content

### 1. Basics
Understanding visual data distribution and fundamental gradient descent principles.

- **gauss_visualizer.py**: Generates 2D Gaussian distribution data using `numpy.random.normal` and visualizes it in OpenCV coordinate system to understand the relationship between mean (mu) and spread (sigma).
- **noise_to_target.py**: Implements optimization process from random noise tensor to target image using MSE Loss and gradient updates (`random_tensor - lr * grad`).

### 2. NeuralNet
Exploring non-linear classification capabilities of Multi-Layer Perceptrons (MLP) and evolution with layer depth.

- **binary_mlp.py**:
  - V1: Basic linear classification using single layer with Sigmoid activation
  - V2: Layer deepening through addition of hidden layers
  - V3: Deep neural network implementation using ReLU activation to solve gradient vanishing problem

### 3. AlexNet
Implementation of the architecture that initiated the modern Deep Learning era with GPU-accelerated training.

- **AlexNet_function.py**: Designs architecture with 11x11 large kernels, 5 convolutional layers, and MLP structure with Dropout.
- **AlexNet_main.py**: Builds GPU-accelerated computation pipeline using zipfile-based data loading and `torch.cuda`.

### 4. Attention
Implementing mechanisms that allow models to focus on key information by weighting specific features.

- **function.py / main.py**: Integrates attention mechanisms such as SE (Squeeze-and-Excitation) modules into ResNet structure to recalibrate channel-wise relationships.

### 5. Augmentation
Techniques to overcome data scarcity and improve model generalization performance.

- **Data Augmentation.py**: Applies preprocessing techniques like Flip and Rotation in real-time during mini-batch training loops using OpenCV.

### 6. CNN
Utilizing convolutional layers that preserve spatial information and efficient model management.

- **cnn_function.py**: Implements structured CNN architecture using Sequential modules and practices feature extraction process.
- **cnn_main.py**: Builds model save and restore system using `state_dict` to resume training from checkpoints.

### 7. DenseNet
Learning architecture that maximizes information flow through feature map concatenation between layers.

- **dense_function.py**: Implements Dense Blocks that combine outputs of all layers using `torch.cat` and Transition Layers that compress channel dimensions.
- **dense_main.py**: Automates design of complex layer structures like DenseNet-121 using `ModuleList` and loops.

### 8. FCN
Semantic Segmentation technology for classifying every pixel in an image.

- **fcn_network.py**: Implements VGG backbone-based FCN-32s and FCN-8s models for refined boundary restoration.
- **fcn_main.py**: Maps pixel indices to actual colors using `VOC_COLORMAP` and visualizes prediction results.

### 9. ResNet
Learning deep networks by overcoming gradient vanishing through Residual Learning.

- **resnet_function.py**: Designs basic Residual Blocks and Bottleneck structures for computational efficiency.
- **resnet_main.py**: Compares training stability of ResNet-18, ResNet-50, and Pre-activation structures for performance improvement.

### 10. U-Net
Symmetric encoder-decoder architecture specialized for medical imaging.

- **network_unet_.py**: Maximizes pixel-level precision through skip-connections that directly transfer encoder features to decoder.
- **main_unet_.py**: Performs pixel accuracy measurement and model validation loops for segmentation evaluation.

### 11. VGG
Learning the standard of modern neural network design by deeply stacking small 3x3 filters.

- **vgg_function.py**: Practices changes in feature extraction performance of VGG-16 and VGG-19 models through repetitive composition of convolutional blocks.

## Key Learning Points

### GPU Acceleration
- Activation of `torch.cuda` and acceleration of tensor operations for data and models

### Performance Metrics
- Implementation of Top-1/Top-5 Accuracy for classification
- Pixel Accuracy for segmentation tasks

### Data Management
- Memory-efficient I/O logic by loading images directly from compressed files (zip)

## Technical Stack

- **Framework**: PyTorch
- **Computer Vision**: OpenCV
- **Numerical Computing**: NumPy
- **Hardware Acceleration**: CUDA

## Prerequisites

```bash
pip install torch torchvision opencv-python numpy
```

## Usage

Each module can be run independently. Navigate to the respective directory and execute the main script:

```bash
python <module_name>_main.py
```

## Learning Path

1. Start with **Basics** to understand fundamental optimization principles
2. Progress through **NeuralNet** and **CNN** for core deep learning concepts
3. Explore classical architectures: **AlexNet**, **VGG**, **ResNet**
4. Study advanced concepts: **Attention**, **DenseNet**
5. Apply to specialized tasks: **FCN**, **U-Net** for segmentation
6. Enhance with **Augmentation** techniques
