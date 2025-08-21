# TOC Prediction Model: Convolutional Autoencoder + Backpropagation Neural Network (CAE-BPNN)

## Project Overview

This project implements a combined neural network model based on PyTorch for predicting Total Organic Carbon (TOC) content in shale oil from well logging data. The model combines a Convolutional Autoencoder (CAE) and a Backpropagation Neural Network (BPNN), fully utilizing both labeled and unlabeled data for training.

## Model Architecture

### 1. Convolutional Autoencoder (CAE)

**Encoder:**
- Input: 4 well logging curve features (GR, AC, CNL, DEN)
- Structure: 4-layer convolutional neural network
- Channels: 64, 32, 16, 8
- Each layer uses: BatchNorm, LeakyReLU, MaxPool, Dropout(0.2)

**Decoder:**
- Structure: Fully connected layers mapping encoded features back to original input dimensions
- Activation function: Tanh

### 2. BP Neural Network Predictor

- Input: Encoder output features
- Structure: 4-layer fully connected network
- Neurons: 32, 128, 64, 32
- Each layer uses: BatchNorm, LeakyReLU, Dropout(0.2)
- Output: TOC prediction value

### 3. Residual Branch

- Input: Original features
- Structure: 3-layer convolutional network
- Channels: 32, 16, 4
- Activation function: ReLU
- Output: Auxiliary TOC prediction value

Final prediction = BPNN prediction + Residual branch prediction

## Training Process

### 1. Unsupervised Learning Phase
- Train the autoencoder using unlabeled well logging data
- Objective: Minimize reconstruction error
- Optimizer: AdamW
- Learning rate scheduling: Cosine annealing

### 2. Supervised Learning Phase
- Freeze autoencoder encoder weights
- Combine encoder, BP network, and residual branch
- End-to-end training using labeled data
- Data augmentation: Random noise, feature perturbation, feature masking
- 5-fold cross-validation
- Early stopping mechanism to prevent overfitting
- Gradient clipping for stable training

## Model Performance

On the test set:
- R² score: 0.4571
- RMSE: 0.6041

## File Description

- `ae_bp_toc_prediction.py`: Main model implementation and training code
- `predict_toc.py`: Code for making predictions using the trained model
- `output/`: Contains training results, model files, and visualization charts

## Usage

### Training the Model
```bash
python ae_bp_toc_prediction.py
```

### Making Predictions with the Model
```bash
python predict_toc.py
```

## Implementation Details

1. **Data Processing**
   - Automatic recognition of common well logging curve column names
   - Handling missing values
   - Data standardization

2. **Autoencoder Feature Extraction**
   - Convolutional operations to extract spatial relationships in features
   - Pooling layers to reduce feature dimensions
   - Fully connected layers to reconstruct input data

3. **Residual Connections**
   - Preserve original signal features
   - Mitigate vanishing gradient problem
   - Improve prediction accuracy

4. **Regularization Techniques**
   - BatchNorm for stable training
   - Dropout to prevent overfitting
   - Early stopping mechanism to avoid over-training
