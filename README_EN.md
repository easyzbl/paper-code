# TOC Prediction Model: Convolutional Autoencoder + Backpropagation Neural Network (CAE-BPNN)

This project implements a TOC (Total Organic Carbon) prediction model based on convolutional autoencoder and BP neural network, used for predicting TOC content in shale oil from well logging data.

## Model Architecture

The model consists of the following main components:

1. **Convolutional Autoencoder (CAE)**:
   - Encoder: 4-layer convolutional network, kernel size 3, with 64, 32, 16, 8 neurons respectively
   - Decoder: 4-layer transposed convolutional network, with 8, 16, 32, 64 neurons respectively
   - Each layer uses batch normalization, LeakyReLU activation, max pooling, and Dropout(0.2)
   - The last layer uses Tanh activation function

2. **BP Neural Network Predictor**:
   - 4-layer fully connected network with 32, 128, 64, 32 neurons
   - Each layer uses batch normalization, LeakyReLU activation, and Dropout(0.2)
   - Output layer predicts TOC value

3. **Residual Branch**:
   - 3-layer convolutional network with 32, 16, 4 neurons
   - ReLU activation function
   - Provides auxiliary predictions to improve overall accuracy

## Training Process

1. **Unsupervised Learning Phase**:
   - Train the autoencoder using unlabeled well logging data
   - Optimize the autoencoder to reconstruct input data

2. **Supervised Learning Phase**:
   - Freeze parameters of the autoencoder's encoder part
   - Train BP neural network and residual branch using labeled data
   - Apply 5-fold cross-validation
   - Use AdamW optimizer, gradient clipping, and early stopping mechanism
   - Cosine annealing learning rate scheduler to dynamically adjust learning rate

## Project File Structure

- `Maiye1_filtered.xlsx`: Labeled data for supervised learning
- `Unsupervised_data.xlsx`: Unlabeled data for unsupervised learning
- `output/`: Directory for output results
  - Model files
  - Prediction results
  - Visualization charts

## Usage

1. Install dependencies:
```bash
pip install torch numpy pandas matplotlib scikit-learn openpyxl
```

2. Run the model:
```bash
python ae_bp_toc_prediction.py
```

3. Results will be saved in the `output` directory.

## Model Features

- Hybrid architecture combining unsupervised and supervised learning
- Use of residual connections to improve prediction accuracy
- Application of data augmentation techniques to enhance model robustness
- 5-fold cross-validation to ensure model stability
- Early stopping mechanism to avoid overfitting
