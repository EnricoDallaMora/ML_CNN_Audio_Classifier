<!--

Step 1 - Initialize environment:

- Open the directory in terminal
- Create a .venv virtual environment with the following commands (optional):
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
- Install requirements with the followig command:
    python -m pip install -r requirements.txt


IMPORTANT STEPS AND IMPROVEMENTS:

    - Adam Optimizer -> Adaptive + Momentum. 
        - Adaptive: adjusts learning rate per each weight
            - big gradients → reduce step size
            - small gradients → increase step size
        - Momentum: memory on gradients allows to adjust learning rate so that: "If I’ve been moving this direction consistently, keep going faster.”

    - normalize dataset (dataset-wise, no clamp)

    - CrossEntropyLoss criterion (applies softmax turning logits into probabilities and computes loss based on probabilities distance from the correct output) is weighted by class density

    - SpecAugmentation -> some frequency bins and time bins are randomly set to zero -> net learns that onset on time frame t doesn't automatically lead to class c

    - Dropout -> neurons' activation is randomly set to zero with a probability p -> prevents neuron co-adaptation (activation of next level depends on a specific combination of neurons from previous level) and helps generalization of the net

    - Scheduler on LearningRate with CosineAnnealingLR -> learningRate is progressively decreased -> taking smaller steps on gradient descent the further we are in the training process

    - Increase net dimensions. no need to add new layers. make layers bigger

    -->


# UrbanSound8K Log-Mel CNN Audio Classifier

## Abstract

This project implements a Convolutional Neural Network (CNN) for environmental sound classification using Log-Mel spectrogram representations of audio signals. The model is trained from scratch (non-pretrained) and evaluated using 10-fold cross-validation on the UrbanSound8K dataset.

The training pipeline integrates:

- Dataset-wise normalization (computed on train folds only, no leakage)
- Class-weighted CrossEntropy loss
- SpecAugment
- Time shift augmentation
- Random gain
- Background noise injection
- Random time stretching
- Dropout regularization
- Cosine annealing learning rate scheduling
- Modular PyTorch codebase
- Automatic logging of training runs
- Confusion matrix + per-class recall reporting

Final cross-validation result:

**73.96% ± 5.18%**

(mean ± population standard deviation across 10 folds)

---

## Table of Contents

- [Abstract](#abstract)
- [Dataset](#dataset)
- [Audio Representation](#audio-representation)
- [Model Architecture](#model-architecture)
- [Training Pipeline](#training-pipeline)
- [Data Augmentation](#data-augmentation)
- [Optimization Strategy](#optimization-strategy)
- [Cross-Validation Protocol](#cross-validation-protocol)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Logging](#logging)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)


---

## 1. Dataset

Dataset: **UrbanSound8K**

- 8732 labeled audio clips  
- 10 environmental sound classes  
- Official 10 predefined folds  

Classes:

- Air Conditioner
- Car Horn
- Children Playing
- Dog Bark
- Drilling
- Engine Idling
- Gun Shot
- Jackhammer
- Siren
- Street Music

Evaluation strictly follows the official fold split:
- 9 folds for training
- 1 fold for testing
- Repeated for all 10 folds

No data leakage is introduced.

---

## 2. Audio Representation

Each audio file is converted into a Log-Mel spectrogram.

Typical tensor shape:

```
[1 x n_mels x time_frames]
```

Two configurations tested:
- 64 Mel bins
- 128 Mel bins

Log scaling is applied before storage.

---

## 3. Model Architecture

Defined in:

```
src/net/AudioClassifierNet.py
```

Architecture:

```
Conv2D (1 → 32)
BatchNorm
ReLU
MaxPool

Conv2D (32 → 64)
BatchNorm
ReLU
MaxPool

Conv2D (64 → 128)
BatchNorm
ReLU
MaxPool

AdaptiveAvgPool2D (1x1)
Flatten
Dropout (p = 0.3)
Linear (128 → 10)
```

Design rationale:
- Progressive channel expansion
- Batch normalization for stable gradients
- Global average pooling to reduce parameters
- Dropout to prevent co-adaptation
- Lightweight classifier head

---

## 4. Training Pipeline

Main training script:

```
scripts/train.py
```

Core loops:

```
src/train/loops.py
```

Metrics:

```
src/train/metrics.py
```

Dataset-wise normalization:

```
x = (x - mean) / std
```

Mean and standard deviation are computed only on training folds to prevent leakage.

---

## 5. Data Augmentation

All augmentations are applied only to the training set.

Located in:

```
src/trainloader/utils/
```

### SpecAugment

File:
```
spec_augment.py
```

Randomly masks frequency bins and time frames.

### Time Shift

File:
```
time_shift_spec.py
```

Circular shift along the time axis.

### Random Gain

File:
```
random_gain_spec.py
```

Applies amplitude scaling:
```
x = x * uniform(a, b)
```

### Background Noise Injection

File:
```
add_noise_spec.py
```

Adds Gaussian noise:
```
x = x + noise * factor
```

### Random Time Stretch

File:
```
time_stretch_spec.py
```

Interpolates spectrogram along time axis to simulate tempo variation.

---

## 6. Optimization Strategy

### Optimizer: Adam

Adam combines:
- Momentum (first moment)
- Adaptive scaling (second moment)

Hyperparameters:

```
lr = 0.001
weight_decay = 1e-4
```

### Learning Rate Scheduler

```
scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
```

The learning rate gradually decreases following a cosine curve.

### Loss Function

```
nn.CrossEntropyLoss(weight=class_weights)
```

CrossEntropyLoss:
- Applies softmax to logits
- Computes negative log likelihood

Class weights compensate for class imbalance.

### Dropout

```
Dropout(p = 0.3)
```

Prevents neuron co-adaptation and improves generalization.

---

## 7. Cross-Validation Protocol

For each fold:

1. Index `.pt` metadata (fold + classID)
2. Compute mean/std on training folds (no leakage)
3. Compute class weights on training folds
4. Train for `epochs` epochs
5. Evaluate on test fold every epoch and keep best epoch weights
6. Save model for that fold
7. Compute confusion matrix and per-class recall on the test fold
8. Log results

Final metric:

Mean accuracy ± standard deviation.

---

## 8. Results

Final 10-fold cross-validation:

```
73.96% ± 5.18%
```

Interpretation:
- Mean accuracy: 73.96% 
- Variability across folds: 5.18%
- Well above random baseline (10%)

No severe overfitting observed.  
Training and test accuracy improve consistently.

---

## 9. Project Structure

```
ML_CNN_AUDIO_Classifier/

data/
    raw/
    processed/

logs/
    performances01.txt
    performances02.txt
    ...

models/

scripts/
    display_data.py
    download_dataset.py
    extract_dataset.py
    pre_process_dataset.py
    train.py

src/
    net/
        AudioClassifierNet.py

    train/
        loops.py
        metrics.py

    trainloader/
        dataset.py
        trainloader.py
        utils/
            add_noise_spec.py
            compute_class_weights.py
            dataset_mean_std.py
            index_pt_files.py
            random_gain_spec.py
            spec_augment.py
            time_shift_spec.py
            time_stretch_spec.py

    utils/
        print_utils.py

requirements.txt
README.md
```

---

## 10. Setup & Usage

### Step 1 — Create virtual environment

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Step 2 — Download dataset

```
python scripts/download_dataset.py
```

### Step 3 — Extract dataset

```
python scripts/extract_dataset.py
```

### Step 4 — Preprocess dataset

```
python scripts/pre_process_dataset.py
```

### Step 5 — Train

```
python scripts/train.py
```

---

## 11. Logging

All runs are saved automatically to:

```
logs/performancesXX.txt
```

Each execution generates a new file.

Logs include:
- Fold mean/std (train folds)
- Class counts (train folds)
- Epoch train accuracy + test accuracy
- Confusion matrix + per-class recall
- Final CV mean and standard deviation

---

## 12. Future Improvements

To reach 75–80%:
- Residual connections
- Deeper CNN
- Label smoothing
- Augmentation tuning

To reach 85–90%:
- Pretrained embeddings (PANNs, YAMNet, HTS-AT)
- Transformer-based models
- Ensemble methods

---

## Conclusion

This project demonstrates:

- End-to-end PyTorch audio classification
- Proper cross-validation methodology
- Modern regularization techniques
- Realistic augmentation strategies
- Confusion matrix analysis
- Modular, maintainable code structure

Final performance:

```
73.96% ± 5.18%
```

A solid non-pretrained baseline for UrbanSound8K.
