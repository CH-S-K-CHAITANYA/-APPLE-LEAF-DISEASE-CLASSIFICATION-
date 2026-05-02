# 🍎 Apple Leaf Disease Classification

A machine learning project for automated classification of apple leaf diseases using Decision Tree and Naive Bayes algorithms.

## 📋 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Models](#models)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Technologies](#technologies)
- [Author](#author)
- [License](#license)

## Overview

This project implements machine learning solutions to **automatically classify apple leaf diseases** using image analysis. The system can identify four different conditions in apple leaves:

- 🔴 Apple Scab
- ⚫ Black Rot
- 🟠 Cedar Apple Rust
- 🟢 Healthy

By leveraging Decision Tree and Naive Bayes algorithms, we provide an efficient and interpretable system for early disease detection, enabling farmers to take preventive action and improve crop health.

## Problem Statement

Apple diseases like scab, black rot, and cedar apple rust pose significant threats to apple cultivation, causing:

- 💰 Crop loss and reduced yield
- 🌾 Undetected disease spread
- 🧪 Unnecessary pesticide usage
- 📉 Lower farm profitability

This project develops an **automated, accurate, and interpretable solution** for rapid disease detection at the leaf level, enabling:

- Early intervention
- Targeted treatment
- Reduced pesticide use
- Improved farm productivity

## Dataset

### Overview

- **Total Samples**: 9,714 RGB images
- **Training Set**: 7,771 images (80%)
- **Validation Set**: 1,943 images (20%)
- **Image Size**: 128×128 pixels (standardized)
- **Format**: RGB color images (3 channels)

### Class Distribution

| Class            | Description                 | Train Count | Val Count | Total |
| ---------------- | --------------------------- | ----------- | --------- | ----- |
| Apple Scab       | Olive-brown, scabby lesions | 2,016       | 504       | 2,520 |
| Black Rot        | Circular, dark lesions      | 1,987       | 497       | 2,484 |
| Cedar Apple Rust | Yellow-orange spots         | 1,760       | 440       | 2,200 |
| Healthy          | No disease                  | 2,008       | 502       | 2,510 |

### Data Characteristics

✅ Balanced class distribution  
✅ Good visibility of disease symptoms  
✅ Diverse lighting conditions  
✅ Real-world variations captured

## Models

### 1. Decision Tree Classifier

A tree-based model that makes predictions through a series of binary decisions based on feature values.

**Configuration:**

```python
DecisionTreeClassifier(
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5
)
```

**Advantages:**

- ✅ Highly interpretable - easy to visualize decision rules
- ✅ No feature scaling required
- ✅ Fast inference time
- ✅ Captures non-linear relationships

**Use Cases:**

- Real-time inference
- Interpretability-focused applications
- Resource-constrained environments

---

### 2. Gaussian Naive Bayes

A probabilistic classifier based on Bayes' theorem, assuming feature independence given the class.

**Mathematical Foundation:**

```
P(Class|Features) = P(Features|Class) × P(Class) / P(Features)
```

**Advantages:**

- ✅ Probabilistic predictions
- ✅ Fast training
- ✅ Works well with limited data
- ✅ Provides confidence scores

**Use Cases:**

- Confidence-aware predictions
- Probabilistic analysis
- Quick baseline model

---

## Features

- 🖼️ **Image Processing**: Automated feature extraction from leaf images
- 📊 **Feature Engineering**: Extraction of color, texture, and histogram features
- 🤖 **Dual Model Approach**: Both interpretable (Decision Tree) and probabilistic (Naive Bayes) models
- 📈 **Comprehensive Evaluation**: Accuracy, Precision, Recall, and F1-Score metrics
- 🎯 **Model Comparison**: Detailed analysis of algorithm performance
- 📉 **Visualization**: Confusion matrices, feature importance, and prediction distributions

## Project Structure

```
Ml_proj3/
├── README.md                 # Project documentation
├── main.ipynb               # Main implementation notebook
├── report.md                # Detailed technical report
├── dataset/
│   ├── train/               # Training images (80%)
│   │   ├── Apple___Apple_scab/
│   │   ├── Apple___Black_rot/
│   │   ├── Apple___Cedar_apple_rust/
│   │   └── Apple___healthy/
│   └── val/                 # Validation images (20%)
│       ├── Apple___Apple_scab/
│       ├── Apple___Black_rot/
│       ├── Apple___Cedar_apple_rust/
│       └── Apple___healthy/
└── models/
    └── metadata_v1.txt      # Model metadata
```

## Installation

### Prerequisites

- Python 3.7+
- Jupyter Notebook
- pip (Python package manager)

### Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn opencv-python pillow
```

Or install from requirements:

```bash
pip install -r requirements.txt
```

### Step-by-Step Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/CH-S-K-CHAITANYA/Ml_proj3.git
   cd Ml_proj3
   ```

2. **Create virtual environment** (recommended)

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn opencv-python pillow
   ```

4. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook main.ipynb
   ```

## Usage

### Running the Analysis

1. Open `main.ipynb` in Jupyter Notebook
2. Execute cells sequentially:
   - **Data Loading**: Loads training and validation images
   - **Feature Extraction**: Extracts color, texture, and histogram features
   - **Data Preprocessing**: Normalizes and prepares features
   - **Model Training**: Trains both Decision Tree and Naive Bayes models
   - **Evaluation**: Computes performance metrics and visualizations
   - **Comparison**: Analyzes algorithm performance

### Making Predictions

To classify a new apple leaf image:

```python
# Load and preprocess image
from PIL import Image
import numpy as np

image = Image.open('path/to/leaf_image.jpg')
image = image.resize((128, 128))
features = extract_features(image)  # See notebook for feature extraction

# Predict with Decision Tree
dt_prediction = dt_model.predict([features])

# Predict with Naive Bayes
nb_prediction = nb_model.predict([features])
nb_confidence = nb_model.predict_proba([features])
```

## Results

### Model Performance Comparison

The models are evaluated using:

- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of Precision and Recall

Detailed results and visualizations are available in:

- 📊 `main.ipynb` - Interactive results with plots
- 📄 `report.md` - Comprehensive technical report

### Key Findings

- Both models achieve strong performance on disease classification
- Decision Tree provides interpretable decision rules
- Naive Bayes offers probabilistic confidence estimates
- Feature engineering captures disease-specific patterns
- Balanced dataset supports reliable cross-algorithm comparison

## Technologies

- **Programming Language**: Python 3
- **Libraries**:
  - `scikit-learn` - Machine learning algorithms
  - `numpy` - Numerical computing
  - `pandas` - Data manipulation
  - `matplotlib` - Visualization
  - `seaborn` - Advanced plotting
  - `opencv-python` - Image processing
  - `pillow` - Image handling

- **Development**: Jupyter Notebook

## Author

**CH-S-K-CHAITANYA**

- GitHub: [@CH-S-K-CHAITANYA](https://github.com/CH-S-K-CHAITANYA)
- LinkedIn: [chskchaitanya](https://www.linkedin.com/in/chskchaitanya)

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## Acknowledgments

- Dataset sourced from agricultural research repositories
- Inspired by real-world challenges in crop disease management
- Thanks to the scikit-learn and OpenCV communities

---

**Last Updated**: May 2, 2026
