# 😷 Face Mask Detection using CNN (Deep Learning Project)

<p align="center">
  <img src="https://img.shields.io/badge/Python-DeepLearning-blue?style=for-the-badge&logo=python">
  <img src="https://img.shields.io/badge/TensorFlow-CNN-orange?style=for-the-badge&logo=tensorflow">
  <img src="https://img.shields.io/badge/ComputerVision-Image%20Classification-green?style=for-the-badge">
  <img src="https://img.shields.io/badge/Project-DeepLearning%20Portfolio-black?style=for-the-badge">
</p>

<p align="center">
🚀 A Deep Learning based <b>Face Mask Detection System</b> built using Convolutional Neural Networks (CNN).  
This project demonstrates real-world Computer Vision skills including image preprocessing, CNN architecture design, model training, and deployment-ready prediction workflows.
</p>

---

## 📌 Table of Contents

* [✨ Project Overview](#-project-overview)
* [🧠 Model Architecture](#-model-architecture)
* [🚀 Features](#-features)
* [⚙️ Tech Stack](#️-tech-stack)
* [📂 Project Structure](#-project-structure)
* [📊 Dataset](#-dataset)
* [🧪 Model Training](#-model-training)
* [🔮 Prediction Workflow](#-prediction-workflow)
* [📈 Results](#-results)
* [🧑‍💻 Skills Demonstrated](#-skills-demonstrated)
* [⚡ Installation](#️-installation)
* [▶️ How to Run](#️-how-to-run)
* [📬 Author](#-author)

---

# ✨ Project Overview

This project uses a **Convolutional Neural Network (CNN)** to classify images into:

✅ With Mask
❌ Without Mask

The system processes face images, extracts visual patterns using deep learning, and predicts mask presence with high accuracy.

It simulates a real-world AI safety monitoring solution.

---

# 🧠 Model Architecture

The CNN model consists of:

* Conv2D layers for feature extraction
* MaxPooling layers for dimensionality reduction
* Fully Connected Dense layers
* Dropout layers to prevent overfitting
* Sigmoid-based output layer for classification

Pipeline:

```
Input Image → CNN Feature Extraction → Dense Layers → Mask Prediction
```

---

# 🚀 Features

* 😷 Real-time mask detection logic
* 🧠 Custom CNN architecture
* 📸 Image preprocessing pipeline
* 📊 Training & validation visualization
* ⚡ Deployment-ready inference code
* 🧩 Clean deep learning workflow

---

# ⚙️ Tech Stack

| Technology         | Purpose             |
| ------------------ | ------------------- |
| Python             | Core Programming    |
| TensorFlow / Keras | CNN Model Training  |
| NumPy              | Data Processing     |
| OpenCV             | Image Handling      |
| PIL                | Image Preprocessing |
| Matplotlib         | Visualization       |

---

# 📂 Project Structure

```
Face-Mask-Detection-CNN
│
├── app.py                 # Prediction / Streamlit logic
├── mask_predict.ipynb     # CNN Training Notebook
├── README.md              # Project Documentation
└── model.h5               # Trained CNN Model
```

---

# 📊 Dataset

Dataset contains two classes:

```
with_mask/
without_mask/
```

Images are resized to:

```
128 x 128 pixels
```

Labels:

```
1 → With Mask
0 → Without Mask
```

---

# 🧪 Model Training

Training includes:

* Image resizing & RGB conversion
* Normalization (pixel scaling)
* Train/Test split
* CNN training using Adam optimizer

Key Parameters:

```
Image Size: 128x128
Epochs: 5
Loss: sparse_categorical_crossentropy
Optimizer: Adam
```

---

# 🔮 Prediction Workflow

Prediction steps:

1️⃣ Upload or load image
2️⃣ Resize and normalize image
3️⃣ Pass through trained CNN
4️⃣ Get prediction probabilities
5️⃣ Output mask status

Output Example:

```
The person in the image is wearing a mask
```

---

# 📈 Results

Model evaluates on unseen test data and achieves strong performance in detecting mask presence.

Training Visualizations include:

* Accuracy vs Epoch
* Loss vs Epoch

---

# 🧑‍💻 Skills Demonstrated

This project showcases:

* Deep Learning (CNN)
* Computer Vision
* Image Classification
* Model Training & Evaluation
* Data Preprocessing
* Deployment-ready AI workflows

Also complements expertise in:

✔ Machine Learning
✔ Generative AI
✔ Agentic AI
✔ DSA & Software Engineering

---

# ⚡ Installation

Clone the repository:

```
git clone https://github.com/Vashishtha05/Face-Mask-Detection-CNN.git
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# ▶️ How to Run

Run the notebook to train:

```
mask_predict.ipynb
```

Or run prediction logic:

```
python app.py
```

---

# 📬 Author

**Vashishtha Verma**
AI/ML Engineer • Deep Learning Enthusiast • GenAI & Agentic AI Builder

Building intelligent systems using:

* Machine Learning
* Deep Learning
* Full-Stack AI Development
* Strong DSA Foundations

