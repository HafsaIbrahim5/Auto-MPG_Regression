# 🚗 Auto-MPG Predictor — ANN Regression

> **Predicting car fuel efficiency (MPG) using a multi-layer Artificial Neural Network**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-blue?style=flat-square)](https://scikit-learn.org)

---

## 📌 Project Overview

This project builds and deploys a **feedforward ANN (Artificial Neural Network)** to predict the **fuel efficiency (MPG – Miles Per Gallon)** of automobiles based on their technical specifications.

The interactive Streamlit app covers the **complete ML pipeline**: data exploration → preprocessing → model design → training → evaluation → live prediction.

---

## 🧠 Model Architecture

```
Input (9 features)
    ↓
Dense(16, activation='relu')
    ↓
Dense(16, activation='relu')
    ↓
Dense(16, activation='relu')
    ↓
Dense(1)  ← MPG output (linear)
```

**Training Config:**
- Loss: Mean Squared Error (MSE)
- Optimizer: Adam
- Callbacks: EarlyStopping, ReduceLROnPlateau
- Normalization: StandardScaler (Z-score)

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | UCI ML Repository |
| Records | 392 (after cleaning) |
| Features | 9 (cylinders, displacement, horsepower, weight, acceleration, model_year, UK, Europe, USA) |
| Target | MPG (continuous) |
| Era | 1970–1982 |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/HafsaIbrahim5/<repo-name>.git
cd <repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

---

## ✨ App Features

| Page | Description |
|---|---|
| 🏠 Home | Project overview, pipeline, feature descriptions |
| 📊 Dataset Explorer | Filter, browse, and download the dataset |
| 🔬 EDA & Visualizations | Distributions, correlations, origin analysis, scatter plots |
| 🧠 Model Architecture | Network diagram + layer configuration table |
| ⚙️ Hyperparameter Tuning | Train live with custom layers, units, activation, optimizer |
| 📈 Model Evaluation | MSE, RMSE, MAE, R², MAPE, residual plots, Q-Q plot |
| 🔮 Live Prediction | Real-time MPG prediction with efficiency gauge |
| 👤 About | Developer profile and project info |

---

## 👤 Author

**Hafsa Ibrahim** — AI & Machine Learning Engineer

- 🔗 [LinkedIn](https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/)
- 💻 [GitHub](https://github.com/HafsaIbrahim5)

---

## 📚 Reference

> Quinlan, R. (1993). *Auto-MPG Dataset*. UCI Machine Learning Repository.
> https://archive.ics.uci.edu/ml/datasets/auto+mpg
