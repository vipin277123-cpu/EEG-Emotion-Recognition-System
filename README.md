# 🧠 EEG Emotion Recognition System

Deep Learning based EEG Emotion Recognition System using CNN-BiLSTM architecture with GAMEEMO, DEAP, and SEED datasets.

---

# 🚀 Features

- EEG signal preprocessing
- CNN + BiLSTM deep learning model
- Emotion prediction using EEG signals
- Streamlit web application
- Multi-dataset support
- GPU accelerated TensorFlow training

---

# 📂 Project Structure

```bash
EEG-Emotion-Recognition-System/
│
├── app/
│   └── app.py
│
├── models/
│   ├── cnn_model.py
│   ├── lstm_model.py
│   └── cnn_bilstm_model.py
│
├── preprocessing/
│   ├── gameemo_preprocessing.py
│   ├── deap_preprocessing.py
│   └── seed_preprocessing.py
│
├── training/
│   ├── train_gameemo.py
│   ├── train_deap.py
│   └── train_seed.py
│
├── saved_models/
│
├── results/
│
├── requirements.txt
├── .gitignore
└── README.md
````

---

# 🧪 Datasets Used

## 1. GAMEEMO Dataset

EEG signals collected during gameplay emotion analysis.

## 2. DEAP Dataset

Dataset for Emotion Analysis using Physiological Signals.

## 3. SEED Dataset

SJTU Emotion EEG Dataset.

---

# 🧠 Model Architecture

* Conv1D
* MaxPooling1D
* BatchNormalization
* BiLSTM
* Dense Layers
* Softmax Output

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/vipin277123-cpu/EEG-Emotion-Recognition-System.git
```

## Create Virtual Environment

```bash
py -3.10 -m venv tfenv
```

## Activate Environment

### PowerShell

```bash
.\tfenv\Scripts\Activate.ps1
```

## Install Requirements

```bash
pip install -r requirements.txt
```

---

# ▶️ Train Model

## GAMEEMO

```bash
python -m training.train_gameemo
```

## DEAP

```bash
python -m training.train_deap
```

## SEED

```bash
python -m training.train_seed
```

---

# 🌐 Run Streamlit App

```bash
streamlit run app/app.py
```

---

# 📊 Results

* Validation Accuracy: ~82%
* CNN-BiLSTM based emotion classification
* Real-time prediction using Streamlit UI

---

# 🖥️ Technologies Used

* Python
* TensorFlow
* NumPy
* Pandas
* Scikit-learn
* Streamlit

---

# 📌 Future Improvements

* Real EEG headset integration
* FastAPI backend
* MLOps pipeline
* Model deployment
* Real-time EEG visualization

---

# 👨‍💻 Author

Vipin Sharma

M.Sc Data Science
Banaras Hindu University

GitHub:
https://github.com/vipin277123-cpu
