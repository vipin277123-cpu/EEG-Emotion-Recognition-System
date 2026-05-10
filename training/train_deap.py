import tensorflow as tf

from sklearn.model_selection import train_test_split

from preprocessing.deap_preprocessing import (
    load_deap_subject
)

from models.cnn_bilstm_model import (
    build_cnn_bilstm_model
)

# =========================
# LOAD DEAP
# =========================
X, y = load_deap_subject(
    "Datasets/DEAP/data_preprocessed_python/s01.dat"
)

# Transpose for Conv1D
X = X.transpose(0, 2, 1)

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# MODEL
# =========================
model = build_cnn_bilstm_model(
    input_shape=(X.shape[1], X.shape[2]),
    num_classes=2
)

# =========================
# COMPILE
# =========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN
# =========================
model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=16
)

# =========================
# SAVE
# =========================
model.save(
    "saved_models/deap_model.h5"
)

print("DEAP model saved!")
