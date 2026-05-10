import tensorflow as tf

from sklearn.model_selection import train_test_split

from preprocessing.seed_preprocessing import (
    load_seed_data
)

from models.cnn_bilstm_model import (
    build_cnn_bilstm_model
)

# =========================
# LOAD SEED
# =========================
X, y = load_seed_data(
    "Datasets/SEED/DatasetCaricatoNoImage.npz"
)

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
    num_classes=3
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
    batch_size=32
)

# =========================
# SAVE MODEL
# =========================
model.save(
    "saved_models/seed_model.h5"
)

print("SEED model saved!")
