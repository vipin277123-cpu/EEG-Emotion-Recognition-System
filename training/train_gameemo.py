import tensorflow as tf

from sklearn.model_selection import train_test_split

from preprocessing.gameemo_preprocessing import (
    load_gameemo_data
)

from models.cnn_bilstm_model import (
    build_cnn_bilstm_model
)

# =========================
# LOAD DATA
# =========================
X, y = load_gameemo_data(
    "Datasets/GAMEEMO"
)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# BUILD MODEL
# =========================
model = build_cnn_bilstm_model(
    input_shape=(X.shape[1], X.shape[2]),
    num_classes=4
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
    epochs=10,
    batch_size=2
)

# =========================
# SAVE MODEL
# =========================
model.save(
    "saved_models/gameemo_model.h5"
)

print("GAMEEMO model saved!")
