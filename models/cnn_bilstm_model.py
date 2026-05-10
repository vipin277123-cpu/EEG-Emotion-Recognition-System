
from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    BatchNormalization
)

def build_cnn_bilstm_model(
    input_shape,
    num_classes
):

    model = Sequential()

    # =========================
    # CNN BLOCK 1
    # =========================
    model.add(
        Conv1D(
            filters=32,
            kernel_size=3,
            activation='relu',
            input_shape=input_shape
        )
    )

    model.add(
        BatchNormalization()
    )

    model.add(
        MaxPooling1D(
            pool_size=2
        )
    )

    # =========================
    # CNN BLOCK 2
    # =========================
    model.add(
        Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu'
        )
    )

    model.add(
        BatchNormalization()
    )

    model.add(
        MaxPooling1D(
            pool_size=2
        )
    )

    # =========================
    # BiLSTM
    # =========================
    model.add(
        Bidirectional(
            LSTM(
                32,
                return_sequences=False
            )
        )
    )

    # =========================
    # DROPOUT
    # =========================
    model.add(
        Dropout(0.3)
    )

    # =========================
    # DENSE
    # =========================
    model.add(
        Dense(
            32,
            activation='relu'
        )
    )

    # =========================
    # OUTPUT
    # =========================
    model.add(
        Dense(
            num_classes,
            activation='softmax'
        )
    )

    return model
