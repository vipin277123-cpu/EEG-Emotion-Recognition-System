from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    BatchNormalization
)

def build_lstm_model(input_shape, num_classes):

    model = Sequential()

    # LSTM Layer
    model.add(
        LSTM(
            128,
            return_sequences=False,
            input_shape=input_shape
        )
    )

    model.add(BatchNormalization())

    model.add(Dropout(0.5))

    # Dense Layer
    model.add(Dense(64, activation='relu'))

    model.add(Dropout(0.5))

    # Output Layer
    model.add(
        Dense(
            num_classes,
            activation='softmax'
        )
    )

    return model

