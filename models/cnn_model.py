from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

def build_cnn_model(input_shape, num_classes):

    model = Sequential()

    # CNN Block 1
    model.add(
        Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu',
            input_shape=input_shape
        )
    )

    model.add(BatchNormalization())

    model.add(MaxPooling1D(pool_size=2))

    # CNN Block 2
    model.add(
        Conv1D(
            filters=128,
            kernel_size=3,
            activation='relu'
        )
    )

    model.add(BatchNormalization())

    model.add(MaxPooling1D(pool_size=2))

    # Flatten
    model.add(Flatten())

    # Dense Layers
    model.add(Dense(128, activation='relu'))

    model.add(Dropout(0.5))

    # Output
    model.add(
        Dense(
            num_classes,
            activation='softmax'
        )
    )

    return model
