import os
import streamlit as st
import numpy as np
import tensorflow as tf

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="EEG Emotion Recognition",
    layout="centered"
)

# =========================
# TITLE
# =========================
st.title("🧠 EEG Emotion Recognition")

st.write(
    "Deep Learning based EEG Emotion Recognition System"
)

# =========================
# BASE DIRECTORY
# =========================
BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

# =========================
# MODEL SELECTION
# =========================
model_option = st.selectbox(
    "Select Dataset Model",
    (
        "GAMEEMO",
        "DEAP",
        "SEED"
    )
)

# =========================
# MODEL PATH + LABELS
# =========================
if model_option == "GAMEEMO":

    model_file = "gameemo_model.h5"

    labels = [
        "Calm",
        "Boring",
        "Horror",
        "Funny"
    ]

elif model_option == "DEAP":

    model_file = "deap_model.h5"

    labels = [
        "Low Valence",
        "High Valence"
    ]

else:

    model_file = "seed_model.h5"

    labels = [
        "Negative",
        "Neutral",
        "Positive"
    ]

# =========================
# COMPLETE MODEL PATH
# =========================
model_path = os.path.join(
    BASE_DIR,
    "saved_models",
    model_file
)

# =========================
# LOAD MODEL
# =========================
try:

    if not os.path.exists(model_path):

        st.error(
            f"Model file not found:\n{model_path}"
        )

        st.stop()

    model = tf.keras.models.load_model(
        model_path
    )

    st.success(
        f"{model_option} model loaded successfully!"
    )

except Exception as e:

    st.error(
        f"Error loading model:\n{e}"
    )

    st.stop()

# =========================
# EEG INPUT
# =========================
st.sidebar.header(
    "EEG Feature Input"
)

features = []

for i in range(14):

    value = st.sidebar.number_input(
        f"Feature {i+1}",
        value=0.0,
        format="%.4f"
    )

    features.append(value)

# =========================
# PREDICT
# =========================
if st.button("Predict Emotion"):

    try:

        # =========================
        # CONVERT INPUT
        # =========================
        features = np.array(
            features,
            dtype=np.float32
        )

        # =========================
        # CREATE EEG SEQUENCE
        # =========================
        input_data = np.tile(
            features,
            (1913, 1)
        )

        # =========================
        # ADD BATCH DIMENSION
        # =========================
        input_data = np.expand_dims(
            input_data,
            axis=0
        )

        # =========================
        # PREDICTION
        # =========================
        prediction = model.predict(
            input_data
        )

        predicted_class = np.argmax(
            prediction,
            axis=1
        )[0]

        predicted_emotion = labels[
            predicted_class
        ]

        # =========================
        # OUTPUT
        # =========================
        st.success(
            f"Predicted Emotion: {predicted_emotion}"
        )

        # =========================
        # PROBABILITIES
        # =========================
        st.subheader(
            "Prediction Probabilities"
        )

        for i, emotion in enumerate(labels):

            st.write(
                f"{emotion}: "
                f"{prediction[0][i]:.4f}"
            )
            st.subheader(
                "Emotion Probability Chart"
            )
            chart_data = {
                emotion: float(prediction[0][i]) 
                for i, emotion in enumerate(labels)
            }
            st.bar_chart(chart_data)

    except Exception as e:

        st.error(
            f"Prediction Error:\n{e}"
        )
