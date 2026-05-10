import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pandas as pd

# =========================
# LOAD GAMEEMO DATA
# =========================
def load_gameemo_data(dataset_path):

    X = []
    y = []

    # =========================
    # GAME LABELS
    # =========================
    game_map = {
        "G1": 0,   # Calm
        "G2": 1,   # Boring
        "G3": 2,   # Horror
        "G4": 3    # Funny
    }

    print("\nLoading GAMEEMO Dataset...")

    # =========================
    # SUBJECT FOLDERS
    # =========================
    subject_folders = [
        folder
        for folder in os.listdir(dataset_path)
        if folder.startswith("(")
    ]

    print("Subjects Found:",
          len(subject_folders))

    # =========================
    # LOOP SUBJECTS
    # =========================
    for subject in subject_folders:

        subject_path = os.path.join(
            dataset_path,
            subject,
            "Preprocessed EEG Data",
            ".csv format"
        )

        print(f"\nProcessing {subject}")

        if not os.path.exists(subject_path):

            print("CSV folder not found!")
            continue

        files = os.listdir(subject_path)

        print("CSV Files:",
              len(files))

        # =========================
        # LOAD FILES
        # =========================
        for file in files:

            if not file.endswith(".csv"):
                continue

            file_path = os.path.join(
                subject_path,
                file
            )

            label = None

            # =========================
            # DETECT GAME LABEL
            # =========================
            for game in game_map:

                if game in file:

                    label = game_map[game]
                    break

            if label is None:
                continue

            try:

                # =========================
                # LOAD CSV
                # =========================
                df = pd.read_csv(
                    file_path
                )

                # Remove empty columns
                df = df.dropna(axis=1)

                eeg_data = df.values
                eeg_data = eeg_data[::20]
                eeg_data = eeg_data[:2000]

                # Skip empty files
                if eeg_data.shape[0] == 0:
                    continue

                X.append(eeg_data)

                y.append(label)

            except Exception as e:

                print("\nError Loading:")
                print(file_path)

                print(e)

    # =========================
    # CONVERT TO NUMPY
    # =========================
    X = np.array(X)

    y = np.array(y)

    # =========================
    # FINAL INFO
    # =========================
    print("\n=========================")
    print("GAMEEMO LOADED")
    print("=========================")

    print("X Shape:", X.shape)

    print("y Shape:", y.shape)

    return X, y
