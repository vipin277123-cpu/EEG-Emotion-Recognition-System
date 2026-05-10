import pickle
import numpy as np

def load_deap_subject(file_path):

    with open(file_path, 'rb') as f:

        data = pickle.load(
            f,
            encoding='latin1'
        )

    X = data['data']
    y = data['labels']

    # Use first 32 EEG channels
    X = X[:, :32, :]

    # Example:
    # Valence > 5 = Positive
    labels = []

    for label in y:

        if label[0] > 5:
            labels.append(1)
        else:
            labels.append(0)

    labels = np.array(labels)

    return X, labels
