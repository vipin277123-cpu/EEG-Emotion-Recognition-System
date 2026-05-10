import numpy as np

def load_seed_data(file_path):

    data = np.load(file_path)

    print("Available Keys:")
    print(data.files)

    # Example keys
    X = data['X']
    y = data['y']

    return X, y
