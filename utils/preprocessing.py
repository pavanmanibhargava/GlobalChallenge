import cv2
import os
import numpy as np

IMG_SIZE = 64

def load_data(data_dir):
    data, labels = [], []
    classes = os.listdir(data_dir)

    for label, category in enumerate(classes):
        path = os.path.join(data_dir, category)

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            data.append(img)
            labels.append(label)

    data = np.array(data) / 127.5 - 1
    data = data.reshape(-1, 64, 64, 1)
    labels = np.array(labels)

    return data, labels
