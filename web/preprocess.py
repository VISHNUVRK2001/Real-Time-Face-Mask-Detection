import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

def preprocess_data(data_dir, img_size=224):
    categories = ["Mask", "No_Mask"]
    data, labels = [], []

    for category in categories:
        path = os.path.join(data_dir, category)
        if not os.path.isdir(path):
            print(f"Warning: Category folder '{path}' not found.")
            continue

        class_num = categories.index(category)  # 0 for Mask, 1 for No_Mask
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            if not os.path.isfile(img_path):
                continue
            try:
                img_array = cv2.imread(img_path)
                if img_array is None:
                    continue
                resized_img = cv2.resize(img_array, (img_size, img_size))
                data.append(resized_img)
                labels.append(class_num)
            except Exception as e:
                print(f"Error reading image {img}: {e}")

    if len(data) == 0:
        raise ValueError(f"No valid images found in {data_dir}")

    # Normalize pixel values
    data = np.array(data, dtype=np.float32) / 255.0
    labels = np.array(labels)
    
    # Split dataset into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    y_train = to_categorical(y_train, num_classes=2)  # Convert labels to one-hot encoding
    y_test = to_categorical(y_test, num_classes=2)
    
    return X_train, X_test, y_train, y_test
