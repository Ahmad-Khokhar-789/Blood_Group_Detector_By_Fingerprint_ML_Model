import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os
import random


model = tf.keras.models.load_model("blood_group_model.h5")

class_labels = ['A+', 'A-', 'AB+', 'AB-', 'B+', 'B-', 'O+', 'O-']
IMAGE_SIZE = (224, 224)
DATASET_PATH = "dataset_blood_group"


def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]
    index = np.argmax(preds)

    return class_labels[index], preds[index] * 100


def upload_image():
    global img_tk

    file_path = filedialog.askopenfilename(
        title="Select Thumb Image",
        filetypes=[
            ("All Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.pgm *.webp"),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    img = Image.open(file_path)
    img = img.resize((200, 200))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)

    bg, conf = predict_image(file_path)
    result_label.config(
        text=f"Predicted Blood Group: {bg}\nConfidence: {conf:.2f}%"
    )


def random_test():
    global img_tk

    group = random.choice(class_labels)
    folder = os.path.join(DATASET_PATH, group)
    img_name = random.choice(os.listdir(folder))
    img_path = os.path.join(folder, img_name)

    img = Image.open(img_path)
    img = img.resize((200, 200))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)

    bg, conf = predict_image(img_path)
    result_label.config(
        text=f"(Random Test)\nPredicted Blood Group: {bg}\nConfidence: {conf:.2f}%"
    )


root = tk.Tk()
root.title("Blood Group Prediction")
root.geometry("450x500")

tk.Label(root, text="Blood Group Prediction Using Thumb Image",
         font=("Arial", 12, "bold")).pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

tk.Button(root, text="Upload Thumb Image",
          command=upload_image).pack(pady=5)

tk.Button(root, text="Random Image Test",
          command=random_test).pack(pady=5)

result_label = tk.Label(root, text="", font=("Arial", 11))
result_label.pack(pady=15)

root.mainloop()
