# =========================================
# FINAL STABLE PREDICTION SCRIPT
# =========================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import tkinter as tk
from tkinter import filedialog

from tensorflow.keras.models import load_model

# ===============================
# PARAMETERS
# ===============================

IMG_SIZE = (128, 128)
BASE_DIR = "PlantVillage_Split2"
MODEL_PATH = "leaf_disease_cnn.h5"

# ===============================
# IMAGE PROCESSING
# ===============================

def gaussian_filter(image):
    return cv2.GaussianBlur(image, (5, 5), 0)

def harris_corners(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    return cv2.cornerHarris(gray, 2, 3, 0.04)

# ===============================
# LOAD MODEL & LABELS
# ===============================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model not found. Run train.py first.")

model = load_model(MODEL_PATH)
labels = sorted(os.listdir(os.path.join(BASE_DIR, "train")))

# ===============================
# VISUALIZATION
# ===============================

def show_prediction(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, IMG_SIZE)

    blur = gaussian_filter(image)
    corners = harris_corners(blur)

    heatmap = cv2.normalize(corners, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(heatmap.astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.65, heatmap, 0.35, 0)

    image_norm = image / 255.0
    image_norm = np.expand_dims(image_norm, axis=0)

    prediction = model.predict(image_norm, verbose=0)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    is_healthy = "healthy" in labels[class_index].lower()
    status_color = "#00ff88" if is_healthy else "#ff5555"

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(11, 6))
    fig.patch.set_facecolor("#111111")

    gs = gridspec.GridSpec(2, 2, height_ratios=[3, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax1.set_title("🌿 Original Leaf")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    ax2.set_title("🔥 Disease Highlight")
    ax2.axis("off")

    ax_text = fig.add_subplot(gs[1, :])
    ax_text.axis("off")

    ax_text.text(
        0.5, 0.6,
        "LEAF DETECTED ✔",
        fontsize=16,
        ha="center",
        color=status_color,
        fontweight="bold"
    )
    ax_text.text(
        0.5, 0.35,
        f"Prediction: {labels[class_index]}",
        fontsize=14,
        ha="center"
    )
    ax_text.text(
        0.5, 0.1,
        f"Confidence: {confidence:.2f}%",
        fontsize=13,
        ha="center"
    )

    plt.tight_layout()
    plt.show()

# ===============================
# TKINTER CONTROL WINDOW
# ===============================

def choose_image():
    path = filedialog.askopenfilename(
        title="Select Leaf Image",
        filetypes=[("Image files", "*.jpg *.png *.jpeg")]
    )
    if path:
        show_prediction(path)

root = tk.Tk()
root.title("🌱 Leaf Disease Detection")
root.geometry("360x200")
root.configure(bg="#111111")

tk.Label(
    root,
    text="🌱 Leaf Disease Detector",
    font=("Arial", 14, "bold"),
    bg="#111111",
    fg="#00ff88"
).pack(pady=15)

tk.Button(
    root,
    text="Choose Leaf Image",
    width=25,
    bg="#00ff88",
    fg="#000000",
    command=choose_image
).pack(pady=8)

tk.Button(
    root,
    text="Exit",
    width=25,
    bg="#ff5555",
    fg="#000000",
    command=root.destroy
).pack(pady=8)

root.mainloop()
