"""
Face Mask Detection (MobileNetV2 transfer learning)
Colab:  %run model.py
PC:     pip install tensorflow kagglehub matplotlib scikit-learn pillow
        python model.py
"""
import os
import random

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow.keras import layers

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 30            # stage 1: train the new layers
FINE_TUNE_EPOCHS = 20  # stage 2: fine-tune MobileNetV2
CLASSES = ["WithMask", "WithoutMask"]  # label 0, label 1
MODEL_PATH = "face_mask_model.keras"
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ---------- 1. Dataset ----------
def find_dataset():
    path = kagglehub.dataset_download("ashishjangra27/face-mask-12k-images-dataset")
    for root, dirs, _ in os.walk(path):
        if {"Train", "Validation", "Test"} <= set(dirs):
            return root
    raise FileNotFoundError("Train/Validation/Test folders not found in " + path)


# ---------- 2. EDA ----------
def run_eda(data_dir):
    splits = ["Train", "Validation", "Test"]
    files = {
        s: {c: [os.path.join(data_dir, s, c, f) for f in os.listdir(os.path.join(data_dir, s, c))]
            for c in CLASSES}
        for s in splits
    }

    print("\n===== EDA =====")
    for s in splits:
        counts = {c: len(files[s][c]) for c in CLASSES}
        print(f"{s:<11} {counts}  total = {sum(counts.values())}")

    # Class distribution chart
    x = np.arange(len(splits))
    for i, c in enumerate(CLASSES):
        plt.bar(x + i * 0.4 - 0.2, [len(files[s][c]) for s in splits], width=0.4, label=c)
    plt.xticks(x, splits)
    plt.ylabel("Images")
    plt.title("Class distribution")
    plt.legend()
    plt.savefig("eda_class_distribution.png")
    plt.show()

    # Image size statistics and corrupted file check (random sample)
    all_train = files["Train"][CLASSES[0]] + files["Train"][CLASSES[1]]
    sizes, bad = [], []
    for p in random.sample(all_train, min(1000, len(all_train))):
        try:
            with Image.open(p) as img:
                sizes.append(img.size)
                img.verify()
        except Exception:
            bad.append(p)
    w, h = zip(*sizes)
    print(f"Width : min {min(w)}, max {max(w)}, avg {np.mean(w):.0f}")
    print(f"Height: min {min(h)}, max {max(h)}, avg {np.mean(h):.0f}")
    print("Corrupted images in sample:", len(bad))

    # Sample images
    plt.figure(figsize=(12, 6))
    for row, c in enumerate(CLASSES):
        for col, p in enumerate(random.sample(files["Train"][c], 5)):
            plt.subplot(2, 5, row * 5 + col + 1)
            plt.imshow(Image.open(p).convert("RGB"))
            plt.title(c)
            plt.axis("off")
    plt.tight_layout()
    plt.savefig("eda_samples.png")
    plt.show()


# ---------- 3. Preprocessing ----------
def load_split(data_dir, split, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, split),
        class_names=CLASSES,
        label_mode="binary",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------- 4. Model ----------
def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = layers.RandomFlip("horizontal")(inputs)       # augmentation (training only)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.1)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)   # pixels to [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=["accuracy"])


def callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3),
    ]


# ---------- 5. Training ----------
def train(model, base, train_ds, val_ds):
    print("\n===== Stage 1: training =====")
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks())

    print("\n===== Stage 2: fine-tuning =====")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, 1e-5)
    done = len(h1.history["loss"])
    h2 = model.fit(train_ds, validation_data=val_ds, initial_epoch=done,
                   epochs=done + FINE_TUNE_EPOCHS, callbacks=callbacks())

    return {k: h1.history[k] + h2.history[k]
            for k in ["accuracy", "val_accuracy", "loss", "val_loss"]}


def plot_history(history):
    plt.figure(figsize=(12, 4))
    for i, metric in enumerate(["accuracy", "loss"], 1):
        plt.subplot(1, 2, i)
        plt.plot(history[metric], label="train")
        plt.plot(history["val_" + metric], label="validation")
        plt.title(metric)
        plt.xlabel("epoch")
        plt.legend()
    plt.savefig("training_history.png")
    plt.show()


# ---------- 6. Evaluation ----------
def evaluate(model, test_ds):
    print("\n===== Test results =====")
    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"Test accuracy: {acc * 100:.2f}%")
    print(f"Test loss    : {loss:.4f}")

    y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel().astype(int)
    y_pred = (model.predict(test_ds, verbose=0).ravel() > 0.5).astype(int)
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=CLASSES).plot()
    plt.savefig("confusion_matrix.png")
    plt.show()


# ---------- 7. Prediction ----------
def predict_image(model, image_path):
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    arr = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    label = CLASSES[int(prob > 0.5)]
    confidence = prob if prob > 0.5 else 1 - prob

    plt.imshow(img)
    plt.title(f"{label} ({confidence * 100:.1f}%)")
    plt.axis("off")
    plt.show()
    return label, confidence


def main():
    data_dir = find_dataset()
    run_eda(data_dir)

    train_ds = load_split(data_dir, "Train", shuffle=True)
    val_ds = load_split(data_dir, "Validation", shuffle=False)
    test_ds = load_split(data_dir, "Test", shuffle=False)

    model, base = build_model()
    model.summary()
    history = train(model, base, train_ds, val_ds)
    plot_history(history)
    evaluate(model, test_ds)

    # Save and load
    model.save(MODEL_PATH)
    print("\nModel saved:", MODEL_PATH)
    loaded = tf.keras.models.load_model(MODEL_PATH)
    print(f"Loaded model test accuracy: {loaded.evaluate(test_ds, verbose=0)[1] * 100:.2f}%")

    # Predict one random test image from each class
    for c in CLASSES:
        folder = os.path.join(data_dir, "Test", c)
        path = os.path.join(folder, random.choice(os.listdir(folder)))
        label, conf = predict_image(loaded, path)
        print(f"Actual: {c:<12} Predicted: {label:<12} Confidence: {conf * 100:.1f}%")


if __name__ == "__main__":
    main()
