#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import keras
from keras import layers

# Load prepared data
prepared = np.load("prepared_data.npz")

X_train = prepared["X_train"]
y_train = prepared["y_train"]

X_val = prepared["X_val"]
y_val = prepared["y_val"]

n_features = X_train.shape[1]

print("Number of features:", n_features)

# Build neural network
model = keras.Sequential([
    layers.Input(shape=(n_features,)),

    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),

    layers.Dense(1)
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=128,
    callbacks=[early_stopping],
    shuffle=True
)

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")

plt.xlabel("Epoch")
plt.ylabel("MSE (MW²)")
plt.title("Training and validation loss")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()