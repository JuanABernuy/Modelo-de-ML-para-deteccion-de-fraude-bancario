"""Funciones y clases que necesita el modelo guardado en modelos/red_fraude.pkl.

Están en un módulo aparte para poder cargar el pickle fuera de los notebooks.
"""
import numpy as np
import tensorflow as tf
from scikeras.wrappers import KerasClassifier
from sklearn.utils import ClassifierTags


def preparar_datos(X):
    X = X.copy()
    hora = (X["Time"] // 3600) % 24
    X["Hour_sin"] = np.sin(2 * np.pi * hora / 24)
    X["Hour_cos"] = np.cos(2 * np.pi * hora / 24)
    X["Amount"] = np.log1p(X["Amount"])
    X = X.drop(columns=["Time", "Hour"], errors="ignore")
    return X[["Amount"] + [c for c in X.columns if c != "Amount"]]


def crear_red(n, meta):
    modelo = tf.keras.Sequential()
    modelo.add(tf.keras.layers.Input(shape=(meta["n_features_in_"],)))

    for neuronas in n:
        modelo.add(tf.keras.layers.Dense(neuronas, activation="relu"))

    modelo.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    modelo.compile(optimizer="adam", loss="binary_crossentropy")

    return modelo


class RedClassifier(KerasClassifier):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags = ClassifierTags()
        return tags
