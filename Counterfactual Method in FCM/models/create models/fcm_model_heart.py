# Archivo de construcción del mapa cognitivo difuso del dataset German Credit
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from fcm.FuzzyCognitiveMap import FuzzyCognitiveMap
import utils.e as utils
import gc
import os

def main(csv_path):
    # Cargar dataset
    df = pd.read_csv(csv_path, header=0)

    # Mapear clases a enteros
    unique_classes = df.iloc[:, -1].unique()
    class_map = {c: i for i, c in enumerate(sorted(unique_classes))}
    df.iloc[:, -1] = df.iloc[:, -1].map(class_map)

    # Seleccionar 200 instancias de cada clase
    df_class0 = df[df.iloc[:, -1] == 0].sample(n=300, random_state=42)
    df_class1 = df[df.iloc[:, -1] == 1].sample(n=300, random_state=42)
    df = pd.concat([df_class0, df_class1]).reset_index(drop=True)

    # Separar X e y
    X = df.iloc[:, :-1].astype(float).values
    y = df.iloc[:, -1].values.astype(int)

    # Normalizar
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    # Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Crear FCM
    input_size = X_train.shape[1]
    output_size = len(np.unique(y_train))
    fcm = FuzzyCognitiveMap(transfer="tanh")

    # Nodos de entrada
    for i in range(input_size):
        fcm.add_node(f"X{i}")
        fcm.nodes[f"X{i}"].use_lambda = False
        fcm.nodes[f"X{i}"].transfer = "tanh"

    # Nodos de salida
    for i in range(output_size):
        fcm.add_node(f"Y{i}")
        fcm.nodes[f"Y{i}"].use_lambda = False
        fcm.nodes[f"Y{i}"].transfer = "tanh"

    # Conexiones iniciales fijas con peso 0.5
    for i in range(input_size):
        for j in range(input_size):
            fcm.add_edge(f"X{i}", f"X{j}", weight=0.5)

    for i in range(input_size):
        for j in range(output_size):
            fcm.add_edge(f"X{i}", f"Y{j}", weight=0.5)

    # Entrenamiento PSO
    print("Entrenando FCM con PSO...")
    best_error, best_params = fcm.learn_with_pso(
        X_train, y_train, swarmsize=50, maxiter=100, c1=0.2, c2=0.2, w=0.7
    )
    print(f"PSO finalizado. Mejor error: {best_error:.3f}")

    # Evaluación
    y_train_unique = np.unique(y_train)

    # Guardar métricas de entrenamiento
    utils.evaluate_fcm(
        fcm, X_train, y_train, list(fcm.nodes.keys()), y_train_unique,
        csv_path="./experimentos_contrafactuales/modelos/train_metrics_heart_disease.csv"
    )

    # Guardar métricas de prueba
    utils.evaluate_fcm(
        fcm, X_test, y_test, list(fcm.nodes.keys()), y_train_unique,
        csv_path="./experimentos_contrafactuales/modelos/test_metrics_heart_disease.csv"
    )

    gc.collect()
    fcm.save("./experimentos_contrafactuales/modelos/fcm_model_heart_disease.pkl")

if __name__ == "__main__":
    csv_path = "../Datasets/heart_disease_normalized.csv"
    main(csv_path)
    