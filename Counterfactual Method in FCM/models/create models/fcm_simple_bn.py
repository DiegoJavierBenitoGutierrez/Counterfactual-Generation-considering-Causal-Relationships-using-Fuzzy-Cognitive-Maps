#Archivo de construcción del mapa cognitvo difuso del dataset simple-BN
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from fcm.FuzzyCognitiveMap import FuzzyCognitiveMap
import utils.e as utils
import gc
import os
import matplotlib.pyplot as plt

def main(csv_path):
    # Cargar dataset
    df = pd.read_csv(csv_path, header=0)

    # Mapear clases a enteros
    unique_classes = df.iloc[:, -1].unique()
    class_map = {c: i for i, c in enumerate(sorted(unique_classes))}
    df.iloc[:, -1] = df.iloc[:, -1].map(class_map)

    # Seleccionar 200 instancias de cada clase
    df_class0 = df[df.iloc[:, -1] == 0].sample(n=200, random_state=42)
    df_class1 = df[df.iloc[:, -1] == 1].sample(n=200, random_state=42)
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
    input_size  = X_train.shape[1]
    output_size = len(np.unique(y_train))
    fcm = FuzzyCognitiveMap(transfer="tanh")

    # Nodos de entrada
    for i in range(input_size):
        fcm.add_node(f"X{i}")
        fcm.nodes[f"X{i}"].use_lambda = False
        fcm.nodes[f"X{i}"].transfer   = "tanh"

    # Nodos de salida
    for i in range(output_size):
        fcm.add_node(f"Y{i}")
        fcm.nodes[f"Y{i}"].use_lambda = False
        fcm.nodes[f"Y{i}"].transfer   = "tanh"

    # Conexiones iniciales fijas con peso 0.5
    # Conexiones iniciales fijas con peso 0.5
    for i in range(input_size):
        for j in range(input_size):
            if i != j:  # ← añade esta condición para evitar autoloops
                fcm.add_edge(f"X{i}", f"X{j}", weight=0.5)

    for i in range(input_size):
        for j in range(output_size):
            fcm.add_edge(f"X{i}", f"Y{j}", weight=0.5)
    # Entrenamiento PSO
    print("Entrenando FCM con PSO...")
    best_error, best_params = fcm.learn_with_pso(
        X_train, y_train, swarmsize=50, maxiter=80, c1=2.1, c2=2.1, w=0.7
    )
    print(f"PSO finalizado. Mejor error: {best_error:.3f}")

    # ============================================================
    # Visualizar pesos ANTES de podar
    # ============================================================
    W, _, names = fcm.get_weight_matrix()
    print("\nPesos del FCM tras PSO:")
    print(pd.DataFrame(W, index=names, columns=names).round(3))

    weights_flat = W[W != 0].flatten()
    plt.figure(figsize=(8, 4))
    plt.hist(weights_flat, bins=20, color='steelblue', edgecolor='white')
    plt.title('Distribución de pesos ANTES de podar')
    plt.xlabel('Peso')
    plt.ylabel('Frecuencia')
    plt.axvline(x=0.1,  color='red',    linestyle='--', label='Umbral 0.1')
    plt.axvline(x=-0.1, color='red',    linestyle='--')
    plt.axvline(x=0.2,  color='orange', linestyle='--', label='Umbral 0.2')
    plt.axvline(x=-0.2, color='orange', linestyle='--')
    plt.axvline(x=0.3,  color='green',  linestyle='--', label='Umbral 0.3')
    plt.axvline(x=-0.3, color='green',  linestyle='--')
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\nConexiones totales:          {np.count_nonzero(W)}")
    print(f"Conexiones con |w| > 0.1:    {np.sum(np.abs(W) > 0.1)}")
    print(f"Conexiones con |w| > 0.2:    {np.sum(np.abs(W) > 0.2)}")
    print(f"Conexiones con |w| > 0.3:    {np.sum(np.abs(W) > 0.3)}")

    # ============================================================
    # Podar conexiones pequeñas
    # ============================================================
    threshold = 0.2  # ajusta según la distribución que veas
    print(f"\nPodando conexiones con |w| <= {threshold}...")

    nodes_to_remove = []
    for src in names:
        for edge in list(fcm.nodes[src].outgoing):
            if abs(edge.weight) <= threshold:
                # Eliminar de outgoing y incoming
                fcm.nodes[src].outgoing.remove(edge)
                fcm.nodes[edge.target.name].incoming.remove(edge)
                fcm.edges.remove(edge)
                nodes_to_remove.append((src, edge.target.name))

    print(f"Conexiones eliminadas: {len(nodes_to_remove)}")
    for src, tgt in nodes_to_remove:
        print(f"  Eliminada: {src} -> {tgt}")

    # ============================================================
    # Visualizar pesos DESPUÉS de podar
    # ============================================================
    W2, _, _ = fcm.get_weight_matrix()
    print("\nPesos del FCM tras podar:")
    print(pd.DataFrame(W2, index=names, columns=names).round(3))

    weights_flat2 = W2[W2 != 0].flatten()
    plt.figure(figsize=(8, 4))
    plt.hist(weights_flat2, bins=20, color='steelblue', edgecolor='white')
    plt.title('Distribución de pesos DESPUÉS de podar')
    plt.xlabel('Peso')
    plt.ylabel('Frecuencia')
    plt.tight_layout()
    plt.show()

    print(f"\nConexiones restantes: {np.count_nonzero(W2)}")

    # Evaluación
    y_train_unique = np.unique(y_train)

    utils.evaluate_fcm(
        fcm, X_train, y_train, list(fcm.nodes.keys()), y_train_unique,
        csv_path="./modelos/train_metrics_simple-BN.csv"
    )
    utils.evaluate_fcm(
        fcm, X_test, y_test, list(fcm.nodes.keys()), y_train_unique,
        csv_path="./modelos/test_metrics_simple-BN.csv"
    )

    gc.collect()
    fcm.save("./modelos/simple_bn_model.pkl")

if __name__ == "__main__":
    csv_path = "./datasets_causales/simple_bn.csv"
    main(csv_path)