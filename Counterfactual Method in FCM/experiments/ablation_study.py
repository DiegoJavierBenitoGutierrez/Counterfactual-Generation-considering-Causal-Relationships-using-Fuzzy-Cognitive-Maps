"""
ablation_study.py
-----------------
Ablation study para el paper NeurIPS 2026 — FCM Counterfactuals.

Variantes:
  FCM-MOC      : o1+o2+o3+o4                — baseline literario (Dandl et al.)
  FCM-full     : o1+o2+o3+o4+f2+f3          — MOC + causalidad completo
  FCM-causal   : f1+f2+f3                   — método principal actual
  FCM-nof1     : f2+f3                      — sin f1 binario (class_match solo via constraint G)
  FCM-nof3     : f1+f2                      — sin causal_coherence
  FCM-nof2     : f1+f3                      — sin causal_influence
  FCM-single-f2: solo f2                    — ¿f2 solo basta?
  FCM-single-f3: solo f3                    — ¿f3 solo basta?

Métricas reportadas (iguales que compare_methods.py):
  HV           — calculado sobre los objetivos propios de cada variante
  %Tcv         — % contrafactuales válidos (class_match == 0)
  %Ccv         — % que satisfacen restricciones causales del dataset
  Cat.Prox     — % variables categóricas sin cambiar (mayor = mejor)
  Cont.Prox    — proximidad en variables continuas
  Feasibility  — distancia media al kNN en clase positiva
  Plausibility — LOF score medio

Salida:
  results/{dataset}/ablation/ablation_results.csv
  results/{dataset}/ablation/ablation_pareto.csv
  results/{dataset}/ablation/ablation_summary.csv

Usage:
    python experiments/ablation_study.py --dataset simple_bn     [--num_instances 5] [--seed 42]
    python experiments/ablation_study.py --dataset income        [--num_instances 5] [--seed 42]
    python experiments/ablation_study.py --dataset german_credit [--num_instances 5] [--seed 42]
    python experiments/ablation_study.py --dataset heart_disease [--num_instances 5] [--seed 42]
    python experiments/ablation_study.py --dataset simple_bn --variants FCM-nof1 FCM-causal FCM-MOC
"""

import argparse
import os
import sys
import warnings
from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fcm.FuzzyCognitiveMap import FuzzyCognitiveMap
from fcm.explainability.Counterfactual.counterfactual import (
    build_fcm_graph,
    objective_causal_coherence,
    objective_causal_influence,
    objective_class_match,
    objective_similarity,
    objective_sparsity,
    precompute_original_influences,
)

# ============================================================
# Dataset configurations
# ============================================================
DATASET_CONFIGS = {
    "simple_bn": {
        "model_path":      "./modelos/simple_bn_model.pkl",
        "dataset_path":    "./datasets_causales/simple_bn.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [],
        "continuous_vars": [0, 1, 2],
        "causal_check":    "simple_bn",
        "pop_size":        50,
        "n_gen":           100,
    },
    "income": {
        "model_path":      "./modelos/fcm_model_simple_income.pkl",
        "dataset_path":    "./datasets_causales/income.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [0, 1, 3, 4, 5, 6, 7],
        "continuous_vars": [2, 8, 9, 10, 11],
        "causal_check":    "income",
        "pop_size":        30,
        "n_gen":           30,
    },
    "german_credit": {
        "model_path":      "./experimentos_contrafactuales/modelos/fcm_model_german_credit.pkl",
        "dataset_path":    "./datasets_causales/german_credit.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [1, 2, 3, 4, 5, 8],
        "continuous_vars": [6, 7],
        "causal_check":    "german_credit",
        "pop_size":        100,
        "n_gen":           10,
    },
    "heart_disease": {
        "model_path":      "./experimentos_contrafactuales/modelos/fcm_model_heart_disease.pkl",
        "dataset_path":    "./datasets_causales/heart_disease.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [1, 2, 5, 6, 8, 10, 11, 12],
        "continuous_vars": [3, 4, 7, 10],
        "causal_check":    "heart_disease",
        "pop_size":        30,
        "n_gen":           50,
    },
}

ALL_VARIANTS = [
    "FCM-MOC",
    "FCM-full",
    "FCM-causal",
    "FCM-nof1",
    "FCM-nof3",
    "FCM-nof2",
    "FCM-single-f2",
    "FCM-single-f3",
]

LOF_K = 5
KNN_K = 5

# ============================================================
# Restricciones causales por dataset
# ============================================================

def check_causal_simple_bn(x_orig, x_cf, tol=1e-4):
    d1 = x_cf[0] - x_orig[0]
    d2 = x_cf[1] - x_orig[1]
    d3 = x_cf[2] - x_orig[2]
    if abs(d3) < tol:
        return True
    return (
        (abs(d1) < tol or np.sign(d1) == np.sign(d3)) and
        (abs(d2) < tol or np.sign(d2) == np.sign(d3))
    )

def check_causal_income(x_orig, x_cf, tol=1e-4):
    if x_cf[0] - x_orig[0] < -tol:
        return False
    if x_cf[0] - x_orig[0] > tol and x_cf[3] - x_orig[3] < -tol:
        return False
    return True

def check_causal_german(x_orig, x_cf, tol=1e-4):
    return x_cf[0] >= x_orig[0] - tol

def check_causal_heart(x_orig, x_cf, tol=1e-4):
    return x_cf[0] >= x_orig[0] - tol

CAUSAL_FN = {
    "simple_bn":     check_causal_simple_bn,
    "income":        check_causal_income,
    "german_credit": check_causal_german,
    "heart_disease": check_causal_heart,
}

# ============================================================
# MOC objectives (Dandl et al.)
# ============================================================

def objective_o1_continuous(fcm, candidate_instance, target_class):
    """o1: distancia continua f̂(x) → clase deseada. 0 si predice target."""
    for node in fcm.nodes.values():
        node.activation = 0.0
        node.history    = []
    input_nodes  = [n for n in fcm.nodes if not n.startswith("Y")]
    output_nodes = [n for n in fcm.nodes if n.startswith("Y")]
    for i, n in enumerate(input_nodes):
        fcm.nodes[n].activation = candidate_instance[i]
    fcm.run_inference()
    activations     = {n: fcm.nodes[n].activation for n in output_nodes}
    target_act      = activations[target_class]
    best_other      = max(v for n, v in activations.items() if n != target_class)
    predicted_class = max(activations, key=activations.get)
    if predicted_class == target_class:
        return 0.0
    return float(best_other - target_act)


def objective_o2_gower(original_instance, candidate_instance,
                        continuous_vars, X_ranges):
    """o2: Gower distance entre candidate y original."""
    n_feat = len(original_instance)
    total  = 0.0
    for j in range(n_feat):
        if j in continuous_vars:
            total += abs(candidate_instance[j] - original_instance[j]) / X_ranges[j]
        else:
            total += float(candidate_instance[j] != original_instance[j])
    return total / n_feat


def objective_o3_l0(original_instance, candidate_instance, tol=1e-3):
    """o3: L0 norm (nº features cambiadas / p)."""
    changed = np.abs(np.array(candidate_instance) - np.array(original_instance)) > tol
    return float(np.sum(changed)) / len(original_instance)


def objective_o4_knn_gower(candidate_instance, X_obs_norm,
                            continuous_vars, X_ranges, k=1):
    """o4: weighted average Gower distance al kNN en X_obs. k=1 (Dandl)."""
    n_feat = X_obs_norm.shape[1]
    dists  = np.zeros(len(X_obs_norm))
    for j in range(n_feat):
        if j in continuous_vars:
            dists += np.abs(X_obs_norm[:, j] - candidate_instance[j]) / X_ranges[j]
        else:
            dists += (X_obs_norm[:, j] != candidate_instance[j]).astype(float)
    dists   /= n_feat
    k_actual = min(k, len(dists))
    top_k    = np.partition(dists, k_actual - 1)[:k_actual]
    return float(np.mean(top_k))


# ============================================================
# MixedVariableRepair
# ============================================================

class MixedVariableRepair(Repair):
    def __init__(self, original_instance, immutable_vars=None, binary_vars=None,
                 discrete_vars=None, min_vals=None, max_vals=None):
        super().__init__()
        self.original_instance = np.array(original_instance, dtype=float)
        self.immutable_vars    = immutable_vars or []
        self.binary_vars       = binary_vars    or []
        self.discrete_vars     = discrete_vars  or []
        self.min_vals          = min_vals
        self.max_vals          = max_vals

    def _do(self, problem, X, **kwargs):
        X = np.clip(X, 0, 1)
        if self.immutable_vars:
            X[:, self.immutable_vars] = self.original_instance[self.immutable_vars]
        for idx in self.binary_vars:
            X[:, idx] = (X[:, idx] >= 0.5).astype(float)
        for idx in self.discrete_vars:
            if self.min_vals is None or self.max_vals is None:
                raise ValueError(f"min_vals/max_vals requeridos para variable discreta {idx}")
            min_val = self.min_vals[idx]
            max_val = self.max_vals[idx]
            eps     = 1e-6
            X[:, idx] = (
                np.round(
                    (X[:, idx] + np.random.uniform(-eps, eps, size=X.shape[0]))
                    * (max_val - min_val)
                ) / max(max_val - min_val, 1)
            )
        return X


# ============================================================
# AblationProblem
# ============================================================

class AblationProblem(Problem):
    """
    Problem parametrizable por lista de objetivos.
    El constraint G garantiza class_match en todas las variantes,
    incluyendo las que no tienen f1 como objetivo explícito.
    """
    def __init__(self, original_instance, objectives, fcm, target_class,
                 immutable_vars=None):
        self.original_instance = np.array(original_instance, dtype=float)
        self.objectives        = objectives
        self.fcm               = fcm
        self.target_class      = target_class
        self.immutable_vars    = immutable_vars or []

        n_var        = len(original_instance)
        n_obj        = len(objectives)
        n_ieq_constr = len([n for n in fcm.nodes if n.startswith("Y")]) - 1

        super().__init__(n_var=n_var, n_obj=n_obj,
                         n_ieq_constr=n_ieq_constr,
                         xl=0.0, xu=1.0)

    def _evaluate(self, X, out, *args, **kwargs):
        F            = []
        G            = []
        output_nodes = [n for n in self.fcm.nodes if n.startswith("Y")]
        target_idx   = output_nodes.index(self.target_class)

        for candidate in X:
            obj_values = [float(obj(candidate_instance=candidate))
                          for obj in self.objectives]
            F.append(obj_values)

            pred_vals = [self.fcm.nodes[n].activation for n in output_nodes]
            g = [val - pred_vals[target_idx]
                 for i, val in enumerate(pred_vals) if i != target_idx]
            G.append(g)

        out["F"] = np.array(F)
        out["G"] = np.array(G)


# ============================================================
# HV helper
# ============================================================

def compute_hv_normalized(objs):
    """HV con objetivos normalizados a [0,1]. Ref = [1.1]*n_obj."""
    if objs is None or len(objs) == 0:
        return float("nan")
    objs = objs.astype(float).copy()
    for k in range(objs.shape[1]):
        mn, mx = objs[:, k].min(), objs[:, k].max()
        if mx - mn > 1e-10:
            objs[:, k] = (objs[:, k] - mn) / (mx - mn)
        else:
            objs[:, k] = 0.0
    ref = np.full(objs.shape[1], 1.1)
    try:
        return float(HV(ref_point=ref)(objs))
    except Exception:
        return float("nan")


# ============================================================
# Métricas estándar
# ============================================================

def compute_metrics(x_origs, x_cfs, y_pred_cfs,
                    X_full, y_full,
                    continuous_vars, causal_fn,
                    categorical_vars=None):
    """
    Calcula %Tcv, %Ccv, Cat.Prox, Cont.Prox, Feasibility, Plausibility
    sobre arrays de originales y contrafactuales.
    """
    n = len(x_origs)

    pct_tcv = float(np.mean(y_pred_cfs == 1) * 100)
    pct_ccv = float(np.mean([
        causal_fn(x_origs[i], x_cfs[i]) for i in range(n)
    ]) * 100)

    # Cat.Prox: % variables categóricas sin cambiar (mayor = mejor)
    if categorical_vars:
        cat_prox = float(np.mean(
            np.isclose(x_origs[:, categorical_vars],
                       x_cfs[:, categorical_vars], atol=1e-4)
        ))
    else:
        cat_prox = float("nan")

    if continuous_vars:
        cont_prox = float(1.0 - np.mean(
            np.abs(x_origs[:, continuous_vars] - x_cfs[:, continuous_vars])
        ))
    else:
        cont_prox = float("nan")

    X_pos = X_full[y_full == 1]
    if len(X_pos) >= KNN_K:
        nn = NearestNeighbors(n_neighbors=KNN_K)
        nn.fit(X_pos)
        dists, _ = nn.kneighbors(x_cfs)
        feasibility = float(np.nanmean(dists.mean(axis=1)))
    else:
        feasibility = float("nan")

    lof = LocalOutlierFactor(n_neighbors=LOF_K, novelty=True)
    lof.fit(X_full)
    plausibility = float(np.mean(-lof.score_samples(x_cfs)))

    return {
        "pct_tcv":      round(pct_tcv,      2),
        "pct_ccv":      round(pct_ccv,      2),
        "cat_prox":     round(cat_prox,      4),
        "cont_prox":    round(cont_prox,     4),
        "feasibility":  round(feasibility,   4),
        "plausibility": round(plausibility,  4),
    }


# ============================================================
# run_variant
# ============================================================

def run_variant(variant, fcm, original_instance, target_class,
                immutable_vars, binary_vars, discrete_vars,
                X_min, X_max, X_obs_norm, continuous_vars,
                pop_size, n_gen,
                W, node_names, G_fcm, A_orig, influences_orig):
    """
    Construye y ejecuta NSGA-II para la variante indicada.
    Devuelve (solutions_array, objectives_array, obj_names_list).
    """
    n_feat   = len(original_instance)

    X_ranges = np.ones(n_feat)
    for j in continuous_vars:
        r = X_obs_norm[:, j].max() - X_obs_norm[:, j].min()
        X_ranges[j] = r if r > 0 else 1.0

    repair = MixedVariableRepair(
        original_instance=original_instance,
        immutable_vars=immutable_vars,
        binary_vars=binary_vars,
        discrete_vars=discrete_vars,
        min_vals=X_min,
        max_vals=X_max,
    )
    algorithm = NSGA2(
        pop_size=pop_size,
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=1.0 / n_feat, eta=20),
        repair=repair,
        eliminate_duplicates=True,
    )

    # Objetivos reutilizables
    moc_objectives = [
        partial(objective_o1_continuous, fcm=fcm, target_class=target_class),
        partial(objective_o2_gower,
                original_instance=original_instance,
                continuous_vars=continuous_vars,
                X_ranges=X_ranges),
        partial(objective_o3_l0,  original_instance=original_instance),
        partial(objective_o4_knn_gower,
                X_obs_norm=X_obs_norm,
                continuous_vars=continuous_vars,
                X_ranges=X_ranges,
                k=1),
    ]
    f1_obj = partial(objective_class_match,
                     fcm=fcm, target_class=target_class)
    f2_obj = partial(objective_causal_influence,
                     fcm=fcm, influences_orig=influences_orig,
                     precomputed_G=G_fcm, precomputed_W=W)
    f3_obj = partial(objective_causal_coherence,
                     fcm=fcm, original_instance=original_instance,
                     precomputed_A_orig=A_orig,
                     precomputed_W=W, precomputed_node_names=node_names)

    if variant == "FCM-MOC":
        obj_names  = ["o1", "o2", "o3", "o4"]
        objectives = moc_objectives

    elif variant == "FCM-full":
        obj_names  = ["o1", "o2", "o3", "o4", "f2", "f3"]
        objectives = moc_objectives + [f2_obj, f3_obj]

    elif variant == "FCM-causal":
        obj_names  = ["f1", "f2", "f3"]
        objectives = [f1_obj, f2_obj, f3_obj]

    elif variant == "FCM-nof1":
        obj_names  = ["f2", "f3"]
        objectives = [f2_obj, f3_obj]

    elif variant == "FCM-nof3":
        obj_names  = ["f1", "f2"]
        objectives = [f1_obj, f2_obj]

    elif variant == "FCM-nof2":
        obj_names  = ["f1", "f3"]
        objectives = [f1_obj, f3_obj]

    elif variant == "FCM-single-f2":
        obj_names  = ["f2"]
        objectives = [f2_obj]

    elif variant == "FCM-single-f3":
        obj_names  = ["f3"]
        objectives = [f3_obj]

    else:
        raise ValueError(f"Variante desconocida: {variant}")

    problem = AblationProblem(
        original_instance=original_instance,
        objectives=objectives,
        fcm=fcm,
        target_class=target_class,
        immutable_vars=immutable_vars,
    )

    res = minimize(problem, algorithm,
                   termination=('n_gen', n_gen),
                   verbose=False)

    if res.X is None:
        return None, None, obj_names

    return res.pop.get('X'), res.pop.get('F'), obj_names


# ============================================================
# MCOS helper
# ============================================================

def find_mcos(x_orig, sol, predict_fn, target_class):
    changed_vars = np.where(np.abs(sol - x_orig) > 1e-4)[0]
    if len(changed_vars) == 0:
        return None, None
    deltas       = np.abs(sol - x_orig)
    ordered_vars = changed_vars[np.argsort(-deltas[changed_vars])]
    for r in range(1, len(ordered_vars) + 1):
        for combo in combinations(ordered_vars, r):
            x_test = np.array(x_orig, copy=True)
            for idx in combo:
                x_test[idx] = sol[idx]
            if predict_fn(x_test) == target_class:
                x_mcos = np.array(x_orig, copy=True)
                for idx in combo:
                    x_mcos[idx] = sol[idx]
                return list(combo), x_mcos
    return None, None


def arr_to_str(arr):
    return ",".join(f"{v:.6f}" for v in arr)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Ablation study — FCM counterfactual variants")
    parser.add_argument("--dataset",
                        choices=list(DATASET_CONFIGS.keys()),
                        required=True)
    parser.add_argument("--num_instances", type=int, default=5)
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--source_class",  type=str, default=None)
    parser.add_argument("--target_class",  type=str, default=None)
    parser.add_argument("--variants",      nargs="+",
                        choices=ALL_VARIANTS,
                        default=ALL_VARIANTS,
                        help="Variantes a ejecutar (por defecto todas)")
    args = parser.parse_args()

    cfg     = DATASET_CONFIGS[args.dataset]
    out_dir = os.path.join("results", args.dataset, "ablation")
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(args.seed)

    causal_fn        = CAUSAL_FN[cfg["causal_check"]]
    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))

    # ── Cargar y normalizar dataset ─────────────────────────────────────────
    df     = pd.read_csv(cfg["dataset_path"])
    X      = df.iloc[:, :-1].astype(float).values
    y      = df.iloc[:, -1].astype(int).values
    X_min  = X.min(axis=0)
    X_max  = X.max(axis=0)
    X_norm = (X - X_min) / np.where(X_max - X_min != 0, X_max - X_min, 1)

    # ── Cargar FCM ──────────────────────────────────────────────────────────
    fcm          = FuzzyCognitiveMap.load(cfg["model_path"])
    input_nodes  = [n for n in fcm.nodes if not n.startswith("Y")]
    output_nodes = [n for n in fcm.nodes if n.startswith("Y")]

    def predict_fcm(x):
        for node in fcm.nodes.values():
            node.activation = 0.0
            node.history    = []
        for i, n in enumerate(input_nodes):
            fcm.nodes[n].activation = float(x[i])
        fcm.run_inference()
        outs = {n: fcm.nodes[n].activation for n in output_nodes}
        return max(outs, key=outs.get)

    # ── Resolver clases ─────────────────────────────────────────────────────
    source_class = args.source_class or output_nodes[0]
    if args.target_class:
        fixed_target = args.target_class
    else:
        others       = [n for n in output_nodes if n != source_class]
        fixed_target = others[0] if len(others) == 1 else None

    source_label = int(source_class.replace("Y", ""))
    print(f"\nDataset      : {args.dataset}")
    print(f"Variantes    : {args.variants}")
    print(f"Source class : {source_class}  (label={source_label})")
    print(f"Target class : {fixed_target or 'per-instance'}")

    # ── Seleccionar instancias ──────────────────────────────────────────────
    correct_indices = [
        idx for idx in np.where(y == source_label)[0]
        if predict_fcm(X_norm[idx]) == source_class
    ]
    if not correct_indices:
        print("No hay instancias válidas para la clase origen. Saliendo.")
        return

    chosen = np.random.choice(
        correct_indices,
        size=min(args.num_instances, len(correct_indices)),
        replace=False,
    )
    print(f"Instancias   : {len(chosen)} seleccionadas de {len(correct_indices)} candidatas\n")

    # ── Precomputaciones del grafo FCM ──────────────────────────────────────
    W, _, node_names = fcm.get_weight_matrix()
    G_fcm            = build_fcm_graph(W, node_names)

    # Acumuladores por variante
    variant_origs = {v: [] for v in args.variants}
    variant_cfs   = {v: [] for v in args.variants}
    variant_cms   = {v: [] for v in args.variants}
    variant_hvs   = {v: [] for v in args.variants}

    ablation_rows = []
    pareto_rows   = []

    # ── Iterar instancias ───────────────────────────────────────────────────
    for inst_num, idx in enumerate(chosen):
        x_orig       = X_norm[idx]
        target_class = fixed_target or [
            c for c in output_nodes if c != predict_fcm(x_orig)][0]

        print(f"{'─'*60}")
        print(f"Instancia {inst_num+1}/{len(chosen)}  idx={idx}  target={target_class}")

        # Precomputaciones compartidas entre variantes
        for n in fcm.nodes:
            fcm.nodes[n].activation = 0.0
            fcm.nodes[n].history    = []
        for i, nm in enumerate(node_names[:len(x_orig)]):
            fcm.nodes[nm].activation = float(x_orig[i])
        fcm.run_inference()
        A_orig = np.array([
            np.mean(fcm.nodes[nm].history) if fcm.nodes[nm].history
            else fcm.nodes[nm].activation
            for nm in node_names
        ], dtype=float)

        influences_orig = precompute_original_influences(
            fcm, x_orig,
            precomputed_G=G_fcm,
            precomputed_W=W,
            precomputed_node_names=node_names,
        )

        # ── Iterar variantes ────────────────────────────────────────────────
        for variant in args.variants:
            print(f"  → {variant} ...", end=" ", flush=True)
            try:
                sols, objs, obj_names = run_variant(
                    variant           = variant,
                    fcm               = fcm,
                    original_instance = x_orig,
                    target_class      = target_class,
                    immutable_vars    = cfg["immutable_vars"],
                    binary_vars       = cfg["binary_vars"],
                    discrete_vars     = cfg["discrete_vars"],
                    X_min             = X_min,
                    X_max             = X_max,
                    X_obs_norm        = X_norm,
                    continuous_vars   = cfg["continuous_vars"],
                    pop_size          = cfg["pop_size"],
                    n_gen             = cfg["n_gen"],
                    W                 = W,
                    node_names        = node_names,
                    G_fcm             = G_fcm,
                    A_orig            = A_orig,
                    influences_orig   = influences_orig,
                )
            except Exception as e:
                print(f"ERROR: {e}")
                continue

            if sols is None:
                print("sin soluciones")
                continue

            # ── Frente de Pareto ────────────────────────────────────────────
            if objs.shape[1] > 1:
                nds             = NonDominatedSorting().do(
                    objs, only_non_dominated_front=True)
                pareto_sols     = sols[nds]
                pareto_objs_arr = objs[nds]
            else:
                pareto_sols     = sols
                pareto_objs_arr = objs

            # HV sobre objetivos propios de la variante
            hv = compute_hv_normalized(pareto_objs_arr)
            print(f"Pareto={len(pareto_sols)} sols  HV={hv:.4f}" if not np.isnan(hv)
                  else f"Pareto={len(pareto_sols)} sols  HV=N/A")

            # Guardar filas Pareto
            for sol_i, (sol, obj_vals) in enumerate(
                    zip(pareto_sols, pareto_objs_arr)):
                row = {
                    "variant":      variant,
                    "instance_idx": int(idx),
                    "solution_idx": sol_i,
                    "x_solution":   arr_to_str(sol),
                    "hv":           hv,
                }
                for ci, cn in enumerate(obj_names):
                    row[cn] = float(obj_vals[ci])
                pareto_rows.append(row)

            # ── MCOS ───────────────────────────────────────────────────────
            mcos_found = 0
            for sol in pareto_sols:
                mcos, x_mcos = find_mcos(x_orig, sol, predict_fcm, target_class)
                if mcos is None:
                    continue
                mcos_found += 1

                cm = float(objective_class_match(
                    fcm=fcm, candidate_instance=x_mcos, target_class=target_class))

                variant_origs[variant].append(x_orig.copy())
                variant_cfs[variant].append(x_mcos.copy())
                variant_cms[variant].append(cm)
                variant_hvs[variant].append(hv)

                ablation_rows.append({
                    "variant":      variant,
                    "dataset":      args.dataset,
                    "instance_idx": int(idx),
                    "x_orig":       arr_to_str(x_orig),
                    "x_mcos":       arr_to_str(x_mcos),
                    "mcos_vars":    ",".join(str(v) for v in mcos),
                    "target_class": target_class,
                    "class_match":  cm,
                    "hv":           hv,
                })

            print(f"     MCOS encontrados: {mcos_found}/{len(pareto_sols)}")

    # ── Guardar ablation_results.csv ────────────────────────────────────────
    if not ablation_rows:
        print("\nNo se encontraron MCOS en ninguna variante.")
        return

    df_abl = pd.DataFrame(ablation_rows)
    path   = os.path.join(out_dir, "ablation_results.csv")
    df_abl.to_csv(path, index=False)
    print(f"\nGuardado: {path}  ({len(df_abl)} filas)")

    # ── Calcular métricas estándar por variante ─────────────────────────────
    summary_rows = []
    for variant in args.variants:
        if not variant_cfs[variant]:
            continue

        x_origs_arr = np.array(variant_origs[variant])
        x_cfs_arr   = np.array(variant_cfs[variant])
        cms_arr     = np.array(variant_cms[variant])
        y_pred      = (cms_arr == 0).astype(int)

        metrics = compute_metrics(
            x_origs          = x_origs_arr,
            x_cfs            = x_cfs_arr,
            y_pred_cfs       = y_pred,
            X_full           = X_norm,
            y_full           = y,
            continuous_vars  = cfg["continuous_vars"],
            causal_fn        = causal_fn,
            categorical_vars = categorical_vars,
        )

        summary_rows.append({
            "Variant":      variant,
            "N":            len(x_cfs_arr),
            "HV":           round(float(np.nanmean(variant_hvs[variant])), 6),
            "%Tcv":         metrics["pct_tcv"],
            "%Ccv":         metrics["pct_ccv"],
            "Cat.Prox":     metrics["cat_prox"],
            "Cont.Prox":    metrics["cont_prox"],
            "Feasibility":  metrics["feasibility"],
            "Plausibility": metrics["plausibility"],
        })

    if not summary_rows:
        print("No hay datos para el resumen.")
        return

    df_summary = pd.DataFrame(summary_rows)
    df_summary["_order"] = df_summary["Variant"].map(
        {v: i for i, v in enumerate(ALL_VARIANTS)})
    df_summary = df_summary.sort_values("_order").drop(columns="_order")

    summary_path = os.path.join(out_dir, "ablation_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"Guardado: {summary_path}")

    # ── Imprimir tabla paper ────────────────────────────────────────────────
    cols   = ["HV", "%Tcv", "%Ccv", "Cat.Prox", "Cont.Prox", "Feasibility", "Plausibility"]
    header = f"{'Variant':<16} {'N':>4}" + "".join(f"{c:>14}" for c in cols)
    sep    = "─" * len(header)

    print(f"\n{sep}")
    print("  ABLATION SUMMARY")
    print(sep)
    print(header)
    print(sep)
    for _, row in df_summary.iterrows():
        vals = ""
        for c in cols:
            v = row[c]
            vals += f"{float(v):>14.4f}" if not pd.isna(v) else f"{'N/A':>14}"
        print(f"{row['Variant']:<16} {int(row['N']):>4}{vals}")
    print(sep)

    if pareto_rows:
        path = os.path.join(out_dir, "ablation_pareto.csv")
        pd.DataFrame(pareto_rows).to_csv(path, index=False)
        print(f"Guardado: {path}  ({len(pareto_rows)} filas)")


if __name__ == "__main__":
    main()
