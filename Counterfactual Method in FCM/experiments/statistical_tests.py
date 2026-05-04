#!/usr/bin/env python3
"""
statistical_tests.py
--------------------
1. Genera contrafactuales con FCM-causal, MOC y DiCE sobre las MISMAS instancias
   fijas (seed controlado) por dataset.
2. Calcula test de Wilcoxon signed-rank entre FCM vs cada método por métrica.
3. Imprime tabla de resultados y tabla de p-valores para el paper.

Métricas comparadas: %Tcv, %Ccv, Cont.Prox, Feasibility, Plausibility

Salida:
  results/{dataset}/statistical/fcm_results.csv
  results/{dataset}/statistical/moc_results.csv
  results/{dataset}/statistical/dice_results.csv
  results/{dataset}/statistical/wilcoxon_results.csv
  results/{dataset}/statistical/summary_table.csv

Usage:
    python experiments/statistical_tests.py --dataset simple_bn --num_instances 50
    python experiments/statistical_tests.py --dataset german_credit --num_instances 100
    python experiments/statistical_tests.py  # todos los datasets
"""

import argparse
import os
import sys
import warnings
from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem, ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

import dice_ml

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
        "fcm_pop_size":    50,
        "fcm_n_gen":       100,
        "moc_pop_size":    100,
        "moc_n_gen":       100,
    },
    "income": {
        "model_path":      "./modelos/fcm_model_simple_income.pkl",
        "dataset_path":    "./datasets_causales/income.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [0, 1, 3, 4, 5, 6, 7],
        "continuous_vars": [2, 8, 9, 10, 11],
        "causal_check":    "income",
        "fcm_pop_size":    30,
        "fcm_n_gen":       30,
        "moc_pop_size":    100,
        "moc_n_gen":       100,
    },
    "german_credit": {
        "model_path":      "./experimentos_contrafactuales/modelos/fcm_model_german_credit.pkl",
        "dataset_path":    "./datasets_causales/german_credit.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [1, 2, 3, 4, 5, 8],
        "continuous_vars": [6, 7],
        "causal_check":    "german_credit",
        "fcm_pop_size":    100,
        "fcm_n_gen":       10,
        "moc_pop_size":    100,
        "moc_n_gen":       100,
    },
    "heart_disease": {
        "model_path":      "./experimentos_contrafactuales/modelos/fcm_model_heart_disease.pkl",
        "dataset_path":    "./datasets_causales/heart_disease.csv",
        "immutable_vars":  [],
        "binary_vars":     [],
        "discrete_vars":   [1, 2, 5, 6, 8, 10, 11, 12],
        "continuous_vars": [3, 4, 7, 10],
        "causal_check":    "heart_disease",
        "fcm_pop_size":    30,
        "fcm_n_gen":       50,
        "moc_pop_size":    100,
        "moc_n_gen":       100,
    },
}

LOF_K     = 5
KNN_K     = 5
DICE_CFS  = 10   # CFs que pide DiCE por instancia (devuelve el mejor)
ALPHA     = 0.05 # umbral de significancia

# ============================================================
# Restricciones causales
# ============================================================
def check_causal_simple_bn(x_orig, x_cf, tol=1e-4):
    d1, d2, d3 = x_cf[0]-x_orig[0], x_cf[1]-x_orig[1], x_cf[2]-x_orig[2]
    if abs(d3) < tol: return True
    return ((abs(d1)<tol or np.sign(d1)==np.sign(d3)) and
            (abs(d2)<tol or np.sign(d2)==np.sign(d3)))

def check_causal_income(x_orig, x_cf, tol=1e-4):
    if x_cf[0] - x_orig[0] < -tol: return False
    if x_cf[0] - x_orig[0] > tol and x_cf[3] - x_orig[3] < -tol: return False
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
# Métricas por instancia (para Wilcoxon necesitamos valor por instancia)
# ============================================================
def per_instance_metrics(x_orig, x_cf, y_pred_cf,
                          X_full, y_full,
                          continuous_vars, categorical_vars, causal_fn,
                          nn_feasibility, lof_plausibility):
    """
    Devuelve dict con métricas escalares para UNA instancia.
    nn_feasibility y lof_plausibility son modelos ya entrenados
    (evita reentrenar para cada instancia).
    """
    tcv = 1.0 if y_pred_cf == 1 else 0.0
    ccv = 1.0 if causal_fn(x_orig, x_cf) else 0.0

    # Cat.Prox: % variables categóricas sin cambiar (mayor = mejor)
    if categorical_vars:
        cat_prox = float(np.mean(
            np.isclose(x_orig[categorical_vars],
                       x_cf[categorical_vars], atol=1e-4)
        ))
    else:
        cat_prox = float("nan")

    if continuous_vars:
        cont_prox = float(1.0 - np.mean(
            np.abs(x_orig[continuous_vars] - x_cf[continuous_vars])))
    else:
        cont_prox = float("nan")

    dist, _ = nn_feasibility.kneighbors(x_cf.reshape(1, -1))
    feasibility = float(dist[0].mean())

    plausibility = float(-lof_plausibility.score_samples(x_cf.reshape(1, -1))[0])

    return {
        "tcv":         tcv,
        "ccv":         ccv,
        "cat_prox":    cat_prox,
        "cont_prox":   cont_prox,
        "feasibility": feasibility,
        "plausibility":plausibility,
    }

# ============================================================
# FCM-causal: MixedVariableRepair + Problem + MCOS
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
            min_val = self.min_vals[idx]
            max_val = self.max_vals[idx]
            eps = 1e-6
            X[:, idx] = (
                np.round(
                    (X[:, idx] + np.random.uniform(-eps, eps, size=X.shape[0]))
                    * (max_val - min_val)
                ) / max(max_val - min_val, 1)
            )
        return X


class FCMCausalProblem(Problem):
    """FCM-causal: f1 + f2 + f3 con constraint G de clase."""
    def __init__(self, original_instance, objectives, fcm, target_class):
        self.original_instance = np.array(original_instance, dtype=float)
        self.objectives        = objectives
        self.fcm               = fcm
        self.target_class      = target_class
        n_var        = len(original_instance)
        n_obj        = len(objectives)
        n_ieq_constr = len([n for n in fcm.nodes if n.startswith("Y")]) - 1
        super().__init__(n_var=n_var, n_obj=n_obj,
                         n_ieq_constr=n_ieq_constr, xl=0.0, xu=1.0)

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


def run_fcm_instance(fcm, x_orig, target_class, cfg, X_min, X_max,
                     W, node_names, G_fcm):
    """Corre FCM-causal sobre una instancia. Devuelve x_mcos o None."""
    input_nodes  = [n for n in fcm.nodes if not n.startswith("Y")]
    output_nodes = [n for n in fcm.nodes if n.startswith("Y")]

    def predict_fcm(x):
        for node in fcm.nodes.values():
            node.activation = 0.0; node.history = []
        for i, n in enumerate(input_nodes):
            fcm.nodes[n].activation = float(x[i])
        fcm.run_inference()
        outs = {n: fcm.nodes[n].activation for n in output_nodes}
        return max(outs, key=outs.get)

    # Precomputaciones
    for n in fcm.nodes:
        fcm.nodes[n].activation = 0.0; fcm.nodes[n].history = []
    for i, nm in enumerate(node_names[:len(x_orig)]):
        fcm.nodes[nm].activation = float(x_orig[i])
    fcm.run_inference()
    A_orig = np.array([
        np.mean(fcm.nodes[nm].history) if fcm.nodes[nm].history
        else fcm.nodes[nm].activation for nm in node_names], dtype=float)

    influences_orig = precompute_original_influences(
        fcm, x_orig, precomputed_G=G_fcm,
        precomputed_W=W, precomputed_node_names=node_names)

    f1_obj = partial(objective_class_match, fcm=fcm, target_class=target_class)
    f2_obj = partial(objective_causal_influence, fcm=fcm,
                     influences_orig=influences_orig,
                     precomputed_G=G_fcm, precomputed_W=W)
    f3_obj = partial(objective_causal_coherence, fcm=fcm,
                     original_instance=x_orig,
                     precomputed_A_orig=A_orig,
                     precomputed_W=W, precomputed_node_names=node_names)

    problem = FCMCausalProblem(
        original_instance=x_orig,
        objectives=[f1_obj, f2_obj, f3_obj],
        fcm=fcm, target_class=target_class)

    algorithm = NSGA2(
        pop_size=cfg["fcm_pop_size"],
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=1.0/len(x_orig), eta=20),
        repair=MixedVariableRepair(
            original_instance=x_orig,
            immutable_vars=cfg["immutable_vars"],
            binary_vars=cfg["binary_vars"],
            discrete_vars=cfg["discrete_vars"],
            min_vals=X_min, max_vals=X_max),
        eliminate_duplicates=True)

    res = minimize(problem, algorithm,
                   termination=('n_gen', cfg["fcm_n_gen"]), verbose=False)
    if res.X is None:
        return None

    sols = res.pop.get('X')
    objs = res.pop.get('F')
    nds  = NonDominatedSorting().do(objs, only_non_dominated_front=True)
    pareto_sols = sols[nds]

    # Buscar MCOS en el frente
    for sol in pareto_sols:
        mcos, x_mcos = find_mcos(x_orig, sol, predict_fcm, target_class)
        if x_mcos is not None:
            return x_mcos
    return None

# ============================================================
# MOC
# ============================================================
def gower_dist(a, b, ranges, categorical_vars):
    n = len(a)
    d = 0.0
    for j in range(n):
        if j in categorical_vars:
            d += float(a[j] != b[j])
        else:
            r = ranges[j]
            if r > 1e-10:
                d += abs(a[j] - b[j]) / r
    return d / n


class MOCProblem(ElementwiseProblem):
    def __init__(self, x0, pred_model, X_train, ranges,
                 categorical_vars, immutable_vars, xl, xu, n_var):
        super().__init__(n_var=n_var, n_obj=4, n_constr=0, xl=xl, xu=xu)
        self.x0            = x0
        self.pred_model    = pred_model
        self.ranges        = ranges
        self.categorical_vars = set(categorical_vars)
        self.immutable_vars   = set(immutable_vars)
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(X_train)
        self.nn = nn

    def _evaluate(self, x, out, *args, **kwargs):
        x = x.copy()
        for j in self.immutable_vars:
            x[j] = self.x0[j]
        for j in self.categorical_vars:
            x[j] = round(x[j])
        try:
            prob = self.pred_model.predict_proba(x.reshape(1, -1))[0]
            o1   = max(0.0, 0.5 - prob[1])
        except Exception:
            o1 = 1.0
        o2 = gower_dist(x, self.x0, self.ranges, self.categorical_vars)
        o3 = float(np.sum(np.abs(x - self.x0) > 1e-4)) / len(x)
        dist, _ = self.nn.kneighbors(x.reshape(1, -1))
        o4 = float(dist[0, 0])
        out["F"] = [o1, o2, o3, o4]


def run_moc_instance(x_orig, rf, X_train, cfg, X_full):
    """Corre MOC sobre una instancia. Devuelve x_cf (mejor solución) o None."""
    n_var = len(x_orig)
    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))
    immutable_vars = cfg.get("immutable_vars", [])

    xl     = X_full.min(axis=0)
    xu     = X_full.max(axis=0)
    ranges = xu - xl
    ranges[ranges == 0] = 1.0

    xl_i = xl.copy(); xu_i = xu.copy()
    for j in immutable_vars:
        xl_i[j] = x_orig[j]; xu_i[j] = x_orig[j]
    for j in range(n_var):
        if j not in categorical_vars and abs(xu_i[j] - xl_i[j]) < 1e-6:
            xu_i[j] = xl_i[j] + 1e-6

    problem = MOCProblem(x_orig, rf, X_train, ranges,
                         categorical_vars, immutable_vars,
                         xl_i, xu_i, n_var)
    algorithm = NSGA2(
        pop_size=cfg["moc_pop_size"],
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=1.0, eta=3.0),
        mutation=PM(eta=3.0),
        eliminate_duplicates=True)

    try:
        res = minimize(problem, algorithm,
                       ("n_gen", cfg["moc_n_gen"]), verbose=False)
    except Exception:
        return None

    if res.X is None or len(res.X) == 0:
        return None

    X_pareto = res.X.astype(float)
    F_pareto = res.F.astype(float)
    for j in immutable_vars:
        X_pareto[:, j] = x_orig[j]
    for j in categorical_vars:
        X_pareto[:, j] = np.round(X_pareto[:, j])
    X_pareto = np.clip(X_pareto, xl, xu)

    # Mejor CF: mínimo o1 (validez) desempate por distancia
    valid_mask = X_pareto[F_pareto[:, 0] < 0.5]
    pool = valid_mask if len(valid_mask) > 0 else X_pareto
    dists = np.linalg.norm(pool - x_orig, axis=1)
    return pool[np.argmin(dists)]

# ============================================================
# DiCE
# ============================================================
def run_dice_instance(x_orig, explainer, feat_cols, rf, immutable_vars):
    """Corre DiCE sobre una instancia. Devuelve x_cf (mejor CF) o None."""
    df_query = pd.DataFrame([x_orig], columns=feat_cols)
    feat_names = list(df_query.columns)
    immutable_names = [feat_names[i] for i in immutable_vars]
    features_to_vary = [f for f in feat_names if f not in immutable_names]

    try:
        cf_result = explainer.generate_counterfactuals(
            df_query, total_CFs=DICE_CFS,
            desired_class=1,
            features_to_vary=features_to_vary)
        cf_df = cf_result.cf_examples_list[0].final_cfs_df
    except Exception:
        return None

    if cf_df is None or len(cf_df) == 0:
        return None

    # Elegir el CF más cercano al original que predice clase 1
    x_cfs  = cf_df[feat_cols].values.astype(float)
    y_pred = rf.predict(x_cfs)
    valid  = x_cfs[y_pred == 1]
    pool   = valid if len(valid) > 0 else x_cfs
    dists  = np.linalg.norm(pool - x_orig, axis=1)
    return pool[np.argmin(dists)]

# ============================================================
# Wilcoxon helper
# ============================================================
def wilcoxon_test(values_a, values_b, metric_name):
    """
    Wilcoxon signed-rank entre dos listas de valores por instancia.
    Devuelve (statistic, p_value, significant, direction).
    direction: 'A>B' si A es mejor, 'B>A' si B es mejor.
    Para %Tcv, %Ccv, Cont.Prox: mayor es mejor.
    Para Feasibility, Plausibility: menor es mejor.
    """
    a = np.array(values_a, dtype=float)
    b = np.array(values_b, dtype=float)

    # Eliminar pares con NaN
    valid = ~(np.isnan(a) | np.isnan(b))
    a, b  = a[valid], b[valid]

    if np.all(a == b):
        return 0.0, 1.0, False, "iguales"

    try:
        stat, pval = wilcoxon(a, b, alternative="two-sided")
    except Exception as e:
        return float("nan"), float("nan"), False, str(e)

    significant = pval < ALPHA
    higher_is_better = metric_name in ("tcv", "ccv", "cat_prox", "cont_prox")
    mean_a, mean_b = np.mean(a), np.mean(b)
    if higher_is_better:
        direction = "FCM>other" if mean_a > mean_b else "other>FCM"
    else:
        direction = "FCM>other" if mean_a < mean_b else "other>FCM"

    return float(stat), float(pval), significant, direction

# ============================================================
# Runner principal por dataset
# ============================================================
def run_dataset(dataset_name, num_instances, seed):
    cfg = DATASET_CONFIGS[dataset_name]
    out_dir = os.path.join("results", dataset_name, "statistical")
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)

    causal_fn = CAUSAL_FN[cfg["causal_check"]]

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")

    # ── Cargar dataset ──────────────────────────────────────────
    df        = pd.read_csv(cfg["dataset_path"])
    feat_cols = list(df.columns[:-1])
    label_col = df.columns[-1]
    X         = df[feat_cols].astype(float).values
    y         = df[label_col].astype(int).values

    # Normalizar para FCM
    X_min  = X.min(axis=0)
    X_max  = X.max(axis=0)
    X_norm = (X - X_min) / np.where(X_max - X_min != 0, X_max - X_min, 1)

    # ── Entrenar RF (para MOC y DiCE) ───────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X_tr, y_tr)
    print(f"RF accuracy: {rf.score(X_te, y_te):.4f}")

    # ── Cargar FCM ──────────────────────────────────────────────
    fcm          = FuzzyCognitiveMap.load(cfg["model_path"])
    input_nodes  = [n for n in fcm.nodes if not n.startswith("Y")]
    output_nodes = [n for n in fcm.nodes if n.startswith("Y")]
    W, _, node_names = fcm.get_weight_matrix()
    G_fcm            = build_fcm_graph(W, node_names)

    source_class = output_nodes[0]
    target_class = output_nodes[1] if len(output_nodes) > 1 else output_nodes[0]
    source_label = int(source_class.replace("Y", ""))

    def predict_fcm(x):
        for node in fcm.nodes.values():
            node.activation = 0.0; node.history = []
        for i, n in enumerate(input_nodes):
            fcm.nodes[n].activation = float(x[i])
        fcm.run_inference()
        outs = {n: fcm.nodes[n].activation for n in output_nodes}
        return max(outs, key=outs.get)

    # ── Seleccionar instancias compartidas ──────────────────────
    correct_indices = [
        idx for idx in np.where(y == source_label)[0]
        if predict_fcm(X_norm[idx]) == source_class
    ]
    if not correct_indices:
        print("No hay instancias válidas. Saliendo.")
        return None

    chosen = np.random.choice(
        correct_indices,
        size=min(num_instances, len(correct_indices)),
        replace=False)
    print(f"Instancias seleccionadas: {len(chosen)}")

    # Guardar instancias compartidas
    pd.DataFrame({
        "instance_idx": chosen,
        "x_orig": [",".join(f"{v:.6f}" for v in X_norm[i]) for i in chosen]
    }).to_csv(os.path.join(out_dir, "shared_instances.csv"), index=False)

    # ── Entrenar modelos de métricas (una vez) ──────────────────
    X_pos = X_norm[y == 1]
    nn_feasibility = NearestNeighbors(n_neighbors=KNN_K)
    nn_feasibility.fit(X_pos if len(X_pos) >= KNN_K else X_norm)

    lof_plausibility = LocalOutlierFactor(n_neighbors=LOF_K, novelty=True)
    lof_plausibility.fit(X_norm)

    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))

    # DiCE setup (una vez por dataset)
    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))
    continuous_names = [feat_cols[i] for i in cfg["continuous_vars"]]
    df_tr_dice = pd.DataFrame(X_tr, columns=feat_cols)
    df_tr_dice[label_col] = y_tr
    dice_data    = dice_ml.Data(dataframe=df_tr_dice,
                                continuous_features=continuous_names,
                                outcome_name=label_col)
    dice_model   = dice_ml.Model(model=rf, backend="sklearn")
    dice_explainer = dice_ml.Dice(dice_data, dice_model, method="genetic")

    # ── Correr los 3 métodos por instancia ──────────────────────
    results = {"FCM": [], "MOC": [], "DiCE": []}

    for inst_num, idx in enumerate(chosen):
        x_norm = X_norm[idx]
        x_raw  = X[idx]
        print(f"  [{inst_num+1}/{len(chosen)}] idx={idx}", end=" ", flush=True)

        # --- FCM-causal ---
        x_cf_fcm = run_fcm_instance(
            fcm, x_norm, target_class, cfg, X_min, X_max, W, node_names, G_fcm)
        if x_cf_fcm is not None:
            y_pred_fcm = 1 if predict_fcm(x_cf_fcm) == target_class else 0
            m = per_instance_metrics(
                x_norm, x_cf_fcm, y_pred_fcm,
                X_norm, y, cfg["continuous_vars"], categorical_vars,
                causal_fn, nn_feasibility, lof_plausibility)
            m["instance_idx"] = int(idx)
            m["x_orig"]  = ",".join(f"{v:.6f}" for v in x_norm)
            m["x_cf"]    = ",".join(f"{v:.6f}" for v in x_cf_fcm)
            results["FCM"].append(m)
            print("FCM✓", end=" ")
        else:
            print("FCM✗", end=" ")

        # --- MOC ---
        x_cf_moc = run_moc_instance(x_raw, rf, X_tr, cfg, X)
        if x_cf_moc is not None:
            # Normalizar para métricas consistentes
            x_cf_moc_norm = (x_cf_moc - X_min) / np.where(
                X_max - X_min != 0, X_max - X_min, 1)
            y_pred_moc = int(rf.predict(x_cf_moc.reshape(1, -1))[0])
            m = per_instance_metrics(
                x_norm, x_cf_moc_norm, y_pred_moc,
                X_norm, y, cfg["continuous_vars"], categorical_vars,
                causal_fn, nn_feasibility, lof_plausibility)
            m["instance_idx"] = int(idx)
            m["x_orig"] = ",".join(f"{v:.6f}" for v in x_norm)
            m["x_cf"]   = ",".join(f"{v:.6f}" for v in x_cf_moc_norm)
            results["MOC"].append(m)
            print("MOC✓", end=" ")
        else:
            print("MOC✗", end=" ")

        # --- DiCE ---
        x_cf_dice = run_dice_instance(
            x_raw, dice_explainer, feat_cols, rf, cfg["immutable_vars"])
        if x_cf_dice is not None:
            x_cf_dice_norm = (x_cf_dice - X_min) / np.where(
                X_max - X_min != 0, X_max - X_min, 1)
            y_pred_dice = int(rf.predict(x_cf_dice.reshape(1, -1))[0])
            m = per_instance_metrics(
                x_norm, x_cf_dice_norm, y_pred_dice,
                X_norm, y, cfg["continuous_vars"], categorical_vars,
                causal_fn, nn_feasibility, lof_plausibility)
            m["instance_idx"] = int(idx)
            m["x_orig"] = ",".join(f"{v:.6f}" for v in x_norm)
            m["x_cf"]   = ",".join(f"{v:.6f}" for v in x_cf_dice_norm)
            results["DiCE"].append(m)
            print("DiCE✓")
        else:
            print("DiCE✗")

    # ── Guardar CSVs por método ─────────────────────────────────
    metric_cols = ["tcv", "ccv", "cont_prox", "feasibility", "plausibility"]
    for method, rows in results.items():
        if rows:
            pd.DataFrame(rows).to_csv(
                os.path.join(out_dir, f"{method.lower()}_results.csv"),
                index=False)

    # ── Alinear instancias comunes para Wilcoxon ────────────────
    # Solo usar instancias donde los 3 métodos produjeron CF
    fcm_idx  = {r["instance_idx"]: r for r in results["FCM"]}
    moc_idx  = {r["instance_idx"]: r for r in results["MOC"]}
    dice_idx = {r["instance_idx"]: r for r in results["DiCE"]}
    common_all   = sorted(set(fcm_idx) & set(moc_idx) & set(dice_idx))
    common_moc   = sorted(set(fcm_idx) & set(moc_idx))
    common_dice  = sorted(set(fcm_idx) & set(dice_idx))

    print(f"\n  Instancias comunes FCM∩MOC∩DiCE: {len(common_all)}")
    print(f"  Instancias comunes FCM∩MOC:      {len(common_moc)}")
    print(f"  Instancias comunes FCM∩DiCE:     {len(common_dice)}")

    # ── Tests de Wilcoxon ───────────────────────────────────────
    wilcoxon_rows = []
    METRICS = ["tcv", "ccv", "cat_prox", "cont_prox", "feasibility", "plausibility"]
    METRIC_LABELS = {
        "tcv":         "%Tcv",
        "ccv":         "%Ccv",
        "cat_prox":    "Cat.Prox",
        "cont_prox":   "Cont.Prox",
        "feasibility": "Feasibility",
        "plausibility":"Plausibility",
    }

    for other_method, common_idx in [("MOC", common_moc), ("DiCE", common_dice)]:
        other_idx = moc_idx if other_method == "MOC" else dice_idx
        for metric in METRICS:
            fcm_vals   = [fcm_idx[i][metric]   for i in common_idx]
            other_vals = [other_idx[i][metric] for i in common_idx]
            stat, pval, sig, direction = wilcoxon_test(
                fcm_vals, other_vals, metric)
            wilcoxon_rows.append({
                "dataset":    dataset_name,
                "comparison": f"FCM vs {other_method}",
                "metric":     METRIC_LABELS[metric],
                "n_pairs":    len(common_idx),
                "FCM_mean":   round(float(np.nanmean(fcm_vals)),   4),
                "other_mean": round(float(np.nanmean(other_vals)), 4),
                "statistic":  round(stat, 4) if not np.isnan(stat) else "N/A",
                "p_value":    round(pval, 4) if not np.isnan(pval) else "N/A",
                "significant":sig,
                "direction":  direction,
            })

    df_wilcoxon = pd.DataFrame(wilcoxon_rows)
    df_wilcoxon.to_csv(
        os.path.join(out_dir, "wilcoxon_results.csv"), index=False)

    # ── Tabla resumen de medias ─────────────────────────────────
    summary_rows = []
    for method, rows in results.items():
        if not rows:
            continue
        vals = {m: [r[m] for r in rows] for m in METRICS}
        summary_rows.append({
            "Method":       method,
            "N":            len(rows),
            "%Tcv":         round(float(np.nanmean(vals["tcv"]))*100,          2),
            "%Ccv":         round(float(np.nanmean(vals["ccv"]))*100,          2),
            "Cat.Prox":     round(float(np.nanmean(vals["cat_prox"])),         4),
            "Cont.Prox":    round(float(np.nanmean(vals["cont_prox"])),        4),
            "Feasibility":  round(float(np.nanmean(vals["feasibility"])),      4),
            "Plausibility": round(float(np.nanmean(vals["plausibility"])),     4),
        })
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(
        os.path.join(out_dir, "summary_table.csv"), index=False)

    # ── Imprimir tablas ─────────────────────────────────────────
    cols = ["%Tcv", "%Ccv", "Cat.Prox", "Cont.Prox", "Feasibility", "Plausibility"]
    sep  = "─" * 75
    print(f"\n{sep}")
    print(f"  RESUMEN DE MEDIAS — {dataset_name}")
    print(sep)
    header = f"{'Method':<8} {'N':>4}" + "".join(f"{c:>13}" for c in cols)
    print(header)
    print(sep)
    for _, row in df_summary.iterrows():
        vals = "".join(f"{float(row[c]):>13.4f}" for c in cols)
        print(f"{row['Method']:<8} {int(row['N']):>4}{vals}")
    print(sep)

    print(f"\n{sep}")
    print(f"  WILCOXON SIGNED-RANK (α={ALPHA}) — {dataset_name}")
    print(sep)
    print(f"{'Comparison':<16} {'Metric':<14} {'N':>4} "
          f"{'FCM':>8} {'Other':>8} {'p-val':>8} {'Sig':>5} {'Direction'}")
    print(sep)
    for _, row in df_wilcoxon.iterrows():
        sig_mark = "✓" if row["significant"] else " "
        print(f"{row['comparison']:<16} {row['metric']:<14} {row['n_pairs']:>4} "
              f"{row['FCM_mean']:>8.4f} {row['other_mean']:>8.4f} "
              f"{str(row['p_value']):>8} {sig_mark:>5}  {row['direction']}")
    print(sep)

    return df_summary, df_wilcoxon

# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Statistical tests FCM vs MOC vs DiCE")
    parser.add_argument("--datasets", nargs="+",
                        choices=list(DATASET_CONFIGS.keys()),
                        default=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--num_instances", type=int, default=50)
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    all_wilcoxon = []
    all_summary  = []

    for ds in args.datasets:
        result = run_dataset(ds, args.num_instances, args.seed)
        if result is None:
            continue
        df_summary, df_wilcoxon = result
        df_summary["Dataset"]  = ds
        df_wilcoxon["Dataset"] = ds
        all_summary.append(df_summary)
        all_wilcoxon.append(df_wilcoxon)

    if not all_summary:
        print("Sin resultados.")
        return

    # Tabla global agregada
    df_all_summary  = pd.concat(all_summary,  ignore_index=True)
    df_all_wilcoxon = pd.concat(all_wilcoxon, ignore_index=True)

    os.makedirs("results/statistical", exist_ok=True)
    df_all_summary.to_csv(
        "results/statistical/global_summary.csv", index=False)
    df_all_wilcoxon.to_csv(
        "results/statistical/global_wilcoxon.csv", index=False)

    # Tabla global de p-valores estilo paper
    print("\n" + "="*90)
    print("  TABLA GLOBAL DE P-VALORES (Wilcoxon FCM vs otros)")
    print("="*90)
    pivot = df_all_wilcoxon.pivot_table(
        index=["Dataset", "comparison"],
        columns="metric",
        values="p_value",
        aggfunc="first")
    print(pivot.to_string())
    print("="*90)
    print(f"\nGuardado: results/statistical/global_summary.csv")
    print(f"Guardado: results/statistical/global_wilcoxon.csv")


if __name__ == "__main__":
    main()
