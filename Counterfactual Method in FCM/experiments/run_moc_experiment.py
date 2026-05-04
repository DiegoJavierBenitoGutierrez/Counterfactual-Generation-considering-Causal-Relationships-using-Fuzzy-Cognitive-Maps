#!/usr/bin/env python3
"""
run_moc_experiment.py
---------------------
Implementacion de MOC (Dandl et al., 2020) en Python con pymoo 0.6.
Usa NSGA-II con 4 objetivos:
  o1: distancia prediccion al target (validez)
  o2: distancia Gower al original (proximidad mixta)
  o3: numero de features cambiadas (sparsity L0)
  o4: distancia Gower al vecino mas cercano en training (plausibilidad)

El frente de Pareto completo se exporta para calcular HV.
"""

import argparse, os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.indicators.hv import HV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Configuracion ────────────────────────────────────────────────────────────
DATASET_CONFIGS = {
    "simple_bn": {
        "dataset_path":   "./datasets_causales/simple_bn.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [],
        "continuous_vars": [0, 1, 2],
        "causal_check":   "simple_bn",
    },
    "income": {
        "dataset_path":   "./datasets_causales/income.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [0, 1, 3, 4, 5, 6, 7],
        "continuous_vars": [2, 8, 9, 10, 11],
        "causal_check":   "income",
    },
    "german_credit": {
        "dataset_path":   "./datasets_causales/german_credit.csv",
        "immutable_vars": [0],
        "binary_vars":    [1],
        "discrete_vars":  [2, 3, 4, 5, 8],
        "continuous_vars": [6, 7],
        "causal_check":   "german_credit",
    },
    "heart_disease": {
        "dataset_path":   "./datasets_causales/heart_disease.csv",
        "immutable_vars": [0],
        "binary_vars":    [1, 5, 8],
        "discrete_vars":  [2, 6, 9, 11],
        "continuous_vars": [3, 4, 7, 10],
        "causal_check":   "heart_disease",
    },
}

# ── Restricciones causales (mismas que evaluate_metrics.py) ─────────────────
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

LOF_K = 5
KNN_K = 5

# ── Distancia Gower ──────────────────────────────────────────────────────────
def gower_dist(a, b, ranges, categorical_vars):
    """Distancia Gower entre dos instancias."""
    n = len(a)
    d = 0.0
    for j in range(n):
        if j in categorical_vars:
            d += float(a[j] != b[j])
        else:
            r = ranges[j]
            if r > 1e-10:
                d += abs(a[j] - b[j]) / r
            # si r=0 no contribuye
    return d / n

# ── Problema MOC ─────────────────────────────────────────────────────────────
class MOCProblem(ElementwiseProblem):
    def __init__(self, x0, pred_model, X_train, ranges,
                 categorical_vars, immutable_vars,
                 xl, xu, n_var, target_class=1):
        super().__init__(
            n_var=n_var, n_obj=4, n_constr=0,
            xl=xl, xu=xu
        )
        self.x0            = x0
        self.pred_model    = pred_model
        self.X_train       = X_train
        self.ranges        = ranges
        self.categorical_vars = set(categorical_vars)
        self.immutable_vars   = set(immutable_vars)
        self.target_class  = target_class
        self.nn = NearestNeighbors(n_neighbors=1)
        self.nn.fit(X_train)

    def _evaluate(self, x, out, *args, **kwargs):
        # Forzar variables inmutables
        x = x.copy()
        for j in self.immutable_vars:
            x[j] = self.x0[j]
        # Redondear categoricas
        for j in self.categorical_vars:
            x[j] = round(x[j])

        # o1: distancia de prediccion al target
        try:
            prob = self.pred_model.predict_proba(x.reshape(1, -1))[0]
            pred = prob[self.target_class]
            o1 = max(0.0, 0.5 - pred) if self.target_class == 1 else max(0.0, pred - 0.5)
        except Exception:
            o1 = 1.0

        # o2: distancia Gower al original
        o2 = gower_dist(x, self.x0, self.ranges, self.categorical_vars)

        # o3: numero de features cambiadas (L0 normalizado)
        o3 = float(np.sum(np.abs(x - self.x0) > 1e-4)) / len(x)

        # o4: distancia Gower al vecino mas cercano en training
        dist, _ = self.nn.kneighbors(x.reshape(1, -1))
        o4 = float(dist[0, 0])

        out["F"] = [o1, o2, o3, o4]

# ── Metricas escalares ───────────────────────────────────────────────────────
def compute_metrics(x_origs, x_cfs, y_pred_cfs, X_full, y_full,
                    continuous_vars, causal_fn):
    n = len(x_origs)
    pct_tcv = float(np.mean(y_pred_cfs == 1) * 100)
    pct_ccv = float(np.mean([causal_fn(x_origs[i], x_cfs[i])
                              for i in range(n)]) * 100)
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
        "pct_tcv":      round(pct_tcv, 2),
        "pct_ccv":      round(pct_ccv, 2),
        "cont_prox":    round(cont_prox, 4),
        "feasibility":  round(feasibility, 4),
        "plausibility": round(plausibility, 4),
    }

def compute_hv_normalized(pareto_F):
    """HV con objetivos normalizados a [0,1]."""
    if len(pareto_F) == 0:
        return float("nan")
    objs = pareto_F.copy().astype(float)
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

# ── Runner por dataset ───────────────────────────────────────────────────────
def run_dataset(dataset_name, num_instances, seed, pop_size, n_gen):
    cfg = DATASET_CONFIGS[dataset_name]
    out_dir = os.path.join("results", dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"MOC — Dataset: {dataset_name}")
    print(f"{'='*60}")

    df = pd.read_csv(cfg["dataset_path"])
    feat_cols = list(df.columns[:-1])
    label_col = df.columns[-1]
    X = df[feat_cols].astype(float).values
    y = df[label_col].astype(int).values
    n_var = X.shape[1]

    categorical_vars = sorted(set(cfg["binary_vars"]) | set(cfg["discrete_vars"]))
    continuous_vars  = cfg["continuous_vars"]
    immutable_vars   = cfg["immutable_vars"]
    causal_fn        = CAUSAL_FN[cfg["causal_check"]]

    # Bounds y rangos
    xl     = X.min(axis=0)
    xu     = X.max(axis=0)
    ranges = xu - xl
    ranges[ranges == 0] = 1.0

    # Train/test split
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(y)),
        test_size=0.3, random_state=seed, stratify=y
    )

    # Modelo predictor
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)
    print(f"RF Accuracy:  {accuracy_score(y_te, y_pred):.4f}")
    print(f"RF Precision: {precision_score(y_te, y_pred, average='weighted'):.4f}")
    print(f"RF Recall:    {recall_score(y_te, y_pred, average='weighted'):.4f}")
    print(f"RF F1:        {f1_score(y_te, y_pred, average='weighted'):.4f}")
    

    # Instancias Y0
    y_pred_te = rf.predict(X_te)
    y0_idx    = np.where(y_pred_te == 0)[0]
    X_y0      = X_te[y0_idx]

    np.random.seed(seed)
    chosen  = np.random.choice(len(X_y0),
                               size=min(num_instances, len(X_y0)),
                               replace=False)
    X_query = X_y0[chosen]
    print(f"Instancias a explicar: {len(X_query)}")

    # Operadores NSGA-II
    sampling  = FloatRandomSampling()
    crossover = SBX(prob=1.0, eta=3.0)
    mutation  = PM(eta=3.0)

    rows          = []
    pareto_rows   = []
    x_origs_list  = []
    x_cfs_list    = []
    y_preds_list  = []
    hv_values     = []

    for i, x0 in enumerate(X_query):
        print(f"  Instancia {i+1}/{len(X_query)} ...", end=" ", flush=True)

        # Bounds con inmutables fijados
        xl_i = xl.copy(); xu_i = xu.copy()
        for j in immutable_vars:
            xl_i[j] = x0[j]; xu_i[j] = x0[j]
        # Evitar xl==xu en variables continuas (NaN en mutation)
        for j in range(n_var):
            if j not in categorical_vars and abs(xu_i[j] - xl_i[j]) < 1e-6:
                xu_i[j] = xl_i[j] + 1e-6

        problem = MOCProblem(
            x0, rf, X_tr, ranges,
            categorical_vars, immutable_vars,
            xl_i, xu_i, n_var, target_class=1
        )
        algorithm = NSGA2(
            pop_size=pop_size,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )

        try:
            res = minimize(
                problem, algorithm,
                ("n_gen", n_gen),
                seed=seed, verbose=False
            )
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        if res.X is None or len(res.X) == 0:
            print("sin soluciones")
            continue

        # Convertir a float y forzar inmutables/categoricas
        X_pareto = res.X.astype(float)
        for j in immutable_vars:
            X_pareto[:, j] = x0[j]
        for j in categorical_vars:
            X_pareto[:, j] = np.round(X_pareto[:, j])
        X_pareto = np.clip(X_pareto, xl, xu)

        F_pareto = res.F.astype(float)

        # HV normalizado del frente
        hv = compute_hv_normalized(F_pareto)
        hv_values.append(hv)

        # Mejor CF: minima distancia al target (o1 minima) y luego mas cercano
        valid_mask = X_pareto[F_pareto[:, 0] < 0.5] if np.any(F_pareto[:, 0] < 0.5) \
                     else X_pareto
        if len(valid_mask) == 0:
            valid_mask = X_pareto
        dists = np.linalg.norm(valid_mask - x0, axis=1)
        x_cf_best = valid_mask[np.argmin(dists)]

        y_pred_cf = int(rf.predict(x_cf_best.reshape(1, -1))[0])

        x_origs_list.append(x0)
        x_cfs_list.append(x_cf_best)
        y_preds_list.append(y_pred_cf)

        # Guardar frente de Pareto
        for sol_idx, (x_sol, f_sol) in enumerate(zip(X_pareto, F_pareto)):
            pareto_rows.append({
                "instance_idx": i,
                "solution_idx": sol_idx,
                "x_solution":   ",".join(f"{v:.6f}" for v in x_sol),
                "o1": f_sol[0], "o2": f_sol[1],
                "o3": f_sol[2], "o4": f_sol[3],
            })

        rows.append({
            "instance_idx": i,
            "x_orig":  ",".join(f"{v:.6f}" for v in x0),
            "x_cf":    ",".join(f"{v:.6f}" for v in x_cf_best),
            "y_pred_cf": y_pred_cf,
            "hv_normalized": round(hv, 6),
        })
        print(f"OK  (frente={len(X_pareto)} sols, HV={hv:.4f})")

    if not rows:
        print("Sin resultados.")
        return None

    x_origs    = np.array(x_origs_list)
    x_cfs      = np.array(x_cfs_list)
    y_pred_cfs = np.array(y_preds_list)
    mean_hv    = float(np.nanmean(hv_values))

    # Metricas escalares
    metrics = compute_metrics(
        x_origs, x_cfs, y_pred_cfs,
        X_full=X, y_full=y,
        continuous_vars=continuous_vars,
        causal_fn=causal_fn,
    )
    metrics["hv"] = round(mean_hv, 6)
    metrics["n"]  = len(rows)

    # Guardar CSVs
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, "moc_results.csv"), index=False)
    pd.DataFrame(pareto_rows).to_csv(
        os.path.join(out_dir, "moc_pareto_fronts.csv"), index=False)

    print(f"\n  %Tcv={metrics['pct_tcv']}%  %Ccv={metrics['pct_ccv']}%  "
          f"ContProx={metrics['cont_prox']}  "
          f"Feasibility={metrics['feasibility']}  "
          f"Plausibility={metrics['plausibility']}  "
          f"HV={metrics['hv']}")

    return metrics

# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        choices=list(DATASET_CONFIGS.keys()),
                        default=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--num_instances", type=int, default=100)
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--pop_size",      type=int, default=100)
    parser.add_argument("--n_gen",         type=int, default=100)
    args = parser.parse_args()

    for ds in args.datasets:
        run_dataset(ds, args.num_instances, args.seed,
                    args.pop_size, args.n_gen)
