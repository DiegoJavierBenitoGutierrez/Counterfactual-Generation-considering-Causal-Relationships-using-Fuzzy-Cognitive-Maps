#!/usr/bin/env python3
"""
compare_methods.py — Tabla comparativa final NeurIPS 2026
Metodos: FCM (tuyo), DiCE, ProCE, MOC
Metricas:
  Estandar  : %Tcv, %Ccv, Cat.Prox, Cont.Prox, Feasibility, Plausibility
  Causales  : Causal Influence (mean f2), Causal Coherence (mean f3)
              evaluadas sobre los CFs de TODOS los metodos con el FCM
  HV        : Hypervolume normalizado (FCM y MOC tienen frente real)
"""

import argparse, os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from pymoo.indicators.hv import HV

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fcm.FuzzyCognitiveMap import FuzzyCognitiveMap
from fcm.explainability.Counterfactual.counterfactual import (
    build_fcm_graph, precompute_original_influences,
    objective_causal_influence, objective_causal_coherence,
)

# ── Configuracion por dataset ────────────────────────────────────────────────
CONFIGS = {
    "simple_bn": {
        "dataset_path":   "./datasets_causales/simple_bn.csv",
        "fcm_model":      "./modelos/simple_bn_model.pkl",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [],
        "continuous_vars": [0, 1, 2],
        "causal_check":   "simple_bn",
        "proce_orig": r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\simple_bn\original-nsample-489.csv",
        "proce_cf":   r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\simple_bn\result_nin-10-ns-489-size-512-seed-1.csv",
    },
    "income": {
        "dataset_path":   "./datasets_causales/income.csv",
        "fcm_model":      "./modelos/fcm_model_simple_income.pkl",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [0, 1, 3, 4, 5, 6, 7],
        "continuous_vars": [2, 8, 9, 10, 11],
        "causal_check":   "income",
        "proce_orig": r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\adult\original-nsample-2.csv",
        "proce_cf":   r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\adult\result_nin-10-ns-2-size-512-seed-1.csv",
    },
    "german_credit": {
        "dataset_path":   "./datasets_causales/german_credit.csv",
        "fcm_model":      "./experimentos_contrafactuales/modelos/fcm_model_german_credit.pkl",
        "immutable_vars": [0],
        "binary_vars":    [1],
        "discrete_vars":  [2, 3, 4, 5, 8],
        "continuous_vars": [6, 7],
        "causal_check":   "german_credit",
        "proce_orig": r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\german\original-ns-2.csv",
        "proce_cf":   r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\german\result-ns-2-size-512-seed-1.csv",
    },
    "heart_disease": {
        "dataset_path":   "./datasets_causales/heart_disease.csv",
        "fcm_model":      "./experimentos_contrafactuales/modelos/fcm_model_heart_disease.pkl",
        "immutable_vars": [0],
        "binary_vars":    [1, 5, 8],
        "discrete_vars":  [2, 6, 9, 11],
        "continuous_vars": [3, 4, 7, 10],
        "causal_check":   "heart_disease",
        "proce_orig": r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\heart\original-ns-2.csv",
        "proce_cf":   r"C:\Users\illoe\OneDrive\Documentos\ProyectosIMDEA\Proyectos\CounterfactualExperiments\ProCE\MultiObjective-SCM-CounterfactualExplanation\reports\result\heart\result-ns-2-size-512-seed-1.csv",
    },
}

# ── Restricciones causales ───────────────────────────────────────────────────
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

# ── Evaluacion causal con FCM ────────────────────────────────────────────────
def evaluate_causal_objectives(fcm, W, node_names, G, x_origs, x_cfs):
    influences = []
    coherences = []
    for x_orig, x_cf in zip(x_origs, x_cfs):
        try:
            inf_orig = precompute_original_influences(
                fcm, x_orig,
                precomputed_G=G,
                precomputed_W=W,
                precomputed_node_names=node_names,
            )
            f2 = float(objective_causal_influence(
                fcm, x_cf, inf_orig,
                precomputed_G=G,
                precomputed_W=W,
            ))
            f3 = float(objective_causal_coherence(
                fcm, x_orig, x_cf,
                precomputed_W=W,
                precomputed_node_names=node_names,
            ))
            influences.append(f2)
            coherences.append(f3)
        except Exception:
            influences.append(float("nan"))
            coherences.append(float("nan"))

    return {
        "causal_influence": round(float(np.nanmean(influences)), 6),
        "causal_coherence": round(float(np.nanmean(coherences)), 6),
    }

# ── Metricas escalares estandar ──────────────────────────────────────────────
def compute_metrics(x_origs, x_cfs, y_pred_cfs, X_full, y_full,
                    continuous_vars, causal_fn, categorical_vars=None):
    n = len(x_origs)
    pct_tcv = float(np.mean(y_pred_cfs == 1) * 100)
    pct_ccv = float(np.mean([causal_fn(x_origs[i], x_cfs[i])
                              for i in range(n)]) * 100)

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

def compute_hv_normalized(objs):
    if len(objs) == 0:
        return float("nan")
    objs = objs.copy().astype(float)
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

# ── Loaders ──────────────────────────────────────────────────────────────────
def load_fcm_results(ds, cfg, X_full, y_full, fcm, W, node_names, G):
    path = f"./results/{ds}/mcos_results.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    x_origs = np.array([list(map(float, r.split(","))) for r in df["x_orig"]])
    x_cfs   = np.array([list(map(float, r.split(","))) for r in df["x_mcos"]])
    y_pred  = (df["class_match"].values == 0).astype(int)

    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))
    metrics = compute_metrics(x_origs, x_cfs, y_pred, X_full, y_full,
                              cfg["continuous_vars"], CAUSAL_FN[cfg["causal_check"]],
                              categorical_vars=categorical_vars)
    metrics["causal_influence"] = round(float(df["causal_influence"].mean()), 6)
    metrics["causal_coherence"] = round(float(df["causal_coherence"].mean()), 6)

    hv = float("nan")
    pf_path = f"./results/{ds}/pareto_fronts.csv"
    if os.path.exists(pf_path):
        pf   = pd.read_csv(pf_path)
        objs = pf[["f2","f3"]].values.astype(float)
        hv   = compute_hv_normalized(objs)
    metrics["hv"] = round(hv, 6) if not np.isnan(hv) else "N/A"
    metrics["n"]  = len(df)
    return metrics

def load_dice_results(ds, cfg, X_full, y_full, fcm, W, node_names, G):
    path = f"./results/{ds}/dice_results.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    x_origs = np.array([list(map(float, r.split(","))) for r in df["x_orig"]])
    x_cfs   = np.array([list(map(float, r.split(","))) for r in df["x_cf"]])
    y_pred  = df["y_pred_cf"].values.astype(int)

    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))
    metrics = compute_metrics(x_origs, x_cfs, y_pred, X_full, y_full,
                              cfg["continuous_vars"], CAUSAL_FN[cfg["causal_check"]],
                              categorical_vars=categorical_vars)

    if "f_causal_inf" in df.columns and "f_causal_coh" in df.columns:
        metrics["causal_influence"] = round(float(df["f_causal_inf"].mean()), 6)
        metrics["causal_coherence"] = round(float(df["f_causal_coh"].mean()), 6)
    else:
        causal = evaluate_causal_objectives(fcm, W, node_names, G, x_origs, x_cfs)
        metrics["causal_influence"] = causal["causal_influence"]
        metrics["causal_coherence"] = causal["causal_coherence"]

    metrics["hv"] = "N/A"
    metrics["n"]  = len(df)
    return metrics

def load_proce_results(ds, cfg, X_full, y_full, rf_model, fcm, W, node_names, G):
    if cfg.get("proce_orig") is None or cfg.get("proce_cf") is None:
        return None
    if not os.path.exists(cfg["proce_orig"]) or not os.path.exists(cfg["proce_cf"]):
        return None
    df_orig = pd.read_csv(cfg["proce_orig"])
    df_cf   = pd.read_csv(cfg["proce_cf"])
    drop_c  = [c for c in ["y","Y","income","target"] if c in df_orig.columns]
    x_origs_raw = df_orig.drop(columns=drop_c).values.astype(float)
    drop_c  = [c for c in ["y","Y","income","target"] if c in df_cf.columns]
    x_cfs_raw   = df_cf.drop(columns=drop_c).values.astype(float)
    for i in range(x_cfs_raw.shape[0]):
        mask = np.isnan(x_cfs_raw[i])
        x_cfs_raw[i, mask] = x_origs_raw[i, mask]

    n_full = X_full.shape[1]
    orig_range = x_origs_raw.max(axis=0) - x_origs_raw.min(axis=0)
    if np.any(orig_range > 2.0):
        df_raw  = pd.read_csv(cfg["dataset_path"])
        X_raw   = df_raw[df_raw.columns[:-1]].astype(float).values
        raw_min = X_raw.min(axis=0)
        raw_rng = X_raw.max(axis=0) - raw_min
        raw_rng[raw_rng == 0] = 1.0
        nc      = min(x_origs_raw.shape[1], n_full)
        x_origs = np.clip((x_origs_raw[:, :nc] - raw_min[:nc]) / raw_rng[:nc], 0, 1)
        x_cfs   = np.clip((x_cfs_raw[:,   :nc] - raw_min[:nc]) / raw_rng[:nc], 0, 1)
    else:
        nc      = min(x_origs_raw.shape[1], n_full)
        x_origs = x_origs_raw[:, :nc]
        x_cfs   = x_cfs_raw[:,   :nc]
    if x_cfs.shape[1] < n_full:
        pad     = np.zeros((x_cfs.shape[0], n_full - x_cfs.shape[1]))
        x_origs = np.hstack([x_origs, pad])
        x_cfs   = np.hstack([x_cfs,   pad])

    y_pred    = rf_model.predict(x_cfs).astype(int)
    cont_vars = [v for v in cfg["continuous_vars"] if v < n_full]
    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))
    categorical_vars = [v for v in categorical_vars if v < n_full]

    metrics = compute_metrics(x_origs, x_cfs, y_pred, X_full, y_full,
                              cont_vars, CAUSAL_FN[cfg["causal_check"]],
                              categorical_vars=categorical_vars)

    causal = evaluate_causal_objectives(fcm, W, node_names, G, x_origs, x_cfs)
    metrics["causal_influence"] = causal["causal_influence"]
    metrics["causal_coherence"] = causal["causal_coherence"]
    metrics["hv"] = "N/A"
    metrics["n"]  = len(df_cf)
    return metrics

def load_moc_results(ds, cfg, X_full, y_full, fcm, W, node_names, G):
    path = f"./results/{ds}/moc_results.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    x_origs = np.array([list(map(float, r.split(","))) for r in df["x_orig"]])
    x_cfs   = np.array([list(map(float, r.split(","))) for r in df["x_cf"]])
    y_pred  = df["y_pred_cf"].values.astype(int)

    categorical_vars = sorted(
        set(cfg.get("binary_vars", [])) | set(cfg.get("discrete_vars", [])))
    metrics = compute_metrics(x_origs, x_cfs, y_pred, X_full, y_full,
                              cfg["continuous_vars"], CAUSAL_FN[cfg["causal_check"]],
                              categorical_vars=categorical_vars)

    causal = evaluate_causal_objectives(fcm, W, node_names, G, x_origs, x_cfs)
    metrics["causal_influence"] = causal["causal_influence"]
    metrics["causal_coherence"] = causal["causal_coherence"]

    hv = float("nan")
    pf_path = f"./results/{ds}/moc_pareto_fronts.csv"
    if os.path.exists(pf_path):
        pf   = pd.read_csv(pf_path)
        objs = pf[["o1","o2","o3","o4"]].values.astype(float)
        hv   = compute_hv_normalized(objs)
    metrics["hv"] = round(hv, 6) if not np.isnan(hv) else "N/A"
    metrics["n"]  = len(df)
    return metrics

# ── Runner principal ─────────────────────────────────────────────────────────
def run(datasets, save_csv=None):
    all_rows = []

    for ds in datasets:
        cfg = CONFIGS[ds]
        print(f"\n{'='*60}")
        print(f"Dataset: {ds}")
        print(f"{'='*60}")

        df_full   = pd.read_csv(cfg["dataset_path"])
        feat_cols = list(df_full.columns[:-1])
        label_col = df_full.columns[-1]
        X_full    = df_full[feat_cols].astype(float).values
        y_full    = df_full[label_col].astype(int).values

        X_tr, _, y_tr, _ = train_test_split(
            X_full, y_full, test_size=0.3, random_state=42, stratify=y_full)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_tr, y_tr)

        fcm = FuzzyCognitiveMap.load(cfg["fcm_model"])
        W, _, node_names = fcm.get_weight_matrix()
        G = build_fcm_graph(W, node_names)

        for method, loader in [
            ("FCM",   lambda: load_fcm_results(ds, cfg, X_full, y_full, fcm, W, node_names, G)),
            ("DiCE",  lambda: load_dice_results(ds, cfg, X_full, y_full, fcm, W, node_names, G)),
            ("ProCE", lambda: load_proce_results(ds, cfg, X_full, y_full, rf, fcm, W, node_names, G)),
            ("MOC",   lambda: load_moc_results(ds, cfg, X_full, y_full, fcm, W, node_names, G)),
        ]:
            m = loader()
            if m is None:
                print(f"  {method}: sin resultados disponibles")
                continue
            print(f"  {method} (n={m['n']}): "
                  f"%Tcv={m['pct_tcv']}  %Ccv={m['pct_ccv']}  "
                  f"Cat.Prox={m['cat_prox']}  "
                  f"ContProx={m['cont_prox']}  "
                  f"CausInf={m['causal_influence']}  "
                  f"CausCoh={m['causal_coherence']}  "
                  f"HV={m['hv']}")
            all_rows.append({
                "Dataset":           ds,
                "Method":            method,
                "N":                 m["n"],
                "%Tcv":              m["pct_tcv"],
                "%Ccv":              m["pct_ccv"],
                "Cat.Prox":          m["cat_prox"],
                "Cont.Prox":         m["cont_prox"],
                "Feasibility":       m["feasibility"],
                "Plausibility":      m["plausibility"],
                "Causal.Influence":  m["causal_influence"],
                "Causal.Coherence":  m["causal_coherence"],
                "HV":                m["hv"],
            })

    if not all_rows:
        print("\nNo hay resultados.")
        return

    table = pd.DataFrame(all_rows)

    print("\n\n" + "="*110)
    print("  TABLA COMPARATIVA FINAL")
    print("="*110)
    cols = ["%Tcv", "%Ccv", "Cat.Prox", "Cont.Prox", "Feasibility",
            "Plausibility", "Causal.Influence", "Causal.Coherence", "HV"]
    header = f"{'Dataset':<16} {'Method':<8}" + "".join(f"{c:>18}" for c in cols)
    print(header)
    print("-"*110)
    prev_ds = None
    for _, row in table.iterrows():
        if row["Dataset"] != prev_ds and prev_ds is not None:
            print()
        prev_ds = row["Dataset"]
        vals = ""
        for c in cols:
            v = row[c]
            vals += f"{float(v):>18.4f}" if isinstance(v, float) else f"{str(v):>18}"
        print(f"{row['Dataset']:<16} {row['Method']:<8}{vals}")
    print("="*110)

    if save_csv:
        os.makedirs(os.path.dirname(save_csv) if os.path.dirname(save_csv) else ".", exist_ok=True)
        table.to_csv(save_csv, index=False)
        print(f"\nTabla guardada en: {save_csv}")

# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        choices=list(CONFIGS.keys()),
                        default=list(CONFIGS.keys()))
    parser.add_argument("--save_csv", type=str,
                        default="./results/comparison_table.csv")
    args = parser.parse_args()
    run(args.datasets, save_csv=args.save_csv)
