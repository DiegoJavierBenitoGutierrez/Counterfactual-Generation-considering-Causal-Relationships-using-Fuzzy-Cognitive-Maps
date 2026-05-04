"""
run_dice_experiment.py
----------------------
Generates DiCE counterfactuals for each dataset and evaluates them using
the same metrics as evaluate_metrics.py:
  %Tcv, %Ccv, Categorical Proximity, Continuous Proximity,
  Feasibility (mean kNN dist), Plausibility (mean LOF), HV (mean over instances).

Pipeline per dataset:
  1. Load normalized CSV from datasets_causales/
  2. Train/test split  (test_size=0.3, random_state=42, stratify=y)
  3. Train a Random Forest classifier on the train split
  4. Generate DiCE counterfactuals for test instances predicted as Y0 → Y1
  5. Evaluate CFs with the 3 causal FCM objectives
     (class_match, causal_influence, causal_coherence) and compute HV per instance
  6. Evaluate the remaining five scalar metrics
  7. Save per-CF rows to results/{dataset}/dice_results.csv
  8. Print a comparative table across all processed datasets

Usage:
    python experiments/run_dice_experiment.py                   # all datasets
    python experiments/run_dice_experiment.py --dataset income  # single dataset
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from pymoo.indicators.hv import HV

import dice_ml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fcm.FuzzyCognitiveMap import FuzzyCognitiveMap
from fcm.explainability.Counterfactual.counterfactual import (
    build_fcm_graph,
    precompute_original_influences,
    objective_class_match,
    objective_causal_influence,
    objective_causal_coherence,
)

# ============================================================
# Per-dataset configuration
# ============================================================
DATASET_CONFIGS = {
    "simple_bn": {
        "model_path":     "./modelos/simple_bn_model.pkl",
        "dataset_path":   "./datasets_causales/simple_bn.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [],
        "causal_check":   "simple_bn",
    },
    "income": {
        "model_path":     "./modelos/fcm_model_simple_income.pkl",
        "dataset_path":   "./datasets_causales/income.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [0, 1, 3, 4, 5, 6, 7],
        "causal_check":   "income",
    },
    "german_credit": {
        "model_path":     "./experimentos_contrafactuales/modelos/fcm_model_german_credit.pkl",
        "dataset_path":   "./datasets_causales/german_credit.csv",
        "immutable_vars": [0],
        "binary_vars":    [1],
        "discrete_vars":  [2, 3, 4, 5, 8],
        "causal_check":   "german_credit",
    },
    "heart_disease": {
        "model_path":     "./experimentos_contrafactuales/modelos/fcm_model_heart_disease.pkl",
        "dataset_path":   "./datasets_causales/heart_disease.csv",
        "immutable_vars": [0],
        "binary_vars":    [1, 5, 8],
        "discrete_vars":  [2, 6, 9, 11],
        "causal_check":   "heart_disease",
    },
}

LOF_K     = 5
KNN_K     = 5
TOTAL_CFS = 10   # DiCE CFs to request per instance


# ============================================================
# Causal constraint checks  (identical to evaluate_metrics.py)
# ============================================================
def check_causal_simple_bn(x_orig, x_cf, tol=1e-4):
    d1 = x_cf[0] - x_orig[0]
    d2 = x_cf[1] - x_orig[1]
    d3 = x_cf[2] - x_orig[2]
    if abs(d3) < tol:
        return True
    same_as_d1 = (abs(d1) < tol) or (np.sign(d1) == np.sign(d3))
    same_as_d2 = (abs(d2) < tol) or (np.sign(d2) == np.sign(d3))
    return same_as_d1 and same_as_d2


def check_causal_income(x_orig, x_cf, tol=1e-4):
    d_age = x_cf[0] - x_orig[0]
    d_edu = x_cf[3] - x_orig[3]
    if d_age < -tol:
        return False
    if d_age > tol and d_edu < -tol:
        return False
    return True


def check_causal_german_credit(x_orig, x_cf, tol=1e-4):
    return x_cf[0] >= x_orig[0] - tol


def check_causal_heart_disease(x_orig, x_cf, tol=1e-4):
    return x_cf[0] >= x_orig[0] - tol


CAUSAL_CHECKS = {
    "simple_bn":     check_causal_simple_bn,
    "income":        check_causal_income,
    "german_credit": check_causal_german_credit,
    "heart_disease": check_causal_heart_disease,
}


# ============================================================
# FCM objective evaluation helpers
# ============================================================
def precompute_fcm_for_instance(fcm, x_orig, W_fcm, node_names_fcm, G_fcm):
    """
    Runs FCM inference on x_orig and returns (A_orig, influences_orig).
    A_orig uses the mean of the full activation trajectory (node.history),
    consistent with the change in objective_causal_coherence.
    """
    input_nodes = [n for n in fcm.nodes if not n.startswith("Y")]
    for n in fcm.nodes:
        fcm.nodes[n].activation = 0.0
        fcm.nodes[n].history    = []
    for i, nm in enumerate(input_nodes):
        fcm.nodes[nm].activation = float(x_orig[i])
    fcm.run_inference()
    A_orig = np.array([
        np.mean(fcm.nodes[nm].history) if fcm.nodes[nm].history else fcm.nodes[nm].activation
        for nm in node_names_fcm
    ], dtype=float)

    influences_orig = precompute_original_influences(
        fcm, x_orig,
        precomputed_G=G_fcm,
        precomputed_W=W_fcm,
        precomputed_node_names=node_names_fcm,
    )
    return A_orig, influences_orig


def evaluate_fcm_objectives(fcm, x_orig, x_cf, A_orig, influences_orig,
                             W_fcm, node_names_fcm, G_fcm, target_class="Y1"):
    """
    Returns (f_class_match, f_causal_influence, f_causal_coherence) for x_cf.
    """
    f1 = objective_class_match(fcm, x_cf, target_class)
    f2 = objective_causal_influence(
        fcm, x_cf, influences_orig,
        precomputed_G=G_fcm,
        precomputed_W=W_fcm,
    )
    f3 = objective_causal_coherence(
        fcm, x_orig, x_cf,
        precomputed_A_orig=A_orig,
        precomputed_W=W_fcm,
        precomputed_node_names=node_names_fcm,
    )
    return float(f1), float(f2), float(f3)


def compute_hv_for_instance(obj_matrix):
    """
    Computes HV for one instance's set of CFs.
    obj_matrix : (k, n_obj) — any number of objectives.
    Reference point: max per objective * 1.1, minimum 0.1 per dimension,
    identical to evaluate_metrics.py.
    """
    if obj_matrix.shape[0] == 0:
        return float("nan")
    ref = np.maximum(obj_matrix.max(axis=0) * 1.1, np.full(obj_matrix.shape[1], 0.1))
    return float(HV(ref_point=ref)(obj_matrix))


def evaluate_dice_objectives(x_orig, x_cfs_instance, y_pred_cfs_instance, tol=1e-3):
    """
    Computes the 4 DiCE-internal objectives for each CF of one instance.

    f1 — validity   : 0 if RF predicts class 1, 1 otherwise
    f2 — proximity  : mean L1 distance to the original
    f3 — sparsity   : fraction of features changed (|diff| > tol)
    f4 — diversity  : mean L1 distance to the other CFs of the same instance
                      (0 when there is only one CF)

    Returns
    -------
    obj_matrix : (k, 4) float array, one row per CF.
    """
    k = len(x_cfs_instance)
    n = len(x_orig)
    obj_matrix = np.zeros((k, 4), dtype=float)

    for i, (x_cf, y_pred) in enumerate(zip(x_cfs_instance, y_pred_cfs_instance)):
        # f1: validity
        obj_matrix[i, 0] = 0.0 if y_pred == 1 else 1.0

        # f2: proximity
        obj_matrix[i, 1] = float(np.mean(np.abs(x_cf - x_orig)))

        # f3: sparsity
        obj_matrix[i, 2] = float(np.sum(np.abs(x_cf - x_orig) > tol) / n)

        # f4: diversity — mean L1 to other CFs (0 if no other CF exists)
        if k > 1:
            others = np.array([x_cfs_instance[j] for j in range(k) if j != i])
            obj_matrix[i, 3] = float(np.mean(np.abs(others - x_cf)))
        else:
            obj_matrix[i, 3] = 0.0

    return obj_matrix


# ============================================================
# Scalar metric helpers
# ============================================================
def compute_scalar_metrics(x_origs, x_cfs, y_pred_cfs, X_full, y_full,
                            categorical_vars, continuous_vars, causal_fn):
    """
    Computes %Tcv, %Ccv, Cat.Prox, Cont.Prox, Feasibility, Plausibility.
    LOF/kNN are fitted on the full dataset (X_full, y_full), consistent
    with evaluate_metrics.py.
    """
    n = len(x_origs)

    pct_tcv = float(np.mean(y_pred_cfs == 1) * 100.0)

    ccv_ok  = [causal_fn(x_origs[i], x_cfs[i]) for i in range(n)]
    pct_ccv = float(np.mean(ccv_ok) * 100.0)

    if categorical_vars:
        cat_proximity = float(np.mean(
            np.isclose(x_origs[:, categorical_vars], x_cfs[:, categorical_vars], atol=1e-4)
        ))
    else:
        cat_proximity = None

    if continuous_vars:
        cont_proximity = float(
            1.0 - np.mean(np.abs(x_origs[:, continuous_vars] - x_cfs[:, continuous_vars]))
        )
    else:
        cont_proximity = None

    X_target = X_full[y_full == 1]
    if len(X_target) >= KNN_K:
        nn = NearestNeighbors(n_neighbors=KNN_K, metric="euclidean")
        nn.fit(X_target)
        dists, _ = nn.kneighbors(x_cfs)
        feasibility_scores = dists.mean(axis=1)
    else:
        feasibility_scores = np.full(n, np.nan)
    mean_feasibility = float(np.nanmean(feasibility_scores))

    lof = LocalOutlierFactor(n_neighbors=LOF_K, novelty=True)
    lof.fit(X_full)
    plausibility_scores = -lof.score_samples(x_cfs)
    mean_plausibility   = float(np.mean(plausibility_scores))

    return {
        "pct_tcv":             pct_tcv,
        "pct_ccv":             pct_ccv,
        "cat_proximity":       cat_proximity,
        "cont_proximity":      cont_proximity,
        "feasibility":         mean_feasibility,
        "plausibility":        mean_plausibility,
        "feasibility_scores":  feasibility_scores,
        "plausibility_scores": plausibility_scores,
        "ccv_ok":              ccv_ok,
    }


# ============================================================
# Single-dataset runner
# ============================================================
def run_dataset(dataset_name, num_instances, seed):
    cfg = DATASET_CONFIGS[dataset_name]
    out_dir = os.path.join("results", dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 60}")

    # ----------------------------------------------------------
    # Load data
    # ----------------------------------------------------------
    df = pd.read_csv(cfg["dataset_path"])
    feat_cols = list(df.columns[:-1])
    label_col = df.columns[-1]
    X = df[feat_cols].astype(float).values
    y = df[label_col].astype(int).values

    # ----------------------------------------------------------
    # Derive feature-type lists
    # ----------------------------------------------------------
    n_features       = X.shape[1]
    all_idx          = list(range(n_features))
    categorical_vars = sorted(set(cfg["binary_vars"]) | set(cfg["discrete_vars"]))
    continuous_vars  = [i for i in all_idx if i not in categorical_vars]

    continuous_names = [feat_cols[i] for i in continuous_vars]
    immutable_names  = [feat_cols[i] for i in cfg["immutable_vars"]]
    features_to_vary = [f for f in feat_cols if f not in immutable_names]

    causal_fn = CAUSAL_CHECKS[cfg["causal_check"]]

    # ----------------------------------------------------------
    # Train / test split
    # ----------------------------------------------------------
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)),
        test_size=0.3, random_state=seed, stratify=y,
    )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ----------------------------------------------------------
    # Train Random Forest
    # ----------------------------------------------------------
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    print(f"RF Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"RF Precision: {precision_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"RF Recall:    {recall_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"RF F1:        {f1_score(y_test, y_pred, average='weighted'):.4f}")

    # ----------------------------------------------------------
    # Load FCM model (used to evaluate causal objectives on DiCE CFs)
    # ----------------------------------------------------------
    fcm                      = FuzzyCognitiveMap.load(cfg["model_path"])
    W_fcm, _, node_names_fcm = fcm.get_weight_matrix()
    G_fcm                    = build_fcm_graph(W_fcm, node_names_fcm)

    # ----------------------------------------------------------
    # Select test instances predicted as Y0 (label=0)
    # ----------------------------------------------------------
    y_pred_test = rf.predict(X_test)
    y0_mask     = y_pred_test == 0
    X_y0        = X_test[y0_mask]
    idx_y0      = idx_test[y0_mask]

    if len(X_y0) == 0:
        print("No test instances predicted as Y0. Skipping.")
        return None

    np.random.seed(seed)
    chosen = np.random.choice(
        len(X_y0),
        size=min(num_instances, len(X_y0)),
        replace=False,
    )
    X_query   = X_y0[chosen]
    idx_query = idx_y0[chosen]
    print(f"Querying {len(X_query)} instance(s) (Y0 → Y1)\n")

    # ----------------------------------------------------------
    # Build DiCE objects
    # ----------------------------------------------------------
    df_train_dice            = pd.DataFrame(X_train, columns=feat_cols)
    df_train_dice[label_col] = y_train

    dice_data  = dice_ml.Data(
        dataframe=df_train_dice,
        continuous_features=continuous_names,
        outcome_name=label_col,
    )
    dice_model = dice_ml.Model(model=rf, backend="sklearn")
    explainer  = dice_ml.Dice(dice_data, dice_model, method="genetic")

    # ----------------------------------------------------------
    # Generate CFs, evaluate FCM objectives, collect rows
    # ----------------------------------------------------------
    rows             = []
    x_origs_list     = []
    x_cfs_list       = []
    y_pred_cfs_list  = []
    hv_fcm_values    = []   # HV over 3 FCM objectives, one value per instance
    hv_dice_values   = []   # HV over 4 DiCE objectives, one value per instance

    for x_q, orig_idx in zip(X_query, idx_query):
        df_query = pd.DataFrame([x_q], columns=feat_cols)
        try:
            cf_result = explainer.generate_counterfactuals(
                df_query,
                total_CFs=TOTAL_CFS,
                desired_class=1,
                features_to_vary=features_to_vary,
            )
            cf_df = cf_result.cf_examples_list[0].final_cfs_df
        except Exception as exc:
            print(f"  Instance {orig_idx}: DiCE failed ({exc}), skipping.")
            continue

        if cf_df is None or len(cf_df) == 0:
            print(f"  Instance {orig_idx}: no CF generated, skipping.")
            continue

        # Precompute FCM quantities for this original instance (shared across all its CFs)
        A_orig, influences_orig = precompute_fcm_for_instance(
            fcm, x_q, W_fcm, node_names_fcm, G_fcm
        )

        # Collect per-instance arrays needed for DiCE HV
        instance_x_cfs    = []
        instance_y_preds  = []
        instance_fcm_objs = []   # (f_class_match, f_causal_inf, f_causal_coh)

        for _, cf_row in cf_df.iterrows():
            x_cf      = cf_row[feat_cols].values.astype(float)
            y_cf_pred = int(rf.predict([x_cf])[0])

            f1, f2, f3 = evaluate_fcm_objectives(
                fcm, x_q, x_cf, A_orig, influences_orig,
                W_fcm, node_names_fcm, G_fcm, target_class="Y1",
            )

            x_origs_list.append(x_q)
            x_cfs_list.append(x_cf)
            y_pred_cfs_list.append(y_cf_pred)

            instance_x_cfs.append(x_cf)
            instance_y_preds.append(y_cf_pred)
            instance_fcm_objs.append((f1, f2, f3))

            rows.append({
                "instance_idx":  int(orig_idx),
                "x_orig":        ",".join(f"{v:.6f}" for v in x_q),
                "x_cf":          ",".join(f"{v:.6f}" for v in x_cf),
                "y_pred_cf":     y_cf_pred,
                "f_class_match": f1,
                "f_causal_inf":  f2,
                "f_causal_coh":  f3,
            })

        n_gen = len(instance_fcm_objs)
        print(f"  Instance {orig_idx}: {n_gen} CF(s) generated")

        # HV (FCM objectives: class_match, causal_influence, causal_coherence)
        fcm_obj_matrix = np.array(instance_fcm_objs, dtype=float)
        hv_fcm         = compute_hv_for_instance(fcm_obj_matrix)
        hv_fcm_values.append(hv_fcm)
        print(f"  Instance {orig_idx}: HV_FCM = {hv_fcm:.6f}")

        # HV (DiCE objectives: validity, proximity, sparsity, diversity)
        dice_obj_matrix = evaluate_dice_objectives(x_q, instance_x_cfs, instance_y_preds)
        hv_dice         = compute_hv_for_instance(dice_obj_matrix)
        hv_dice_values.append(hv_dice)
        print(f"  Instance {orig_idx}: HV_DiCE = {hv_dice:.6f}")

    if not rows:
        print("No CFs generated for any instance.")
        return None

    x_origs    = np.array(x_origs_list)
    x_cfs      = np.array(x_cfs_list)
    y_pred_cfs = np.array(y_pred_cfs_list)
    mean_hv_fcm  = float(np.nanmean(hv_fcm_values))  if hv_fcm_values  else float("nan")
    mean_hv_dice = float(np.nanmean(hv_dice_values)) if hv_dice_values else float("nan")

    # ----------------------------------------------------------
    # Scalar metrics  (LOF/kNN fitted on full dataset X)
    # ----------------------------------------------------------
    metrics = compute_scalar_metrics(
        x_origs, x_cfs, y_pred_cfs,
        X_full=X, y_full=y,
        categorical_vars=categorical_vars,
        continuous_vars=continuous_vars,
        causal_fn=causal_fn,
    )

    # ----------------------------------------------------------
    # Enrich rows with per-CF scores and save CSV
    # ----------------------------------------------------------
    for i, row in enumerate(rows):
        row["causal_ok"]    = bool(metrics["ccv_ok"][i])
        row["feasibility"]  = float(metrics["feasibility_scores"][i])
        row["plausibility"] = float(metrics["plausibility_scores"][i])

    out_path = os.path.join(out_dir, "dice_results.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved {len(rows)} rows → {out_path}")

    # ----------------------------------------------------------
    # Print metric table
    # ----------------------------------------------------------
    def fmt(v, pct=False, prec=4):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v:.2f}%" if pct else f"{v:.{prec}f}"

    print()
    print("=" * 55)
    print(f"{'METRIC':<32} {'VALUE':>12}")
    print("=" * 55)
    print(f"{'%Tcv (target class validity)':<32} {fmt(metrics['pct_tcv'],   pct=True):>12}")
    print(f"{'%Ccv (causal constraints OK)':<32} {fmt(metrics['pct_ccv'],   pct=True):>12}")
    print(f"{'Categorical Proximity':<32} {fmt(metrics['cat_proximity']):>12}")
    print(f"{'Continuous Proximity':<32} {fmt(metrics['cont_proximity']):>12}")
    print(f"{'Feasibility (mean kNN dist)':<32} {fmt(metrics['feasibility']):>12}")
    print(f"{'Plausibility (mean LOF)':<32} {fmt(metrics['plausibility']):>12}")
    print(f"{'HV-FCM (class+inf+coh)':<32} {fmt(mean_hv_fcm):>12}")
    print(f"{'HV-DiCE (val+prox+spar+div)':<32} {fmt(mean_hv_dice):>12}")
    print("=" * 55)

    return {
        "dataset":        dataset_name,
        "n_cfs":          len(rows),
        "pct_tcv":        metrics["pct_tcv"],
        "pct_ccv":        metrics["pct_ccv"],
        "cat_proximity":  metrics["cat_proximity"],
        "cont_proximity": metrics["cont_proximity"],
        "feasibility":    metrics["feasibility"],
        "plausibility":   metrics["plausibility"],
        "mean_hv_fcm":    mean_hv_fcm,
        "mean_hv_dice":   mean_hv_dice,
    }


# ============================================================
# Comparative table
# ============================================================
def print_comparative_table(results):
    datasets = [r["dataset"] for r in results]
    col_w    = max(len(d) for d in datasets) + 2

    def fmt(v, pct=False):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v:.2f}%" if pct else f"{v:.4f}"

    metrics_spec = [
        ("%Tcv",         "pct_tcv",        True),
        ("%Ccv",         "pct_ccv",        True),
        ("Cat.Prox",     "cat_proximity",  False),
        ("Cont.Prox",    "cont_proximity", False),
        ("Feasibility",  "feasibility",    False),
        ("Plausibility", "plausibility",   False),
        ("HV-FCM",       "mean_hv_fcm",    False),
        ("HV-DiCE",      "mean_hv_dice",   False),
    ]
    header_parts = [f"{'Metric':<14}"] + [f"{d:>{col_w}}" for d in datasets]
    sep = "=" * (14 + (col_w + 2) * len(datasets))
    print(f"\n{sep}")
    print(" COMPARATIVE TABLE (DiCE)")
    print(sep)
    print("  ".join(header_parts))
    print("-" * (14 + (col_w + 2) * len(datasets)))
    for label, key, pct in metrics_spec:
        row_parts = [f"{label:<14}"] + [f"{fmt(r[key], pct=pct):>{col_w}}" for r in results]
        print("  ".join(row_parts))
    print(sep)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run DiCE counterfactual experiment")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CONFIGS.keys()),
        default=None,
        help="Dataset to process (omit to run all)",
    )
    parser.add_argument("--num_instances", type=int, default=5,
                        help="Max number of Y0 test instances to explain")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else list(DATASET_CONFIGS.keys())

    all_results = []
    for ds in datasets:
        result = run_dataset(ds, args.num_instances, args.seed)
        if result is not None:
            all_results.append(result)

    if len(all_results) > 1:
        print_comparative_table(all_results)


if __name__ == "__main__":
    main()
