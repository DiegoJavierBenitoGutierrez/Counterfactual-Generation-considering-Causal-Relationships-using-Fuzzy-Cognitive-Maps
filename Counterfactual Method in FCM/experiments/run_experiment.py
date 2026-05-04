"""
run_experiment.py
-----------------
Runs the causal counterfactual experiment for a given dataset and saves:
  results/{dataset}/mcos_results.csv    — one row per MCOS solution
  results/{dataset}/pareto_fronts.csv   — one row per Pareto solution
  results/{dataset}/dataset_norm.csv    — normalized dataset (for evaluate_metrics.py)

Usage:
    python experiments/run_experiment.py --dataset simple_bn     [--num_instances 5] [--seed 42]
    python experiments/run_experiment.py --dataset income        [--num_instances 5] [--seed 42]
    python experiments/run_experiment.py --dataset german_credit [--num_instances 5] [--seed 42]
    python experiments/run_experiment.py --dataset heart_disease [--num_instances 5] [--seed 42]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from itertools import combinations
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# Allow running from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fcm.FuzzyCognitiveMap import FuzzyCognitiveMap
from fcm.explainability.Counterfactual.counterfactual import (
    build_fcm_graph,
    precompute_original_influences,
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
        "pop_size":       50,
        "n_gen":          100,
    },
    "income": {
        "model_path":     "./modelos/fcm_model_simple_income.pkl",
        "dataset_path":   "./datasets_causales/income.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [0, 1, 3, 4, 5, 6, 7],
        "pop_size":       30,
        "n_gen":          30,
    },
    "german_credit": {
        "model_path":     "./experimentos_contrafactuales/modelos/fcm_model_german_credit.pkl",
        "dataset_path":   "./datasets_causales/german_credit.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [1, 2, 3, 4, 5, 8],
        "pop_size":       100,
        "n_gen":          10,
    },
    "heart_disease": {
        "model_path":     "./experimentos_contrafactuales/modelos/fcm_model_heart_disease.pkl",
        "dataset_path":   "./datasets_causales/heart_disease.csv",
        "immutable_vars": [],
        "binary_vars":    [],
        "discrete_vars":  [1, 2, 5, 6, 8, 10, 11, 12],
        "pop_size":       50,
        "n_gen":          100,
    },
}


# ============================================================
# Helpers 
# ============================================================
def find_mcos(x_new, sol, predict_fn, target_class):
    """Return (mcos_indices, x_mcos_array) or (None, None)."""
    changed_vars = np.where(np.abs(sol - x_new) > 1e-4)[0]
    if len(changed_vars) == 0:
        return None, None

    deltas = np.abs(sol - x_new)
    ordered_vars = changed_vars[np.argsort(-deltas[changed_vars])]

    for r in range(1, len(ordered_vars) + 1):
        for combo in combinations(ordered_vars, r):
            x_test = np.array(x_new, copy=True)
            for idx in combo:
                x_test[idx] = sol[idx]
            if predict_fn(x_test) == target_class:
                mcos = list(combo)
                x_mcos = np.array(x_new, copy=True)
                for idx in mcos:
                    x_mcos[idx] = sol[idx]
                return mcos, x_mcos
    return None, None


def arr_to_str(arr):
    """Encode a 1-D array as a comma-separated string."""
    return ",".join(f"{v:.6f}" for v in arr)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run FCM causal counterfactual experiment")
    parser.add_argument("--dataset",
                        choices=["simple_bn", "income", "german_credit", "heart_disease"],
                        required=True, help="Dataset to use")
    parser.add_argument("--num_instances", type=int, default=5,
                        help="Number of instances to explain")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--source_class", type=str, default=None,
                        help="FCM output node of the instances to explain (e.g. Y0). "
                             "If omitted, defaults to the first output node.")
    parser.add_argument("--target_class", type=str, default=None,
                        help="FCM output node to flip towards (e.g. Y1). "
                             "If omitted, defaults to the output node that is not source_class.")
    args = parser.parse_args()

    cfg     = DATASET_CONFIGS[args.dataset]
    out_dir = os.path.join("results", args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    np.random.seed(args.seed)

    # ----------------------------------------------------------
    # Load and normalize dataset
    # ----------------------------------------------------------
    df = pd.read_csv(cfg["dataset_path"])
    X  = df.iloc[:, :-1].astype(float).values
    y  = df.iloc[:, -1].astype(int).values

    X_min  = X.min(axis=0)
    X_max  = X.max(axis=0)
    X_norm = (X - X_min) / np.where(X_max - X_min != 0, X_max - X_min, 1)

    # Save normalized dataset for evaluate_metrics.py
    feat_cols = [f"f{i}" for i in range(X_norm.shape[1])]
    df_norm   = pd.DataFrame(X_norm, columns=feat_cols)
    df_norm["label"] = y
    df_norm.to_csv(os.path.join(out_dir, "dataset_norm.csv"), index=False)
    print(f"Saved dataset_norm.csv  ({len(df_norm)} rows, {X_norm.shape[1]} features)")

    # ----------------------------------------------------------
    # Load FCM model
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # Resolve source_class / target_class from CLI or defaults
    # ----------------------------------------------------------
    if args.source_class is not None:
        if args.source_class not in output_nodes:
            print(f"Error: --source_class '{args.source_class}' is not an output node. "
                  f"Available: {output_nodes}")
            sys.exit(1)
        source_class = args.source_class
    else:
        source_class = output_nodes[0]   # default: first output node

    if args.target_class is not None:
        if args.target_class not in output_nodes:
            print(f"Error: --target_class '{args.target_class}' is not an output node. "
                  f"Available: {output_nodes}")
            sys.exit(1)
        if args.target_class == source_class:
            print(f"Error: --target_class and --source_class must differ.")
            sys.exit(1)
        fixed_target_class = args.target_class
    else:
        # Default: the one output node that is not source_class (works for binary classifiers)
        others = [n for n in output_nodes if n != source_class]
        fixed_target_class = others[0] if len(others) == 1 else None

    source_label = int(source_class.replace("Y", ""))
    print(f"Source class : {source_class}  (label={source_label})")
    print(f"Target class : {fixed_target_class if fixed_target_class else 'per-instance (auto)'}")

    # ----------------------------------------------------------
    # Select correctly classified instances of source_class
    # ----------------------------------------------------------
    correct_indices = [
        idx for idx in np.where(y == source_label)[0]
        if predict_fcm(X_norm[idx]) == source_class
    ]
    if not correct_indices:
        print(f"No instances with label={source_label} predicted as {source_class}. Exiting.")
        return

    chosen = np.random.choice(
        correct_indices,
        size=min(args.num_instances, len(correct_indices)),
        replace=False,
    )
    print(f"Selected {len(chosen)} instance(s) from {len(correct_indices)} candidates.\n")

    # ----------------------------------------------------------
    # Precompute FCM graph structures (shared across all instances)
    # ----------------------------------------------------------
    W_fcm, _, node_names_fcm = fcm.get_weight_matrix()
    G_fcm                    = build_fcm_graph(W_fcm, node_names_fcm)

    mcos_rows   = []
    pareto_rows = []

    for idx in chosen:
        x_new  = X_norm[idx]
        y_pred = predict_fcm(x_new)

        # Use fixed target if provided, otherwise pick the only other output node
        if fixed_target_class is not None:
            target_class = fixed_target_class
        else:
            target_class = [c for c in output_nodes if c != y_pred][0]

        print(f"--- Instance idx={idx} | pred={y_pred} | target={target_class} ---")

        # Precompute causal influences for original instance (reused for all MCOS)
        influences_orig = precompute_original_influences(
            fcm, x_new,
            precomputed_G=G_fcm,
            precomputed_W=W_fcm,
            precomputed_node_names=node_names_fcm,
        )

        # ----------------------------------------------------------
        # Generate counterfactuals (causal mode: 3 objectives)
        # ----------------------------------------------------------
        sols, objs = fcm.explanation(
            instance=x_new,
            counterfactual=None,
            method="counterfactual_causal",
            immutable_vars=cfg["immutable_vars"],
            binary_vars=cfg["binary_vars"],
            discrete_vars=cfg["discrete_vars"],
            min_vals=X_min,
            max_vals=X_max,
            pop_size=cfg["pop_size"],
            n_gen=cfg["n_gen"],
            target_class=target_class,
        )

        if len(sols) == 0:
            print("  No solutions found, skipping.\n")
            continue

        sols = np.array(sols)
        objs = np.array(objs)

        # DEBUG temporal
        print(f"  [DEBUG] sols.shape={sols.shape}  objs.shape={objs.shape}")

        print(f"[DEBUG] ANTES - objs únicos: {len(np.unique(objs, axis=0, equal_nan=False))} de {len(objs)}")
        print(f"[DEBUG] ANTES - primeros 5 objs:\n{objs[:5]}")

        nds = NonDominatedSorting().do(objs, only_non_dominated_front=True)
        pareto_solutions = sols[nds]
        pareto_objs = objs[nds]

        print(f"[DEBUG] DESPUÉS - soluciones no dominadas: {len(pareto_solutions)}")
        print(f"[DEBUG] DESPUÉS - objs no dominados:\n{pareto_objs}")

        print(f"  Pareto front: {len(pareto_solutions)} solution(s)")

        # Save each Pareto solution
        for sol_idx, (sol, obj_vals) in enumerate(zip(pareto_solutions, pareto_objs)):
            row = {
                "instance_idx": int(idx),
                "solution_idx": sol_idx,
                "x_solution":   arr_to_str(sol),
            }
            for fi, fv in enumerate(obj_vals):
                row[f"f{fi + 1}"] = float(fv)
            pareto_rows.append(row)

        # ----------------------------------------------------------
        # Find MCOS for each Pareto solution and evaluate
        # ----------------------------------------------------------
        for sol in pareto_solutions:
            mcos, x_mcos = find_mcos(x_new, sol, predict_fcm, target_class)
            if mcos is None:
                continue

            obj_vals = fcm.evaluate_mcos(
                original_instance=x_new,
                cf_solution=sol,
                mcos=mcos,
                target_class=target_class,
                verbose=False,
                influences_orig=influences_orig,
            )

            mcos_rows.append({
                "instance_idx":     int(idx),
                "x_orig":           arr_to_str(x_new),
                "x_mcos":           arr_to_str(x_mcos),
                "mcos_vars":        ",".join(str(v) for v in mcos),
                "target_class":     target_class,
                "class_match":      obj_vals.get("class_match",      np.nan),
                "similarity":       obj_vals.get("similarity",       np.nan),
                "sparsity":         obj_vals.get("sparsity",         np.nan),
                "causal_coherence": obj_vals.get("causal_coherence", np.nan),
                "causal_influence": obj_vals.get("causal_influence", np.nan),
            })
            print(f"  MCOS vars={mcos} | "
                  f"class_match={obj_vals.get('class_match', float('nan')):.4f} | "
                  f"sparsity={obj_vals.get('sparsity', float('nan')):.4f}")

        print()

    # ----------------------------------------------------------
    # Write CSVs
    # ----------------------------------------------------------
    if mcos_rows:
        path = os.path.join(out_dir, "mcos_results.csv")
        pd.DataFrame(mcos_rows).to_csv(path, index=False)
        print(f"Saved mcos_results.csv  ({len(mcos_rows)} rows)")
    else:
        print("No MCOS found for any instance.")

    if pareto_rows:
        path = os.path.join(out_dir, "pareto_fronts.csv")
        pd.DataFrame(pareto_rows).to_csv(path, index=False)
        print(f"Saved pareto_fronts.csv ({len(pareto_rows)} rows)")
    else:
        print("No Pareto solutions to save.")


if __name__ == "__main__":
    main()
