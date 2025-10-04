"""
Hope City Mission: LP/MIP allocation model using SCIP (PySCIPOpt).

Objective:
-----------
Maximise total distributed nutritional points:
    Maximise SUM c SUM i (P_i * X_i,c * N_c)

Subject to:
    - Stock:      SUM c N_c * X_i,c <= S_i
    - Max items:  X_i,c <= M_{i,c}
    - Must-have:  X_i,c>= 1 if required
    - Thresholds: enforce upper limits per supercategory or total

Inputs:
--------
- Inventory JSON:  Pantry/Cold -> Subcategory meta info
- Client counts:   S, A, B
- Thresholds:      per total or per supercategory

Output:
--------
- Allocation per client type
- Points distribution & shortfalls
- Stock usage and remaining inventory

Usage:
-------
python3 hcm_allocation_scip.py \
    --inventory inventory.json \
    --clients S=10 A=6 B=4 \
    --thresholds S:Pantry=10 S:Cold=20 A:Pantry=25 A:Cold=50 B:Pantry=35 B:Cold=70
"""

from __future__ import annotations
import json
import argparse
from collections import defaultdict, OrderedDict
from typing import Dict, Tuple, List
from pyscipopt import Model, quicksum

Client = str
Supercat = str
SubcatKey = str


# ---------------------------
# Helpers to load
# ---------------------------

def load_inventory(path: str | None) -> Dict[Supercat, Dict[str, dict]]:
    """Load inventory JSON. Raises an error if no file path is provided"""
    if path is None:
        raise ValueError("No inventory file path provided. Please specify a valid JSON file")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)



def parse_clients(arg_clients: List[str]) -> Dict[Client, int]:
    """Parse --clients like: S=10 A=6 B=4"""
    out: Dict[Client, int] = {}
    for tok in arg_clients:
        c, n = tok.split("=")
        out[c.strip()] = int(n)
    return out


def parse_thresholds(arg_thresholds: List[str]) -> Dict[Client, Dict[str, float]]:
    """Parse thresholds per total or per-supercategory"""
    out: Dict[Client, Dict[str, float]] = defaultdict(dict)
    for tok in arg_thresholds:
        left, val = tok.split("=")
        typ, key = left.split(":")
        out[typ.strip()][key.strip()] = float(val)
    return out


def aggregate_subcategory_stock(subcat: dict) -> int:
    """Sum all item stocks within a subcategory"""
    return int(sum(int(q) for q in subcat.get("items", {}).values()))


# ---------------------------
# Model builder
# ---------------------------

def build_model(
    inventory: Dict[Supercat, Dict[str, dict]],
    clients: Dict[Client, int],
    thresholds: Dict[Client, Dict[str, float]],
    relax: bool = False
):
    """Build and return a PySCIPOpt model (points maximisation)"""
    model = Model("HopeCityMission")

    # Flatten subcategories
    subcats: OrderedDict[SubcatKey, Tuple[Supercat, str]] = OrderedDict()
    P, S, M_cap, must_have, items_by_subcat = {}, {}, {}, {}, {}

    for supercat, subdict in inventory.items():
        for subname, meta in subdict.items():
            key = f"{supercat} / {subname}"
            subcats[key] = (supercat, subname)
            P[key] = float(meta["points_per_item"])
            S[key] = int(aggregate_subcategory_stock(meta))
            M_cap[key] = int(meta["max_items_per_client"])
            must_have[key] = bool(meta.get("must_have", False))
            items_by_subcat[key] = {str(k): int(v) for k, v in meta.get("items", {}).items()}

    cat_keys = list(subcats.keys())
    client_types = list(clients.keys())

    # Decision variables: X_i,c= number of items (subcategory i) allocated per client c
    vtype = "C" if relax else "I"
    X = {}
    for i in cat_keys:
        for c in client_types:
            lb = 1 if (must_have[i] and clients[c] > 0 and S[i] > 0) else 0
            ub = M_cap[i]
            X[(i, c)] = model.addVar(vtype=vtype, lb=lb, ub=ub, name=f"x[{i}|{c}]")

    # Objective: Maximise total points: SUM c SUM i (P_i * X_i,c * N_c)
    obj = quicksum(P[i] * X[(i, c)] * clients[c] for i in cat_keys for c in client_types)
    model.setObjective(obj, "maximize")

    # Constraints
    # (1) Stock per subcategory
    for i in cat_keys:
        lhs = quicksum(clients[c] * X[(i, c)] for c in client_types)
        model.addCons(lhs <= S[i], name=f"stock[{i}]")

    # (2) Thresholds per client type (upper bounds)
    uses_supercat_thresholds = any(
        (k != "total") for c, ph in thresholds.items() for k in ph.keys()
    )

    if uses_supercat_thresholds:
        i_by_super = defaultdict(list)
        for i, (supercat, _) in subcats.items():
            i_by_super[supercat].append(i)

        for c in client_types:
            ph = thresholds.get(c, {})
            for supercat, i_list in i_by_super.items():
                if supercat in ph:
                    lhs = quicksum(P[i] * X[(i, c)] for i in i_list)
                    model.addCons(lhs <= float(ph[supercat]), name=f"thr[{c}|{supercat}]")
            if "total" in ph:
                lhs_total = quicksum(P[i] * X[(i, c)] for i in cat_keys)
                model.addCons(lhs_total <= float(ph["total"]), name=f"thr_total[{c}]")
    else:
        for c in client_types:
            if "total" in thresholds.get(c, {}):
                lhs_total = quicksum(P[i] * X[(i, c)] for i in cat_keys)
                model.addCons(lhs_total <= float(thresholds[c]["total"]), name=f"thr_total[{c}]")

    return model, X, P, S, subcats, items_by_subcat


# ---------------------------
# Reporting
# ---------------------------

def compute_points_by_type(X, P, model, clients, subcats):
    """Return {c: {'total': pts, 'by_super': {...}}} and allocations"""
    pts_by_type = {c: {"total": 0.0, "by_super": defaultdict(float)} for c in clients}
    alloc_counts = defaultdict(lambda: defaultdict(int))

    for (i, c), var in X.items():
        xval = model.getVal(var)
        qty_per_client = int(round(xval)) if var.vtype() != "CONTINUOUS" else xval
        alloc_counts[i][c] = qty_per_client
        supercat, _ = subcats[i]
        pts = P[i] * qty_per_client
        pts_by_type[c]["total"] += pts
        pts_by_type[c]["by_super"][supercat] += pts

    return pts_by_type, alloc_counts


def print_solution(model, X, P, S, subcats, items_by_subcat, clients, thresholds):
    """Print allocation results and summarised inventory stats"""
    if model.getStatus() not in ("optimal", "timelimit", "bestsollimit"):
        print(f"Solver status: {model.getStatus()}")
        return

    print("\n=== SOLUTION SUMMARY ===")
    obj = model.getObjVal()
    print(f"Objective (total points): {obj:,.2f}")

    # Compute points and allocations
    pts_by_type, alloc_counts = compute_points_by_type(X, P, model, clients, subcats)

    # ---- Total distributed items per supercategory ----
    dist_by_super = defaultdict(int)
    for i, (supercat, _) in subcats.items():
        total_used = sum(clients[c] * alloc_counts[i][c] for c in clients)
        dist_by_super[supercat] += total_used

    print("\nTotal items distributed:")
    for supercat, total_used in dist_by_super.items():
        print(f"  {supercat}: {total_used}")

    # ---- Per-client allocations ----
    print("\n--- Per Client Type Allocations (items per client) ---")
    for c in clients:
        print(f"\nClient type {c} (Nc={clients[c]}):")
        by_super = defaultdict(list)
        for i in subcats:
            supercat, subname = subcats[i]
            by_super[supercat].append((subname, i, alloc_counts[i][c], P[i]))

        for supercat, rows in by_super.items():
            rows = sorted(rows)
            print(f"  [{supercat}]")
            for subname, i, qty, pts_per in rows:
                print(f"    - {subname}: X={qty} (pts/item={pts_per})")

        total_pts = pts_by_type[c]["total"]
        ph = thresholds.get(c, {})

        # Compute total threshold for that client type (sum of pantry+cold)
        total_target = sum(ph.values()) if ph else 0
        print(f"  Points distributed (total): {total_pts:.2f} / {total_target:.2f}")

        for supercat, val in ph.items():
            got = pts_by_type[c]["by_super"].get(supercat, 0.0)
            short = max(0.0, val - got)
            short_pct = (short / val * 100) if val > 0 else 0.0
            print(f"  Threshold {supercat}={val:.2f} | got={got:.2f} | shortfall={short:.2f} ({short_pct:.1f}%)")

    # ---- Simplified inventory listing ----
    print("\n--- Inventory Snapshot (initial stock) ---")
    for i in subcats:
        supercat, subname = subcats[i]
        print(f"  {supercat} / {subname}:")
        for item, qty in items_by_subcat[i].items():
            print(f"    - {item}: {qty}")


# ---------------------------
# CLI Entrypoint
# ---------------------------

def main():
    ap = argparse.ArgumentParser(description="Hope City Mission – Allocation with SCIP")

    # Required arguments (no defaults)
    ap.add_argument(
        "--inventory",
        type=str,
        required=True,
        help="Path to inventory JSON file (e.g., inventory.json)"
    )
    ap.add_argument(
        "--clients",
        nargs="+",
        required=True,
        help="Client counts like: S=10 A=6 B=4"
    )
    ap.add_argument(
        "--thresholds",
        nargs="+",
        required=True,
        help=("Thresholds. Either per-total (e.g., S:total=30 A:total=75 B:total=105) "
                "or per-supercategory (e.g., S:Pantry=10 S:Cold=20 ...)")
    )

    # Optional flags
    ap.add_argument(
        "--relax",
        action="store_true",
        help="Solve LP relaxation (continuous X instead of integer)"
    )
    ap.add_argument(
        "--time_limit",
        type=float,
        default=None,
        help="Optional time limit (seconds) for the solver"
    )

    args = ap.parse_args()

    # Parse and validate inputs
    inventory = load_inventory(args.inventory)
    clients = parse_clients(args.clients)
    thresholds = parse_thresholds(args.thresholds)

    model, X, P, S, subcats, items_by_subcat = build_model(
        inventory=inventory,
        clients=clients,
        thresholds=thresholds,
        relax=args.relax
    )

    if args.time_limit is not None:
        model.setRealParam("limits/time", float(args.time_limit))

    model.optimize()
    print_solution(model, X, P, S, subcats, items_by_subcat, clients, thresholds)


if __name__ == "__main__":
    main()
