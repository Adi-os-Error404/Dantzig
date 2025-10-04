import os
import sys
from hcm_allocation_scip import build_model, load_inventory, print_solution

# ---------------------------------------------------------------------
# 0. Setup logging directory
# ---------------------------------------------------------------------
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
log_path = os.path.join(LOG_DIR, "allocation_points.log")

# Redirect both SCIP’s solver logs and all print() output here
log_file = open(log_path, "w")
sys.stdout = log_file
sys.stderr = log_file

# ---------------------------------------------------------------------
# 1. Load inventory JSON
# ---------------------------------------------------------------------
inv = load_inventory("inventory.json")

# ---------------------------------------------------------------------
# 2. Client counts
# ---------------------------------------------------------------------
clients = {
    "S": 15,   # Singles
    "A": 25,   # Small families (2–3)
    "B": 15    # Large families (4+)
}

# ---------------------------------------------------------------------
# 3. Nutritional point thresholds (per category)
# ---------------------------------------------------------------------
thresholds = {
    "S": {"Pantry": 15, "Cold": 25},
    "A": {"Pantry": 35, "Cold": 70},
    "B": {"Pantry": 50, "Cold": 100}
}

# ---------------------------------------------------------------------
# 4. Run allocation model
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("=== Running Hope City Mission Allocation: POINTS MODE ===")
print("=" * 80 + "\n")

model, X, P, S, subcats, items_by_subcat = build_model(
    inventory=inv,
    clients=clients,
    thresholds=thresholds,
    # relax=True
)
# Set solver time limit
model.setRealParam("limits/time", 10)

# Optimise and print results
model.optimize()
print_solution(model, X, P, S, subcats, items_by_subcat, clients, thresholds)

# ---------------------------------------------------------------------
# 5. Close log and restore stdout/stderr
# ---------------------------------------------------------------------
log_file.close()
sys.stdout = sys.__stdout__
sys.stderr = sys.__stderr__

print(f"Solver and allocation logs written to: {log_path}")
