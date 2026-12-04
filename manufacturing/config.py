"""Project-wide constants: paths, column groups and valid input ranges.

The ranges below are the observed min/max of
data/manufacturing_dataset_1000_samples.csv. Inputs outside them are
rejected, because a linear model extrapolates badly outside its training data.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "manufacturing_dataset_1000_samples.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Parts_Per_Hour"

# Numeric features: name -> (label, unit, min, max, default/median, step)
NUMERIC_SPECS = {
    "Injection_Temperature": ("Injection Temperature", "°C", 180.0, 300.0, 215.3, 0.1),
    "Injection_Pressure": ("Injection Pressure", "bar", 80.0, 150.0, 116.0, 0.1),
    "Cycle_Time": ("Cycle Time", "s", 16.3, 60.0, 36.9, 0.1),
    "Cooling_Time": ("Cooling Time", "s", 8.0, 19.9, 11.9, 0.1),
    "Material_Viscosity": ("Material Viscosity", "Pa·s", 104.6, 1000.0, 242.7, 0.1),
    "Ambient_Temperature": ("Ambient Temperature", "°C", 18.0, 28.0, 22.9, 0.1),
    "Machine_Age": ("Machine Age", "years", 1.0, 15.0, 7.9, 0.1),
    "Operator_Experience": ("Operator Experience", "months", 1.0, 120.0, 22.1, 0.1),
    "Maintenance_Hours": ("Maintenance Hours", "hours", 26.0, 500.0, 50.0, 1.0),
    "Efficiency_Score": ("Efficiency Score", "0–1", 0.006, 0.840, 0.139, 0.001),
    "Machine_Utilization": ("Machine Utilization", "0–1", 0.001, 0.755, 0.356, 0.001),
}

# Engineered features that already exist in the dataset. Both are exact
# formulas (they hold for 999 of 1000 rows), so the app computes them
# instead of asking the user to type them in.
DERIVED_FEATURES = ["Temperature_Pressure_Ratio", "Total_Cycle_Time"]

# Time feature extracted from Timestamp (pre-processing step 1 in the docs).
TIME_FEATURES = ["Hour"]

CATEGORIES = {
    "Shift": ["Day", "Evening", "Night"],
    "Machine_Type": ["Type_A", "Type_B", "Type_C"],
    "Material_Grade": ["Economy", "Standard", "Premium"],
    "Day_of_Week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
}

NUMERIC_FEATURES = list(NUMERIC_SPECS) + DERIVED_FEATURES + TIME_FEATURES
CATEGORICAL_FEATURES = list(CATEGORIES)
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PERFORMANCE_LEVELS = ["Low", "Medium", "High"]
