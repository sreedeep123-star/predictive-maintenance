"""C-MAPSS file schema and reference facts about the official release."""

from __future__ import annotations

ID_COL = "unit"
CYCLE_COL = "cycle"
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
ALL_COLS = [ID_COL, CYCLE_COL, *SETTING_COLS, *SENSOR_COLS]
RUL_COL = "RUL"

# Physical meaning of each sensor (Saxena et al., 2008).
SENSOR_DESCRIPTIONS = {
    "s_1": "Fan inlet temperature (°R)",
    "s_2": "LPC outlet temperature (°R)",
    "s_3": "HPC outlet temperature (°R)",
    "s_4": "LPT outlet temperature (°R)",
    "s_5": "Fan inlet pressure (psia)",
    "s_6": "Bypass-duct pressure (psia)",
    "s_7": "HPC outlet pressure (psia)",
    "s_8": "Physical fan speed (rpm)",
    "s_9": "Physical core speed (rpm)",
    "s_10": "Engine pressure ratio (P50/P2)",
    "s_11": "HPC outlet static pressure (psia)",
    "s_12": "Fuel flow / Ps30 (pps/psi)",
    "s_13": "Corrected fan speed (rpm)",
    "s_14": "Corrected core speed (rpm)",
    "s_15": "Bypass ratio",
    "s_16": "Burner fuel-air ratio",
    "s_17": "Bleed enthalpy",
    "s_18": "Demanded fan speed (rpm)",
    "s_19": "Demanded corrected fan speed (rpm)",
    "s_20": "HPT coolant bleed (lbm/s)",
    "s_21": "LPT coolant bleed (lbm/s)",
}

# Facts from the official readme, used to flag corrupted or truncated downloads.
SUBSET_FACTS = {
    "FD001": {"train_rows": 20631, "test_rows": 13096, "train_units": 100, "test_units": 100,
              "conditions": 1, "fault_modes": 1},
    "FD002": {"train_rows": 53759, "test_rows": 33991, "train_units": 260, "test_units": 259,
              "conditions": 6, "fault_modes": 1},
    "FD003": {"train_rows": 24720, "test_rows": 16596, "train_units": 100, "test_units": 100,
              "conditions": 1, "fault_modes": 2},
    "FD004": {"train_rows": 61249, "test_rows": 41214, "train_units": 249, "test_units": 248,
              "conditions": 6, "fault_modes": 2},
}


def file_names(subset: str) -> dict[str, str]:
    return {
        "train": f"train_{subset}.txt",
        "test": f"test_{subset}.txt",
        "rul": f"RUL_{subset}.txt",
    }
