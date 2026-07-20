import importlib.util
from pathlib import Path

import pandas as pd

MODULE_PATH = Path(__file__).with_name("hivtracker.py")
spec = importlib.util.spec_from_file_location("hivtracker", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_parse_mutations_extracts_known_codes():
    mutations = module.parse_mutations("Sequence includes M184V and K103N")
    assert "M184V" in mutations
    assert "K103N" in mutations


def test_build_resistance_table_returns_rows_for_selected_class():
    table = module.build_resistance_table(["M184V", "K103N"], ["NRTI", "NNRTI"])
    assert isinstance(table, pd.DataFrame)
    assert not table.empty


def test_build_risk_profile_uses_mutation_count():
    profile = module.build_risk_profile(["M184V", "K103N"], ["NRTI", "NNRTI"])
    assert profile["mutation_count"] == 2
    assert profile["resistance_probability"] >= 50
