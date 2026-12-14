import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))      # make src/ visible to Python

import numpy as np
import pandas as pd
from ldi.curve import cubic_spline_zero

def test_spline_matches_soa_excel():
    ref = pd.read_csv(ROOT / "data" / "excel_spline_reference.csv")
    t = ref["maturity"].to_numpy(float)
    excel = ref["zero_rate_pct_excel"].to_numpy(float) / 100   # Excel stores %
    python = cubic_spline_zero(t)
    gap_bp = (python - excel) * 10_000

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"maturity": t, "python": python, "excel": excel,
                  "gap_bp": gap_bp}).to_csv(out / "reconciliation_day1.csv", index=False)

    assert np.max(np.abs(gap_bp)) < 0.01   # tolerance: 0.01 bp