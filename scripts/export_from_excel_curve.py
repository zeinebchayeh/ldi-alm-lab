from pathlib import Path
import csv
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = Path(r"C:\Users\zeine\Nextcloud\Desktop_New\SOA Projects\liability-driven-investment.xlsm")   # your local copy

ws = openpyxl.load_workbook(WORKBOOK, read_only=True, data_only=True)["CurveFitting"]
rows = [r for r in ws.iter_rows(min_row=7, max_row=36, min_col=6, max_col=7,
                                values_only=True) if r[0] is not None]

with open(ROOT / "data" / "excel_spline_reference.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["maturity", "zero_rate_pct_excel"])
    w.writerows(rows)

print(f"{len(rows)} rows written")   # expect 30