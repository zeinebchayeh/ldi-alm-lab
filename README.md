# LDI / ALM Lab

A Python rebuild of the core of the SOA Liability-Driven Investment Benchmark
Model (Shang & Hossen, 2019), with each step checked against the original Excel tool.

**Status:** work in progress.
- Phase 1, liability inputs: exported from the SOA workbook, tests pass.
- Week 0, yield curve: cubic spline reconciled with the SOA Excel
  (not-a-knot end conditions), max gap 0.000 bp over 1–30 years.
  Nelson–Siegel tail and validation report run end to end; reconciliation of
  the NS calibration with Excel is next.

## How to run
    pip install -r requirements.txt
    python scripts/export_from_excel_Liab.py "path/to/liability-driven-investment.xlsm"
    python scripts/export_from_excel_curve.py      # set WORKBOOK inside the script
    python -m pytest

## Curve engine (src/ldi/curve.py)
| Layer | What it does |
|---|---|
| Inputs | market nodes, last liquid point 30y, blend to 40y, NS settings |
| Liquid range | not-a-knot cubic spline 1–30y, reproduces the market exactly |
| Tail | extended Nelson–Siegel (two decay factors), 50-start calibration |
| Transition | cubic Hermite blend 30→40y, level and slope continuous |
| Checks | node fit, parameter stability, asymptote, forward smoothness, DF checks |
| Use | liability PV, duration, convexity, control-curve comparison |

## Validation so far
| Check | Result |
|---|---|
| Spline vs SOA Excel, 1–30y | Pass, max gap 0.000 bp (test fails with natural: 0.147 bp) |
| Inherited calibration code | Bug found and fixed (KeyError), script now runs end to end |

## Data and credits
Teaching curve and plan data come from the SOA LDI Benchmark Model
(Shang & Hossen, 2019); they are not SAR market quotes. The workbook itself
is not included in this repo.

Developed with AI assistance; reviewed, tested and validated by me.