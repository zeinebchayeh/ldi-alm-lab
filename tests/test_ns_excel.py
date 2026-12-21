
import pytest
from ldi.ns_excel import fit_ns_excel  # adjust to match your other tests

# Answer key from Excel Solver (CurveFitting tab)
EXCEL = [
    # (b0,      b1,        b2,        objective)

    (0.05407, -0.0594284, -0.0773419, 0.0392),   # row 1
    (0.04,    -0.0430897, -0.0340928, 0.0180),   # row 2
]

@pytest.mark.parametrize("b0, b1_xl, b2_xl, obj_xl", EXCEL) #The string "b0, b1_xl, b2_xl, obj_xl" names the 4 values in each row of EXCEL

def test_ns_reproduces_excel(b0, b1_xl, b2_xl, obj_xl):
    b1, b2, obj = fit_ns_excel(b0)
    assert abs(b1 - b1_xl) <0.001    # tolerance on the parameters
    assert abs(b2 - b2_xl) <0.001
    assert abs(obj - obj_xl) <0.001 # tolerance on the objective