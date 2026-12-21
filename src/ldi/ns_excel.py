

import numpy as np
import scipy 
from scipy.optimize import minimize

TERMS=np.array([1, 2, 3, 5, 7, 10, 20, 30],dtype=float)
ZEROS=np.array([0.0114, 0.0149, 0.0176, 0.0222, 0.0254, 0.0274, 0.0308, 0.0335],dtype=float)
MARKET_PRICE=(1+ZEROS)**-(TERMS)
W=(1/TERMS)/np.sum(1/TERMS)
W1=1/len(TERMS)

def ns_zero(terms,b0,b1,b2,tau1=1.0,tau2=5.0):
    x1=terms/tau1
    x2=terms/tau2
    slope= (1-np.exp(-x1))/x1
    hump= (1-np.exp(-x2))/x2 -np.exp(-x2)
    return b0+b1*slope+b2*hump

def objective(b0,b1,b2):
    MODEL_PRICE=np.exp(-TERMS*ns_zero(TERMS,b0,b1,b2))
    return np.sum((W*(MODEL_PRICE-MARKET_PRICE))**2)*10000
def objective1(b0,b1,b2):
    MODEL_PRICE=np.exp(-TERMS*ns_zero(TERMS,b0,b1,b2))
    return np.sum((W1*(MODEL_PRICE-MARKET_PRICE))**2)*10000

def fit_ns_excel(b0, start=(-0.05, -0.05)):
    """Fit b1, b2 with b0 fixed, like Excel Solver."""
    result = minimize(
        lambda p: objective(b0, p[0], p[1]),   # p = [b1, b2]
        x0=start,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000},
    )
    b1, b2 = result.x
    return b1, b2, result.fun

def fit_ns_excel1(b0,start=(-0.05,-0.05)):
    result=minimize(
        lambda p:objective1(b0,p[0],p[1]),
        x0=start,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000},
    )
    b11,b12=result.x
    return b11,b12, result.fun

if __name__ == "__main__":
    for b0 in (0.05407, 0.04):
        b1, b2, obj = fit_ns_excel(b0)
        b11, b21, obj1=fit_ns_excel1(b0)
        print(f"b0={b0:.5f}  b1={b1:.5%}  b2={b2:.5%}  objective={obj:.4f}")
        print(f"b0={b0:.5f} b11={b11:.5%} b21={b21:.5%} objective={obj1:.4f}")