"""
HYBRID YIELD CURVE MODEL
========================

Purpose
-------
Build and validate a hybrid zero curve:

    Liquid market range  : not-a-knot cubic spline
    Transition range     : Cubic Hermite blend
    Long-end extrapolation: Extended Nelson-Siegel

The script also performs:
    1. Constrained nonlinear least-squares calibration
    2. Multi-start calibration / starting-point dependence
    3. Liquid-node fit diagnostics
    4. RMSE calculation
    5. Parameter stability checks
    6. Forward-rate smoothness checks
    7. Long-term asymptote checks
    8. Transition continuity checks
    9. Liability PV sensitivity
   10. Duration and convexity sensitivity
   11. Export of the complete fitted curve from 1Y to 100Y
   12. Plots of zero rates, discount factors, and 1Y forward rates

Important
---------
All rates are stored as DECIMALS:
    1.14%  -> 0.0114
    3.50%  -> 0.0350

This script uses illustrative SOA-like market data.
Replace the INPUT DATA section with your actual curve and liability cash flows.

Authoring principle
-------------------
The lowest RMSE is NOT automatically the best economic model.
The calibration must also pass stability, asymptote, forward,
transition, and ALM sensitivity checks.
"""

# ==============================================================
# 0. IMPORTS
# ==============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares


# ==============================================================
# 1. INPUT DATA AND MODEL ASSUMPTIONS
# ==============================================================

# Observed liquid-market zero rates.
# Replace these data with the actual market zero curve.
MARKET_TERMS = np.array(
    [1, 2, 3, 5, 7, 10, 20, 30],
    dtype=float
)

MARKET_ZERO = np.array(
    [0.0114, 0.0149, 0.0176, 0.0222,
     0.0254, 0.0274, 0.0308, 0.0335],
    dtype=float
)

# Last maturity considered liquid / market-observed.
LAST_LIQUID = 30.0

# End of the transition zone.
# Between 30Y and 40Y we smoothly move from spline to NS.
BLEND_END = 40.0

# Final maturity required from the model.
MAX_TERM = 100

# ----------------------------------------------------------------
# Nelson-Siegel calibration assumptions
# ----------------------------------------------------------------
#
# IMPORTANT:
# A completely free beta0 can give an excellent in-sample RMSE but
# a nonsensical long-term asymptote.
#
# Two alternatives:
#
# 1) FIX_BETA0 = True:
#       beta0 is imposed from a long-term economic / ESG assumption.
#
# 2) FIX_BETA0 = False:
#       beta0 is calibrated but constrained within an economic range.
#
FIX_BETA0 = True

# Example long-run economic anchor.
# Replace this with the SOA EconRiskMap / ESG assumption if available.
BETA0_FIXED = 0.0400       # 4.00%

# Bounds if beta0 is free.
BETA0_MIN = 0.0250
BETA0_MAX = 0.0600

# Bounds for the other NS parameters.
BETA1_MIN, BETA1_MAX = -0.20, 0.20
BETA2_MIN, BETA2_MAX = -0.20, 0.20

# Decay parameters must remain positive.
TAU1_MIN, TAU1_MAX = 0.10, 50.0
TAU2_MIN, TAU2_MAX = 0.10, 50.0

# ----------------------------------------------------------------
# Calibration weights
# ----------------------------------------------------------------
#
# Since NS will primarily support the LONG-END extrapolation,
# we can give more importance to the 10Y/20Y/30Y market nodes.
#
# You can change all weights to 1.0 for ordinary unweighted OLS.
# In the Excel LDI file the weights are (1/t)/Sum(1/t) for t=1..30Y.
#
CALIBRATION_WEIGHTS = np.array(
    [1, 1, 1, 1, 1, 2, 4, 6],
    dtype=float
)

# Number of random starting points used to test calibration stability.
N_RANDOM_STARTS = 50

# Reproducible random generator.
RNG = np.random.default_rng(seed=42)


# ==============================================================
# 2. BASIC CURVE FUNCTIONS
# ==============================================================

def discount_factor_from_zero(term, zero_rate):
    """
    Convert an annual-compounded zero rate into a discount factor.

        DF(t) = 1 / (1 + z(t))^t
    """
    term = np.asarray(term, dtype=float)
    zero_rate = np.asarray(zero_rate, dtype=float)

    return (1.0 + zero_rate) ** (-term)


def continuous_zero_from_df(term, discount_factor):
    """
    Continuous zero rate implied by a discount factor.

        z_c(t) = ln(1 / DF(t)) / t
    """
    term = np.asarray(term, dtype=float)
    discount_factor = np.asarray(discount_factor, dtype=float)

    return np.log(1.0 / discount_factor) / term


def forward_rate_from_df(t1, t2, df1, df2):
    """
    Annual-compounded forward rate between t1 and t2.

        f(t1,t2)
        = (DF(t1) / DF(t2))^(1/(t2-t1)) - 1
    """
    return (df1 / df2) ** (1.0 / (t2 - t1)) - 1.0


# ==============================================================
# 3. NOT-A-KNOT CUBIC SPLINE ON THE LIQUID RANGE
# ==============================================================

# The spline EXACTLY reproduces the observed market nodes.
# We use a not-a-knot ( instead of natural) spline for transparency:
#
#     z''(first node) = 0 " Slope is constant before and "
#     z''(last node)  = 0  after the first and the last node"
#
# If the SOA workbook uses another boundary condition,
# change this specification accordingly.
CUBIC_SPLINE = CubicSpline(
    MARKET_TERMS,
    MARKET_ZERO,
    bc_type="not-a-knot"

    """CUBIC_SPLINE is a function that fits cubic functions per slice"""
)


def cubic_spline_zero(term):
    """
    Zero rate from the cubic spline.

    IMPORTANT:
    Use this function only inside the liquid market range.
     We use the fitted CUBIC_SPLINE to interpolate the non market nodes
     term here is any nodes in the liquid market range
    """
    return CUBIC_SPLINE(np.asarray(term, dtype=float))


# ==============================================================
# 4. EXTENDED NELSON-SIEGEL MODEL
# ==============================================================

def ns_loading_1(term, tau):
    """
    Slope loading linked to Beta1 ( short terms):

        L1(t,tau) = [1 - exp(-t/tau)] / (t/tau)

    Limit as t -> 0 is 1.
    """
    term = np.asarray(term, dtype=float)
    x = term / tau

    """Here we create the vector that will contains the L1 for each term"""
    result = np.empty_like(x, dtype=float)
    """
    As we devide by x , we need to be careful about the 
    absolute value of x that is samller then 0.1.
    For these smaller value we suppose that the L1 converge toward 1
    elsewhere (~small) we calculate normally the L1
    """

    small = np.abs(x) < 1e-10

    result[small] = 1.0
    result[~small] = (
        1.0 - np.exp(-x[~small])
    ) / x[~small]

    return result


def ns_loading_2(term, tau):
    """
    Curvature loading linked to Beta2 (Medium terms):

        L2(t,tau)
        = [1 - exp(-t/tau)]/(t/tau) - exp(-t/tau)
        =L1()- exp(-t/tau)
    Limit as t -> 0 is 0.
    """
    term = np.asarray(term, dtype=float)
    x = term / tau

    return ns_loading_1(term, tau) - np.exp(-x)


def nelson_siegel_zero(
    term,
    beta0,
    beta1,
    beta2,
    tau1,
    tau2
):
    """
    Extended Nelson-Siegel zero-rate function:

        z(t)
        = beta0
        + beta1 * L1(t,tau1)
        + beta2 * L2(t,tau2)

    Economic interpretation:
        beta0 : long-run level
        beta1 : slope / short-end component
        beta2 : curvature / medium-term component
        tau1  : decay of slope component
        tau2  : location/decay of curvature component
    """
    term = np.asarray(term, dtype=float)

    return (
        beta0
        + beta1 * ns_loading_1(term, tau1)
        + beta2 * ns_loading_2(term, tau2)
    )


# ==============================================================
# 5. PARAMETER PACKING / UNPACKING
# ==============================================================

def unpack_parameters(parameters):
    """
    Return the full five-parameter NS vector irrespective
    of whether beta0 is fixed or calibrated.
    """
    if FIX_BETA0:

        beta1, beta2, tau1, tau2 = parameters

        beta0 = BETA0_FIXED

    else:

        beta0, beta1, beta2, tau1, tau2 = parameters

    return beta0, beta1, beta2, tau1, tau2


# ==============================================================
# 6. CONSTRAINED WEIGHTED OLS / NONLINEAR LEAST SQUARES
# ==============================================================

def calibration_residuals(
    parameters,
    market_terms,
    market_zero,
    weights
):
    """
    Weighted least-squares residuals.

    The optimizer minimizes:

        Sum_i w_i * [z_NS(t_i) - z_market(t_i)]^2

    scipy.least_squares expects residuals, not the SSE itself,
    so we return:

        sqrt(w_i) * error_i
    """
    beta0, beta1, beta2, tau1, tau2 = unpack_parameters(parameters)

    fitted_zero = nelson_siegel_zero(
        market_terms,
        beta0,
        beta1,
        beta2,
        tau1,
        tau2
    )

    raw_residual = fitted_zero - market_zero

    return np.sqrt(weights) * raw_residual


def parameter_bounds():
    """
    Return lower/upper parameter bounds.
    """
    if FIX_BETA0:

        lower = np.array([
            BETA1_MIN,
            BETA2_MIN,
            TAU1_MIN,
            TAU2_MIN
        ])

        upper = np.array([
            BETA1_MAX,
            BETA2_MAX,
            TAU1_MAX,
            TAU2_MAX
        ])

    else:

        lower = np.array([
            BETA0_MIN,
            BETA1_MIN,
            BETA2_MIN,
            TAU1_MIN,
            TAU2_MIN
        ])

        upper = np.array([
            BETA0_MAX,
            BETA1_MAX,
            BETA2_MAX,
            TAU1_MAX,
            TAU2_MAX
        ])

    return lower, upper


def random_start():
    """
    Generate a random initial parameter vector inside the bounds.

    Used for multi-start calibration.
    """
    lower, upper = parameter_bounds()

    return RNG.uniform(
        low=lower,
        high=upper
    )


def calibrate_one_start(initial_guess):
    """
    Run one constrained nonlinear least-squares calibration.
    """
    lower, upper = parameter_bounds()

    result = least_squares(
        calibration_residuals,
        x0=np.asarray(initial_guess, dtype=float),
        bounds=(lower, upper),
        args=(
            MARKET_TERMS,
            MARKET_ZERO,
            CALIBRATION_WEIGHTS
        ),
        max_nfev=20000,
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13
    )

    full_parameters = unpack_parameters(result.x)

    fitted = nelson_siegel_zero(
        MARKET_TERMS,
        *full_parameters
    )

    residual = fitted - MARKET_ZERO

    rmse = np.sqrt(
        np.mean(residual ** 2)
    )

    weighted_sse = np.sum(
        CALIBRATION_WEIGHTS * residual ** 2
    )

    return {
        "optimizer_result": result,
        "parameters": full_parameters,
        "fitted": fitted,
        "residual": residual,
        "rmse": rmse,
        "weighted_sse": weighted_sse
    }


# ==============================================================
# 7. MULTI-START CALIBRATION / STARTING-POINT DEPENDENCE
# ==============================================================

def run_multistart_calibration():
    """
    Calibrate the model from many different initial guesses.

    Why?
    ----
    Nelson-Siegel calibration is nonlinear.
    Different starting points can converge to different local minima.

    A robust model should not depend excessively on an arbitrary
    starting parameter vector.
    """
    solutions = []

    for start_id in range(1, N_RANDOM_STARTS + 1):

        initial_guess = random_start()

        fit = calibrate_one_start(initial_guess)

        beta0, beta1, beta2, tau1, tau2 = fit["parameters"]

        solutions.append({
            "start_id": start_id,

            "initial_guess": initial_guess,

            "success":
                fit["optimizer_result"].success,

            "rmse":
                fit["rmse"],

            "rmse_bps":
                fit["rmse"] * 10000,

            "weighted_sse":
                fit["weighted_sse"],

            "beta0": beta0,
            "beta1": beta1,
            "beta2": beta2,
            "tau1": tau1,
            "tau2": tau2,

            "fit_object":
                fit
        })

    # Rank first by RMSE, then weighted SSE.
    solutions = sorted(
        solutions,
        key=lambda x: (
            x["rmse"],
            x["weighted_sse"]
        )
    )

    return solutions


# Run calibration.
ALL_SOLUTIONS = run_multistart_calibration()

# Best statistical solution.
BEST_SOLUTION = ALL_SOLUTIONS[0]

BEST_PARAMETERS = BEST_SOLUTION["fit_object"]["parameters"]

(
    BETA0,
    BETA1,
    BETA2,
    TAU1,
    TAU2
) = BEST_PARAMETERS


# ==============================================================
# 8. LIQUID-NODE FIT CHECK
# ==============================================================

NS_FITTED_NODES = nelson_siegel_zero(
    MARKET_TERMS,
    *BEST_PARAMETERS
)

NODE_RESIDUAL = (
    NS_FITTED_NODES
    - MARKET_ZERO
)

RMSE = np.sqrt(
    np.mean(
        NODE_RESIDUAL ** 2
    )
)

RMSE_BPS = RMSE * 10000


NODE_FIT_TABLE = pd.DataFrame({
    "Term":
        MARKET_TERMS,

    "Market Zero":
        MARKET_ZERO,

    "NS Fitted":
        NS_FITTED_NODES,

    "Residual":
        NODE_RESIDUAL,

    "Residual (bps)":
        NODE_RESIDUAL * 10000
})


# ==============================================================
# 9. PARAMETER-STABILITY CHECK
# ==============================================================

# Store the top calibrations in a readable table.
STABILITY_TABLE = pd.DataFrame([
    {
        "Start":
            solution["start_id"],

        "RMSE (bps)":
            solution["rmse_bps"],

        "Weighted SSE":
            solution["weighted_sse"],

        "beta0":
            solution["beta0"],

        "beta1":
            solution["beta1"],

        "beta2":
            solution["beta2"],

        "tau1":
            solution["tau1"],

        "tau2":
            solution["tau2"]
    }
    for solution in ALL_SOLUTIONS
])


# Define "near-best" calibrations as fits no more than 10%
# worse than the lowest RMSE.
BEST_RMSE = STABILITY_TABLE["RMSE (bps)"].min()

NEAR_BEST = STABILITY_TABLE[
    STABILITY_TABLE["RMSE (bps)"]
    <= 1.10 * BEST_RMSE
].copy()


PARAMETER_STABILITY = pd.DataFrame({
    "Mean":
        NEAR_BEST[
            ["beta0","beta1","beta2","tau1","tau2"]
        ].mean(),

    "Std Dev":
        NEAR_BEST[
            ["beta0","beta1","beta2","tau1","tau2"]
        ].std(ddof=0),

    "Minimum":
        NEAR_BEST[
            ["beta0","beta1","beta2","tau1","tau2"]
        ].min(),

    "Maximum":
        NEAR_BEST[
            ["beta0","beta1","beta2","tau1","tau2"]
        ].max()
})


# ==============================================================
# 10. LONG-TERM ASYMPTOTE CHECK
# ==============================================================

# Nelson-Siegel must converge to beta0 as t -> infinity.
LONG_TERM_TEST_TERMS = np.array(
    [40, 50, 75, 100, 150, 200, 500],
    dtype=float
)

LONG_TERM_ZERO = nelson_siegel_zero(
    LONG_TERM_TEST_TERMS,
    *BEST_PARAMETERS
)

ASYMPTOTE_TABLE = pd.DataFrame({
    "Term":
        LONG_TERM_TEST_TERMS,

    "NS Zero":
        LONG_TERM_ZERO,

    "beta0":
        BETA0,

    "Gap to beta0 (bps)":
        (
            LONG_TERM_ZERO
            - BETA0
        ) * 10000
})


# ==============================================================
# 11. TRANSITION FROM SPLINE TO NELSON-SIEGEL
# ==============================================================

def ns_slope_numeric(
    term,
    parameters,
    epsilon=1e-5
):
    """
    Numerical derivative dz_NS/dt.
    """
    z_up = nelson_siegel_zero(
        np.array([term + epsilon]),
        *parameters
    )[0]

    z_down = nelson_siegel_zero(
        np.array([term - epsilon]),
        *parameters
    )[0]

    return (
        z_up - z_down
    ) / (2.0 * epsilon)


def cubic_hermite_blend(
    term,
    t0,
    t1,
    z0,
    slope0,
    z1,
    slope1
):
    """
    Cubic Hermite transition.

    It matches:
        value at t0
        slope at t0
        value at t1
        slope at t1

    This gives C1 continuity at both transition boundaries.
    """
    term = np.asarray(
        term,
        dtype=float
    )

    interval = t1 - t0

    u = (
        term - t0
    ) / interval

    h00 = (
        2*u**3
        - 3*u**2
        + 1
    )

    h10 = (
        u**3
        - 2*u**2
        + u
    )

    h01 = (
        -2*u**3
        + 3*u**2
    )

    h11 = (
        u**3
        - u**2
    )

    return (
        h00 * z0
        + h10 * interval * slope0
        + h01 * z1
        + h11 * interval * slope1
    )


# Values and slopes at the two splice boundaries.
SPLINE_LEVEL_AT_LLP = float(
    cubic_spline_zero(
        LAST_LIQUID
    )
)

SPLINE_SLOPE_AT_LLP = float(
    CUBIC_SPLINE(
        LAST_LIQUID,
        1
    )
)

NS_LEVEL_AT_BLEND_END = float(
    nelson_siegel_zero(
        np.array([BLEND_END]),
        *BEST_PARAMETERS
    )[0]
)

NS_SLOPE_AT_BLEND_END = float(
    ns_slope_numeric(
        BLEND_END,
        BEST_PARAMETERS
    )
)


def hybrid_zero_curve(term):
    """
    Complete hybrid zero curve.

    Region 1:
        t <= LAST_LIQUID
        -> Cubic spline

    Region 2:
        LAST_LIQUID < t < BLEND_END
        -> Cubic Hermite transition

    Region 3:
        t >= BLEND_END
        -> Nelson-Siegel
    """
    scalar_input = np.isscalar(term)

    term = np.atleast_1d(
        np.asarray(
            term,
            dtype=float
        )
    )

    result = np.empty_like(term)

    liquid_mask = (
        term <= LAST_LIQUID
    )

    transition_mask = (
        (term > LAST_LIQUID)
        & (term < BLEND_END)
    )

    ns_mask = (
        term >= BLEND_END
    )

    # Liquid region
    result[liquid_mask] = (
        cubic_spline_zero(
            term[liquid_mask]
        )
    )

    # Transition region
    if np.any(transition_mask):

        result[transition_mask] = (
            cubic_hermite_blend(
                term[transition_mask],

                LAST_LIQUID,
                BLEND_END,

                SPLINE_LEVEL_AT_LLP,
                SPLINE_SLOPE_AT_LLP,

                NS_LEVEL_AT_BLEND_END,
                NS_SLOPE_AT_BLEND_END
            )
        )

    # Extrapolation region
    if np.any(ns_mask):

        result[ns_mask] = (
            nelson_siegel_zero(
                term[ns_mask],
                *BEST_PARAMETERS
            )
        )

    if scalar_input:
        return float(
            result[0]
        )

    return result


# ==============================================================
# 12. BUILD FINAL 1Y-100Y CURVE
# ==============================================================

CURVE_TERMS = np.arange(
    1,
    MAX_TERM + 1,
    dtype=float
)

FINAL_ZERO = hybrid_zero_curve(
    CURVE_TERMS
)

FINAL_DF = discount_factor_from_zero(
    CURVE_TERMS,
    FINAL_ZERO
)

FINAL_CONT_ZERO = continuous_zero_from_df(
    CURVE_TERMS,
    FINAL_DF
)

# 1-year forward rate.
FINAL_FORWARD = np.full(
    len(CURVE_TERMS),
    np.nan
)

for i in range(
    1,
    len(CURVE_TERMS)
):

    FINAL_FORWARD[i] = (
        forward_rate_from_df(
            CURVE_TERMS[i-1],
            CURVE_TERMS[i],
            FINAL_DF[i-1],
            FINAL_DF[i]
        )
    )


# Identify which modelling method generated each point.
METHOD = np.where(
    CURVE_TERMS <= LAST_LIQUID,
    "Cubic spline",
    np.where(
        CURVE_TERMS < BLEND_END,
        "Transition",
        "Nelson-Siegel"
    )
)


FINAL_CURVE = pd.DataFrame({
    "Term":
        CURVE_TERMS,

    "Method":
        METHOD,

    "Zero Rate":
        FINAL_ZERO,

    "Continuous Zero":
        FINAL_CONT_ZERO,

    "Discount Factor":
        FINAL_DF,

    "1Y Forward":
        FINAL_FORWARD
})


# ==============================================================
# 13. FORWARD-RATE SMOOTHNESS CHECK
# ==============================================================

# We examine the change in consecutive 1Y forward rates.
FORWARD_VALID = FINAL_FORWARD[1:]

FORWARD_CHANGE = np.diff(
    FORWARD_VALID
)

FORWARD_DIAGNOSTICS = pd.Series({
    "Minimum forward (%)":
        np.nanmin(
            FORWARD_VALID
        ) * 100,

    "Maximum forward (%)":
        np.nanmax(
            FORWARD_VALID
        ) * 100,

    "Maximum annual forward change (bps)":
        np.max(
            np.abs(
                FORWARD_CHANGE
            )
        ) * 10000,

    "Mean absolute annual forward change (bps)":
        np.mean(
            np.abs(
                FORWARD_CHANGE
            )
        ) * 10000
})


# Identify the largest forward-rate jumps.
FORWARD_JUMP_TABLE = pd.DataFrame({
    "From Term":
        CURVE_TERMS[1:-1],

    "To Term":
        CURVE_TERMS[2:],

    "Forward Change (bps)":
        FORWARD_CHANGE * 10000
})

FORWARD_JUMP_TABLE[
    "Absolute Change (bps)"
] = np.abs(
    FORWARD_JUMP_TABLE[
        "Forward Change (bps)"
    ]
)

FORWARD_JUMP_TABLE = (
    FORWARD_JUMP_TABLE
    .sort_values(
        "Absolute Change (bps)",
        ascending=False
    )
    .reset_index(drop=True)
)


# ==============================================================
# 14. TRANSITION CONTINUITY CHECK
# ==============================================================

def numerical_derivative(
    function,
    x,
    epsilon=1e-4
):
    """
    Central numerical derivative.
    """
    return (
        function(x + epsilon)
        - function(x - epsilon)
    ) / (2 * epsilon)


TRANSITION_CHECK = pd.DataFrame([
    {
        "Boundary":
            "Last liquid point",

        "Term":
            LAST_LIQUID,

        "Hybrid zero":
            hybrid_zero_curve(
                LAST_LIQUID
            ),

        "Reference zero":
            SPLINE_LEVEL_AT_LLP,

        "Level gap (bps)":
            (
                hybrid_zero_curve(
                    LAST_LIQUID
                )
                - SPLINE_LEVEL_AT_LLP
            ) * 10000,

        "Hybrid slope":
            numerical_derivative(
                hybrid_zero_curve,
                LAST_LIQUID
            ),

        "Reference slope":
            SPLINE_SLOPE_AT_LLP
    },

    {
        "Boundary":
            "Blend end",

        "Term":
            BLEND_END,

        "Hybrid zero":
            hybrid_zero_curve(
                BLEND_END
            ),

        "Reference zero":
            NS_LEVEL_AT_BLEND_END,

        "Level gap (bps)":
            (
                hybrid_zero_curve(
                    BLEND_END
                )
                - NS_LEVEL_AT_BLEND_END
            ) * 10000,

        "Hybrid slope":
            numerical_derivative(
                hybrid_zero_curve,
                BLEND_END
            ),

        "Reference slope":
            NS_SLOPE_AT_BLEND_END
    }
])


# ==============================================================
# 15. BASIC DISCOUNT-FACTOR VALIDATION
# ==============================================================

DF_POSITIVE = np.all(
    FINAL_DF > 0
)

# With this positive-yield example the DF curve should decrease.
DF_MONOTONIC_DECREASING = np.all(
    np.diff(
        FINAL_DF
    ) < 0
)


# ==============================================================
# 16. LIABILITY CASH-FLOW INPUT
# ==============================================================

# --------------------------------------------------------------
# Replace this illustrative cash-flow profile with your actual
# liability cash-flow vector from your liability engine.
# --------------------------------------------------------------
LIABILITY_TERMS = np.arange(
    1,
    61,
    dtype=float
)

# Illustrative pension-like liability profile.
LIABILITY_CF = (
    1_000_000
    * np.exp(
        -(
            (
                LIABILITY_TERMS
                - 25.0
            ) / 14.0
        ) ** 2
    )
    + 200_000
)


# ==============================================================
# 17. LIABILITY PV
# ==============================================================

def liability_pv(
    zero_curve_function,
    terms=LIABILITY_TERMS,
    cashflows=LIABILITY_CF
):
    """
    Present value of liability cash flows:

        PV = Sum_t CF(t) * DF(t)
    """
    zero = zero_curve_function(
        terms
    )

    df = discount_factor_from_zero(
        terms,
        zero
    )

    return np.sum(
        cashflows * df
    )


BASE_LIABILITY_PV = liability_pv(
    hybrid_zero_curve
)


# ==============================================================
# 18. CURVE BUMP FUNCTION
# ==============================================================

def parallel_bumped_curve(
    base_curve_function,
    bump
):
    """
    Return a new zero curve obtained by applying a parallel
    additive shock to every zero rate.

    Example:
        bump = 0.0001   -> +1 bp
        bump = 0.0025   -> +25 bps
    """
    def shocked_curve(term):

        return (
            base_curve_function(
                term
            )
            + bump
        )

    return shocked_curve


# ==============================================================
# 19. DURATION AND CONVEXITY
# ==============================================================

def duration_and_convexity(
    zero_curve_function,
    shock
):
    """
    Central finite-difference duration and convexity.

    Duration:

        D
        ~= [PV(-dy) - PV(+dy)]
           / [2 * PV0 * dy]

    Convexity:

        C
        ~= [PV(-dy) + PV(+dy) - 2*PV0]
           / [PV0 * dy^2]
    """
    pv0 = liability_pv(
        zero_curve_function
    )

    curve_up = parallel_bumped_curve(
        zero_curve_function,
        +shock
    )

    curve_down = parallel_bumped_curve(
        zero_curve_function,
        -shock
    )

    pv_up = liability_pv(
        curve_up
    )

    pv_down = liability_pv(
        curve_down
    )

    duration = (
        pv_down - pv_up
    ) / (
        2.0
        * pv0
        * shock
    )

    convexity = (
        pv_down
        + pv_up
        - 2.0 * pv0
    ) / (
        pv0
        * shock**2
    )

    return pd.Series({
        "PV Base":
            pv0,

        "PV + Shock":
            pv_up,

        "PV - Shock":
            pv_down,

        "Duration":
            duration,

        "Convexity":
            convexity
    })


SENSITIVITY_1BP = (
    duration_and_convexity(
        hybrid_zero_curve,
        shock=0.0001
    )
)

SENSITIVITY_25BP = (
    duration_and_convexity(
        hybrid_zero_curve,
        shock=0.0025
    )
)


# ==============================================================
# 20. LONG-END METHODOLOGY SENSITIVITY
# ==============================================================

def linear_flat_control_curve(term):
    """
    Simple control curve only.

    Inside observed range:
        linear interpolation

    Beyond 30Y:
        keep the final 30Y zero rate constant

    This is NOT proposed as the production curve.
    It is a methodology-sensitivity benchmark.
    """
    term = np.asarray(
        term,
        dtype=float
    )

    return np.interp(
        term,

        MARKET_TERMS,
        MARKET_ZERO,

        left=MARKET_ZERO[0],
        right=MARKET_ZERO[-1]
    )


CONTROL_PV = liability_pv(
    linear_flat_control_curve
)


METHODOLOGY_SENSITIVITY = pd.DataFrame([
    {
        "Curve":
            "Hybrid CS + transition + NS",

        "Liability PV":
            BASE_LIABILITY_PV,

        "Difference vs Hybrid":
            0.0,

        "Difference vs Hybrid (%)":
            0.0
    },

    {
        "Curve":
            "Linear + flat-zero control",

        "Liability PV":
            CONTROL_PV,

        "Difference vs Hybrid":
            CONTROL_PV
            - BASE_LIABILITY_PV,

        "Difference vs Hybrid (%)":
            (
                CONTROL_PV
                / BASE_LIABILITY_PV
                - 1.0
            ) * 100
    }
])

def main():
    # ==============================================================
    # 21. PRINT MODEL-VALIDATION REPORT
    # ==============================================================

    print("\n")
    print("=" * 70)
    print("HYBRID CURVE MODEL - CALIBRATION AND VALIDATION REPORT")
    print("=" * 70)


    print("\n1. BEST NELSON-SIEGEL PARAMETERS")
    print("-" * 70)

    print(
        pd.Series({
            "beta0": BETA0,
            "beta1": BETA1,
            "beta2": BETA2,
            "tau1": TAU1,
            "tau2": TAU2,
            "RMSE (bps)": RMSE_BPS
        }).to_string()
    )


    print("\n2. LIQUID NODE FIT")
    print("-" * 70)

    print(
        NODE_FIT_TABLE.to_string(
            index=False
        )
    )


    print("\n3. PARAMETER STABILITY - TOP 10 MULTI-START SOLUTIONS")
    print("-" * 70)

    print(
        STABILITY_TABLE
        .head(10)
        .to_string(
            index=False
        )
    )


    print("\n4. PARAMETER STABILITY - NEAR-BEST FITS")
    print("-" * 70)

    print(
        PARAMETER_STABILITY
        .to_string()
    )


    print("\n5. LONG-TERM ASYMPTOTE")
    print("-" * 70)

    print(
        ASYMPTOTE_TABLE
        .to_string(
            index=False
        )
    )


    print("\n6. FORWARD-RATE SMOOTHNESS")
    print("-" * 70)

    print(
        FORWARD_DIAGNOSTICS
        .to_string()
    )


    print("\nLargest 10 forward-rate changes:")
    print(
        FORWARD_JUMP_TABLE
        .head(10)
        .to_string(
            index=False
        )
    )


    print("\n7. TRANSITION CONTINUITY")
    print("-" * 70)

    print(
        TRANSITION_CHECK
        .to_string(
            index=False
        )
    )


    print("\n8. DISCOUNT-FACTOR CHECKS")
    print("-" * 70)

    print(
        "All discount factors positive:",
        DF_POSITIVE
    )

    print(
        "Discount factors monotonically decreasing:",
        DF_MONOTONIC_DECREASING
    )


    print("\n9. LIABILITY PV")
    print("-" * 70)

    print(
        "Base liability PV:",
        f"{BASE_LIABILITY_PV:,.2f}"
    )


    print("\n10. DURATION AND CONVEXITY - 1 bp")
    print("-" * 70)

    print(
        SENSITIVITY_1BP
        .to_string()
    )


    print("\n11. DURATION AND CONVEXITY - 25 bps")
    print("-" * 70)

    print(
        SENSITIVITY_25BP
        .to_string()
    )


    print("\n12. METHODOLOGY SENSITIVITY")
    print("-" * 70)

    print(
        METHODOLOGY_SENSITIVITY
        .to_string(
            index=False
        )
    )


    # ==============================================================
    # 22. EXPORT FINAL CURVE AND DIAGNOSTICS
    # ==============================================================

    FINAL_CURVE.to_csv(
        "hybrid_curve_1_to_100.csv",
        index=False
    )

    NODE_FIT_TABLE.to_csv(
        "ns_node_fit.csv",
        index=False
    )

    STABILITY_TABLE.drop(
        columns=[],
        errors="ignore"
    ).to_csv(
        "ns_multistart_stability.csv",
        index=False
    )

    ASYMPTOTE_TABLE.to_csv(
        "ns_asymptote_check.csv",
        index=False
    )

    TRANSITION_CHECK.to_csv(
        "transition_check.csv",
        index=False
    )

    FORWARD_JUMP_TABLE.to_csv(
        "forward_smoothness_check.csv",
        index=False
    )


    # ==============================================================
    # 23. PLOTS
    # ==============================================================

    # --------------------------------------------------------------
    # Plot 1 - Zero-rate curve
    # --------------------------------------------------------------
    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        CURVE_TERMS,
        FINAL_ZERO * 100,
        label="Hybrid zero curve"
    )

    plt.scatter(
        MARKET_TERMS,
        MARKET_ZERO * 100,
        label="Observed market nodes"
    )

    plt.axvline(
        LAST_LIQUID,
        linestyle="--",
        label="Last liquid point"
    )

    plt.axvline(
        BLEND_END,
        linestyle="--",
        label="End of transition"
    )

    plt.xlabel(
        "Maturity (years)"
    )

    plt.ylabel(
        "Zero rate (%)"
    )

    plt.title(
        "Hybrid zero curve: Cubic spline + transition + Nelson-Siegel"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "zero_curve.png",
        dpi=150
    )

    plt.show()


    # --------------------------------------------------------------
    # Plot 2 - Discount-factor curve
    # --------------------------------------------------------------
    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        CURVE_TERMS,
        FINAL_DF
    )

    plt.axvline(
        LAST_LIQUID,
        linestyle="--"
    )

    plt.axvline(
        BLEND_END,
        linestyle="--"
    )

    plt.xlabel(
        "Maturity (years)"
    )

    plt.ylabel(
        "Discount factor"
    )

    plt.title(
        "Discount-factor curve"
    )

    plt.tight_layout()

    plt.savefig(
        "discount_factor_curve.png",
        dpi=150
    )

    plt.show()


    # --------------------------------------------------------------
    # Plot 3 - One-year forward-rate curve
    # --------------------------------------------------------------
    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        CURVE_TERMS[1:],
        FINAL_FORWARD[1:] * 100
    )

    plt.axvline(
        LAST_LIQUID,
        linestyle="--"
    )

    plt.axvline(
        BLEND_END,
        linestyle="--"
    )

    plt.xlabel(
        "Maturity (years)"
    )

    plt.ylabel(
        "1-year forward rate (%)"
    )

    plt.title(
        "Implied one-year forward curve"
    )

    plt.tight_layout()

    plt.savefig(
        "forward_curve.png",
        dpi=150
    )

    plt.show()


    # ==============================================================
    # 24. FINAL OUTPUT PREVIEW
    # ==============================================================

    print("\n")
    print("=" * 70)
    print("FINAL HYBRID CURVE - FIRST 15 ROWS")
    print("=" * 70)

    print(
        FINAL_CURVE
        .head(15)
        .to_string(
            index=False
        )
    )


    print("\n")
    print("=" * 70)
    print("FINAL HYBRID CURVE - LAST 15 ROWS")
    print("=" * 70)

    print(
        FINAL_CURVE
        .tail(15)
        .to_string(
            index=False
        )
    )


    print("\nFiles written:")
    print("  hybrid_curve_1_to_100.csv")
    print("  ns_node_fit.csv")
    print("  ns_multistart_stability.csv")
    print("  ns_asymptote_check.csv")
    print("  transition_check.csv")
    print("  forward_smoothness_check.csv")
    print("  zero_curve.png")
    print("  discount_factor_curve.png")
    print("  forward_curve.png")
    
if __name__ == "__main__":
    main()