CF    = [50, 60, 70, 80, 90, 100, 100, 90, 80, 70]          # Ex1 cash flows, years 1..10
ZEROS = [0.048, 0.045, 0.0435, 0.0433, 0.043, 0.0435, 0.044, 0.0445, 0.045, 0.0455]



def PV(CF,ZEROS):
    """PV=Sum of CF(t)*(1+z)^-t, t=1..n"""
    Total=0
    for i in range(len(CF)):
        t=i+1
        Total=Total+CF[i]*(1+ZEROS[i])**(-t)
    return Total

def macaulay(CF, ZEROS):
    """Sum of t * PV(t) / PV : When, on average, is the money paid?"""
    Mac=0
    for i in range(len(CF)):
            t=i+1
            Mac=Mac+t*CF[i]*(1+ZEROS[i])**(-t)
    return Mac/PV(CF,ZEROS)

def duration_on_curve(CF,ZEROS):
    """D = sum of t * PV(t) / (1+z(t)) / PV   (sensitivity to a parallel shift :By how much % does the PV fall if every rate rises by 1%?)"""
    Dur=0
    for i in range(len(CF)):
            t=i+1
            Dur=Dur+t*CF[i]*(1+ZEROS[i])**(-t-1)
    return Dur/PV(CF,ZEROS)


def convexity_on_curve(CF, ZEROS):
    """C = sum of t(t+1) * PV(t) / (1+z(t))^2 / PV"""
    Con=0
    for i in range(len(CF)):
        t=i+1
        Con=Con+t*(1+t)*CF[i]*(1+ZEROS[i])**(-t-2)
    return Con/PV(CF,ZEROS)

def dv01(CF, ZEROS):
    """DV01 = PV(today) - PV(every zero rate + 1 bp)   (money lost for +1 bp)"""

    Shifted=[z+0.0001 for z in ZEROS]
    return (PV(CF, ZEROS)-PV(CF, Shifted))

print("dv01 =",dv01(CF,ZEROS))


assert abs(PV(CF, ZEROS) - 618.3511) < 1e-3
assert abs(macaulay(CF, ZEROS) - 5.50007) < 1e-4
assert abs(duration_on_curve(CF, ZEROS) - 5.26703) < 1e-4
assert abs(convexity_on_curve(CF, ZEROS) - 39.2193) < 1e-3
assert abs(dv01(CF, ZEROS) - 0.32557) < 1e-4
# validator check: DV01 by bump vs DV01 from duration, D x PV x 0.0001
assert abs(dv01(CF, ZEROS) - duration_on_curve(CF, ZEROS) * PV(CF, ZEROS) * 1e-4) < 2e-4
print("Rebuild 3 + convexity + DV01: all checks passed")



def PV_Shift(CF,ZEROS,s=0.0):
     """PV with every zero rate shifted by s (parallel bump)."""
     Shift=[z+s for z in ZEROS]
     return PV(CF, Shift)
     

def callable_value ( CF, ZEROS, s=0.0, cap=625):
     """Value capped at 625: when rates fall, the 'issuer' repays at 625."""
     return min(PV_Shift(CF,ZEROS,s),cap)
     
fixed = lambda s: PV_Shift(CF, ZEROS, s) # other way to define a function
capped = lambda s: callable_value(CF, ZEROS, s)

def effective_duration(Value_fn, h):
    """[V(-h) - V(+h)] / (2 h V(0)) : value_fn is a function of the shift s"""
    
    return (Value_fn(-h)- Value_fn(h))/(2*h*Value_fn(0))

def effective_convexity(Value_fn, h):
    """[V(+h) + V(-h) - 2 V(0)] / (h^2 V(0))"""

    return (Value_fn(-h)+ Value_fn(h)-2*Value_fn(0))/(h**2*Value_fn(0))

def pv_variation_taylor(value_fn, shock, h=1e-4):
    """Taylor estimate of the PV change for a shock, with D and C measured at a small bump h."""
    D = effective_duration(value_fn, h)
    C = effective_convexity(value_fn, h)
    V0 = value_fn(0)
    return -D * V0 * shock + 0.5 * C * V0 * shock**2

for name, f in [("fixed", fixed), ("capped", capped)]:
    est = pv_variation_taylor(f, -0.01)
    true = f(-0.01) - f(0)
    print(f"{name}: Taylor {est:.2f}  vs  true {true:.2f}")

# fixed cash flows: effective = analytic (Rebuild 3)
assert abs(effective_duration(fixed, 1e-4) - 5.26703) < 1e-4
assert abs(effective_convexity(fixed, 1e-4) - 39.219) < 1e-2
# callable, bump 1%: the cap binds when rates fall
assert abs(effective_duration(capped, 0.01) - 3.0760) < 1e-3
assert effective_convexity(capped, 0.01) < 0 
print(f'Effective convexity of the callable bond: {effective_convexity(capped, 0.01):.2f}')         # negative convexity: about -400
print(f'Effective convexity of the callable bond: {effective_convexity(capped, 0.0001):.2f}') 
print(f'callable PV at +1%: {capped(0.01):.2f}, at -1%: {capped(-0.01):.2f}, at 0%: {capped(0):.2f}')
print("Rebuild 3b: all checks passed")