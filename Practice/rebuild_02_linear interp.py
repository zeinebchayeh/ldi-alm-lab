

TERMS=[1, 2, 3, 5, 7, 10, 20, 30]
ZEROS=[0.0114, 0.0149, 0.0176, 0.0222, 0.0254, 0.0274, 0.0308, 0.0335]


def linear_zero(t,terms=TERMS, zeros=ZEROS):

    if t<terms[0] or t>terms[-1]:
        raise ValueError(f'maturity {t} is outside [{terms[0]},{terms[-1]}]')
    if t in terms:
        return zeros[terms.index(t)]
    for i in range(len(terms)-1):
        t1,t2 =terms[i],terms[i+1]
        if t1<t<t2:
            z1,z2=zeros[i],zeros[i+1]
            w=(t-t1)/(t2-t1)
            return z1+w*(z2-z1)




#' checks (SOA teaching curve)' 
assert abs(linear_zero(5,TERMS,ZEROS) - 0.02220) < 1e-6
assert abs(linear_zero(12,TERMS,ZEROS) - 0.02808) < 1e-6
assert abs(linear_zero(13,TERMS,ZEROS) - 0.02842) < 1e-6
assert abs(linear_zero(14,TERMS,ZEROS) - 0.02876) < 1e-6          # round trip
assert abs(linear_zero(30,TERMS,ZEROS) - 0.0335) < 1e-5
try:
    linear_zero(40)
    raise AssertionError("40y should have been refused")
except ValueError:
    pass 
print("Rebuild 2: all checks passed")
