


import math

def df_from_zero(t,z):
    '''Discount factor from annual-compounded zero rate : DF=(1+z)^-t'''
    return (1+z)**(-t)
def zero_from_df(t,df):
    "Annual-compounded zero rate from a discount factor : z=DF^-(1/t)-1"
    return df**(-1/t)-1
def forward(t1,t2,df1,df2):
    "Annual-compounded forward rate between t1 and t2 : F(t1,t2)=(df1/df2)^(1/(t2-t1))-1"
    return (df1/df2)**(1/(t2-t1))-1
# --- checks (SOA teaching curve) ---
assert abs(df_from_zero(1, 0.0114) - 0.988728) < 1e-6
assert abs(df_from_zero(4, 0.0199) - 0.924208) < 1e-6
assert abs(zero_from_df(4, 0.924208) - 0.0199) < 1e-6          # round trip
assert abs(forward(3, 4, 0.949005, 0.924208) - 0.026831) < 1e-5
print("Rebuild 1: all checks passed")