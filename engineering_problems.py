import numpy as np

PENALTY_FACTOR = 10000.0
EPS_H = 1e-4

def _inequality(g):
    return np.where(g > 0, g, 0.0)

def _equality(h):
    h_abs = np.abs(h)
    return np.where(h_abs > EPS_H, h_abs, 0.0)

def _sum_constraints(g, h):
    penalty = 0.0
    if g is not None:
        penalty += np.sum(_inequality(g))
    if h is not None:
        penalty += np.sum(_equality(h))
    return penalty * PENALTY_FACTOR

# ---------- 1. Full Rolling Element Bearing (Dynamic Capacity) ----------
def full_rolling_bearing_dynamic(x):
    lb = np.array([0.5*(30+10), 0.15*(30-10), 4, 0.515, 0.515, 0.4, 0.6, 0.3, 0.02, 0.6])
    ub = np.array([0.6*(30+10), 0.45*(30-10), 50, 0.6, 0.6, 0.5, 0.7, 0.4, 0.10, 0.85])
    x = np.clip(x, lb, ub).copy()
    x[2] = round(x[2])
    dm, db, z, fi, fo, kd_min, kd_max, mob, outer_f, w_lim = x
    z = int(z)

    t = 30.0 - 10.0 - 2.0*db
    num = ((30-10)/2 - 3*t/4)**2 + (30/2 - t/4 - db)**2 - (10/2 + t/4)**2
    den = 2 * ((30-10)/2 - 3*t/4) * (30/2 - t/4 - db)
    cos_val = np.clip(num/den, -1.0, 1.0)
    asm_angle = 2*np.pi - 2*np.arccos(cos_val)

    g = np.zeros(9)
    g[0] = z - 1.0 - asm_angle / (2*np.arcsin(db/dm))
    g[1] = kd_min*(30-10) - 2*db
    g[2] = 2*db - kd_max*(30-10)
    g[3] = db - w_lim*9.0
    g[4] = 0.5*(30+10) - dm
    g[5] = dm - (0.5+mob)*(30+10)
    g[6] = outer_f*db - 0.5*(30 - dm - db)
    g[7] = 0.515 - fi
    g[8] = 0.515 - fo

    c = db*np.cos(0.0)/dm
    gf = 1.04 * ((1-c)/(1+c))**1.72 * ((fi*(2*fo-1)) / (fo*(2*fi-1)))**0.41
    fc = 37.914 * (1 + gf**(10/3))**(-0.3) * (c**0.3 * (1-c)**1.39 / (1+c)**(1/3)) * ((2*fi)/(2*fi-1))**0.41
    if db <= 25.4:
        cap = fc * z**(2/3) * db**1.8
    else:
        cap = 3.647 * fc * z**(2/3) * db**1.4
    return -cap + _sum_constraints(g, None)

full_rolling_bearing_dynamic.lb = np.array([0.5*(30+10), 0.15*(30-10), 4, 0.515, 0.515, 0.4, 0.6, 0.3, 0.02, 0.6])
full_rolling_bearing_dynamic.ub = np.array([0.6*(30+10), 0.45*(30-10), 50, 0.6, 0.6, 0.5, 0.7, 0.4, 0.10, 0.85])
full_rolling_bearing_dynamic.dim = 10

# ---------- 2. Haverly's Pooling ----------
def haverly_pooling(x):
    lb = np.array([0,0,0,0,0,0,0,0,0])
    ub = np.array([100,200,100,100,100,100,200,100,200])
    x = np.clip(x, lb, ub)
    g = np.array([x[8]*x[6] + 2*x[4] - 2.5*x[0],
                  x[8]*x[7] + 2*x[5] - 1.5*x[1]])
    h = np.array([x[6]+x[7] - x[2] - x[3],
                  x[0] - x[4] - x[6],
                  x[1] - x[5] - x[7],
                  x[8]*x[6] + x[8]*x[7] - 3*x[2] - x[3]])
    return -(9*x[0] + 15*x[1] - 6*x[2] - 16*x[3] - 10*(x[4]+x[5])) + _sum_constraints(g, h)

haverly_pooling.lb = np.array([0,0,0,0,0,0,0,0,0])
haverly_pooling.ub = np.array([100,200,100,100,100,100,200,100,200])
haverly_pooling.dim = 9

# ---------- 3. Heat Exchanger Network Case 1 ----------
def heat_exchanger_case1(x):
    lb = np.array([0,0,0,0,1000,0,100,100,100])
    ub = np.array([10,200,100,200,2e6,600,600,600,900])
    x = np.clip(x, lb, ub)
    h = np.array([
        200*x[0]*x[3] - x[2],
        200*x[1]*x[5] - x[4],
        x[2] - 10000*(x[6]-100),
        x[4] - 10000*(300 - x[6]),
        x[2] - 10000*(600 - x[7]),
        x[4] - 10000*(900 - x[8]),
        x[3]*np.log(np.abs(x[7]-100)+1e-8) - x[3]*np.log(np.abs(600-x[6])+1e-8) - x[7] + x[6] + 500,
        x[5]*np.log(np.abs(x[8]-x[6])+1e-8) - x[5]*np.log(600) - x[8] + x[6] + 600
    ])
    return 35*x[0]**0.6 + 35*x[1]**0.6 + _sum_constraints(None, h)

heat_exchanger_case1.lb = np.array([0,0,0,0,1000,0,100,100,100])
heat_exchanger_case1.ub = np.array([10,200,100,200,2e6,600,600,600,900])
heat_exchanger_case1.dim = 9

# ---------- 4. Heat Exchanger Network Case 2 ----------
def heat_exchanger_case2(x):
    lb = np.array([1e4,1e4,1e4,0,0,0,100,100,100,100,100])
    ub = np.array([0.819e6,1.131e6,2.05e6,0.05074,0.05074,0.05074,200,300,300,300,400])
    x = np.clip(x, lb, ub)
    eps_val = 1e-10
    h = np.array([
        x[0] - 1e4*(x[6]-100),
        x[1] - 1e4*(x[7]-x[6]),
        x[2] - 1e4*(500 - x[7]),
        x[0] - 1e4*(300 - x[8]),
        x[1] - 1e4*(400 - x[9]),
        x[2] - 1e4*(600 - x[10]),
        x[3]*np.log(np.abs(x[8]-100)+1e-8) - x[3]*np.log(np.abs(300-x[6])+1e-8) - x[8] - x[6] + 400,
        x[4]*np.log(np.abs(x[9]-x[6])+1e-8) - x[4]*np.log(np.abs(400-x[7])+1e-8) - x[9] + x[6] - x[7] + 400,
        x[5]*np.log(np.abs(x[10]-x[7])+1e-8) - x[5]*np.log(100) - x[10] + x[7] + 100
    ])
    term1 = (x[0]/(120.0 * (x[3] + eps_val)))**0.6
    term2 = (x[1]/(80.0 * (x[4] + eps_val)))**0.6
    term3 = (x[2]/(40.0 * (x[5] + eps_val)))**0.6
    return term1 + term2 + term3 + _sum_constraints(None, h)

heat_exchanger_case2.lb = np.array([1e4,1e4,1e4,0,0,0,100,100,100,100,100])
heat_exchanger_case2.ub = np.array([0.819e6,1.131e6,2.05e6,0.05074,0.05074,0.05074,200,300,300,300,400])
heat_exchanger_case2.dim = 11

# ---------- 5. Multi-Product Batch Plant ----------
def multi_product_batch(x):
    lb = np.array([0.51,0.51,0.51,250,250,250,6,4,40,10])
    ub = np.array([3.49,3.49,3.49,2500,2500,2500,20,16,700,450])
    x = np.clip(x, lb, ub)
    n1 = round(x[0]); n2 = round(x[1]); n3 = round(x[2])
    S = np.array([[2,3,4],[4,6,3]])
    T = np.array([[8,20,8],[16,4,4]])
    g = np.array([
        40000*x[6]/x[8] + 20000*x[7]/x[9] - 6000,
        S[0,0]*x[8] + S[1,0]*x[9] - x[3],
        S[0,1]*x[8] + S[1,1]*x[9] - x[4],
        S[0,2]*x[8] + S[1,2]*x[9] - x[5],
        T[0,0] - n1*x[6],
        T[0,1] - n2*x[6],
        T[0,2] - n3*x[6],
        T[1,0] - n1*x[7],
        T[1,1] - n2*x[7],
        T[1,2] - n3*x[7]
    ])
    return 250*(n1*x[3]**0.6 + n2*x[4]**0.6 + n3*x[5]**0.6) + _sum_constraints(g, None)

multi_product_batch.lb = np.array([0.51,0.51,0.51,250,250,250,6,4,40,10])
multi_product_batch.ub = np.array([3.49,3.49,3.49,2500,2500,2500,20,16,700,450])
multi_product_batch.dim = 10

# ---------- 6. Optimal Operation of Alkylation Unit ----------
def alkylation(x):
    lb = np.array([1000,0,2000,0,0,0,0])
    ub = np.array([2000,100,4000,100,100,20,200])
    x = np.clip(x, lb, ub)
    g = np.array([
        0.0059553571*x[5]**2*x[0] + 0.88392857*x[2] - 0.1175625*x[5]*x[0] - x[0],
        1.1088*x[0] + 0.1303533*x[0]*x[5] - 0.0066033*x[0]*x[5]**2 - x[2],
        6.66173269*x[5]**2 - 56.596669*x[3] + 172.39878*x[4] - 10000 - 191.20592*x[5],
        1.08702*x[5] - 0.03762*x[5]**2 + 0.32175*x[3] + 56.85075 - x[4],
        0.006198*x[6]*x[3]*x[2] + 2462.3121*x[1] - 25.125634*x[1]*x[3] - x[2]*x[3],
        161.18996*x[2]*x[3] + 5000*x[1]*x[3] - 489510*x[1] - x[2]*x[3]*x[6],
        0.33*x[6] + 44.333333 - x[4],
        0.022556*x[4] - 1 - 0.007595*x[6],
        0.00061*x[2] - 1 - 0.0005*x[0],
        0.819672*x[0] - x[2] + 0.819672,
        24500*x[1] - 250*x[1]*x[3] - x[2]*x[3],
        1020.4082*x[3]*x[1] + 1.2244898*x[2]*x[3] - 100000*x[1],
        6.25*x[0]*x[5] + 6.25*x[0] - 7.625*x[2] - 100000,
        1.22*x[2] - x[5]*x[0] - x[0] + 1
    ])
    return -(0.035*x[0]*x[5] + 1.715*x[0] + 10*x[1] + 4.0565*x[2] - 0.063*x[2]*x[4]) + _sum_constraints(g, None)

alkylation.lb = np.array([1000,0,2000,0,0,0,0])
alkylation.ub = np.array([2000,100,4000,100,100,20,200])
alkylation.dim = 7