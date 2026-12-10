"""
ANN-HHO on CIGRE LV Topology-3 (digital-twin VSC setpoint problem).

The model, scenarios, objective, constraints, variable limits and the PSO/HHO
reference implementations are taken unchanged from the implementation of the
published digital-twin study (notebook HHO_PSO_Sensitivity_Analysis.ipynb, cell 3).
Only the evaluation counter and the ANN-HHO trial function are added here.
"""
import os
import sys
import json
import math
import time
import random
import gc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'model')
RESULTS_DIR = os.path.join(HERE, 'results')
FIG_DIR = os.path.join(HERE, 'figures')

# the PyDAE model reads xy_0.json and build/*.npz relative to the working directory
os.chdir(MODEL_DIR)
for _d in (HERE, MODEL_DIR):           # keep this folder importable after chdir
    if _d not in sys.path:
        sys.path.insert(0, _d)

import cigre_eu_lv_acdc
import cigre_eu_lv_acdc_tools as tools

# ── constants (identical to the DT study) ──────────────────────────────────
EXCEL_FILE = './cigre_lv.xlsx'
CASE       = 'Case 3'                       # design scenario = Load Scenario-4
SCENARIOS  = {'Scenario-1': 'Case 0', 'Scenario-2': 'Case 1',
              'Scenario-3': 'Case 2', 'Scenario-4': 'Case 3'}

params_0 = {
    "K_xif":      0.01,
    'e_ao_m_MV0': 1.04 * 11547.00,
    'e_bo_m_MV0': 1.04 * 11547.00,
    'e_co_m_MV0': 1.04 * 11547.00,
}

vscs = [
    {'bus_ac':'R01','bus_dc':'S01','K_acdc':1e6,'name':'R01','S_max':150e3,'p_pu':-1},
    {'bus_ac':'R10','bus_dc':'S10','K_acdc':1e6,'name':'R10','S_max':50e3, 'p_pu': 1},
    {'bus_ac':'R14','bus_dc':'S14','K_acdc':1e6,'name':'R14','S_max':20e3, 'p_pu': 1},
    {'bus_ac':'I02','bus_dc':'H02','K_acdc':1e6,'name':'I02','S_max':50e3, 'p_pu': 0.5},
    {'bus_ac':'C01','bus_dc':'D01','K_acdc':1e6,'name':'C01','S_max':150e3,'p_pu':-1},
    {'bus_ac':'C09','bus_dc':'D09','K_acdc':1e6,'name':'C09','S_max':20e3, 'p_pu': 0.5},
    {'bus_ac':'C11','bus_dc':'D11','K_acdc':1e6,'name':'C11','S_max':50e3, 'p_pu': 1},
    {'bus_ac':'C16','bus_dc':'D16','K_acdc':1e6,'name':'C16','S_max':20e3, 'p_pu': 1},
]

N_vsc    = len(vscs)
V_base   = 400.0 / np.sqrt(3)
bounds   = [(-1, 1), (-0.4, 0.4)] * N_vsc
phase_limits    = {'R01': 500e3/690, 'I01': 160e3/690, 'C01': 300e3/690}
monitored_buses = ['R01','R11','R15','R16','R17','R18',
                   'I02','C01','C12','C13','C14','C17','C18','C19','C20']
voltage_penalty = 1e12
current_penalty = 1e12
V_min, V_max    = 0.95, 1.05
POP, ITERS      = 2, 20                     # compact setting used in the DT study

# Base Case: default active-power setpoints p_pu with Q = 0, evaluated with the
# converter droop control active (stored under the key 'Uncoord.' in results/)
X_UNCOORD = np.array([v for vsc in vscs for v in (vsc['p_pu'], 0.0)])

N_EVALS = 0                                 # counts 24-h digital-twin evaluations


# ── original DT functions (unchanged except for the evaluation counter) ────
def levy(dim):
    beta = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = 0.01 * np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return np.divide(u, np.power(np.abs(v), 1 / beta))

def make_fresh_model(excel_file, case, params_0, vscs):
    model = cigre_eu_lv_acdc.model()
    for attempt in range(5):        # parallel runs may read the workbook at the same time
        try:
            load = tools.loads()    # fresh object: a failed read must not leave partial data
            load.case = case
            load.read(excel_file)
            break
        except Exception:
            time.sleep(1 + attempt)
    params = params_0.copy()
    for vsc in vscs:
        params[f'K_acdc_{vsc["bus_ac"]}'] = vsc['K_acdc']
    return model, load, params

def evaluate_24h(x, model, params, vscs, load,
                 V_base, V_min, V_max, phase_limits,
                 voltage_penalty, current_penalty,
                 monitored_buses, sub_steps=5):
    global N_EVALS
    N_EVALS += 1
    params = params.copy()
    Dt_large = 3600
    for i, vsc in enumerate(vscs):
        p = x[2 * i] * vsc['S_max']
        q = x[2 * i + 1] * vsc['S_max']
        params.update({
            f'p_vsc_a_ref_{vsc["name"]}': p / 3,
            f'p_vsc_b_ref_{vsc["name"]}': p / 3,
            f'p_vsc_c_ref_{vsc["name"]}': p / 3,
            f'q_vsc_a_{vsc["name"]}': q / 3,
            f'q_vsc_b_{vsc["name"]}': q / 3,
            f'q_vsc_c_{vsc["name"]}': q / 3,
        })
    total_p = 0
    max_voltage_viol = 0
    max_current_viol = 0
    valid_hours = 0
    phase_violations = np.zeros(9)
    try:
        load.set_loads(0, params)
        if not model.ini(params, 'xy_0.json'):
            raise RuntimeError("Model init failed")
        for hour in range(24):
            hour_v_viol = 0
            hour_c_viol = 0
            hour_power = 0
            evals = 0
            load.set_loads(hour, params)
            for substep in range(sub_steps + 1):
                t = hour * 3600 + substep * (Dt_large / sub_steps)
                try:
                    model.Dt = Dt_large / sub_steps
                    model.run(t, params)
                    v_viol = 0
                    for bus in monitored_buses:
                        for ph in ['a', 'b', 'c']:
                            v = model.get_value(f'v_{ph}nm_{bus}')
                            if v is None:
                                continue
                            v_pu = abs(v) / V_base
                            v_viol += (max(0, v_pu - V_max) ** 2 +
                                       max(0, V_min - v_pu) ** 2)
                    idx = 0
                    for area in ['R01', 'I01', 'C01']:
                        for ph in [0, 1, 2]:
                            i_r = model.get_value(f'i_t_MV0_{area}_2_{ph}_r')
                            i_i = model.get_value(f'i_t_MV0_{area}_2_{ph}_i')
                            if i_r is None or i_i is None:
                                idx += 1
                                continue
                            current = np.hypot(i_r, i_i)
                            viol = max(0, current - phase_limits[area])
                            phase_violations[idx] = max(phase_violations[idx], viol)
                            idx += 1
                    hour_v_viol = max(hour_v_viol, v_viol)
                    hour_c_viol = max(hour_c_viol, float(np.sum(phase_violations)))
                    p_MV0 = model.get_value('p_MV0')
                    if p_MV0 is not None:
                        hour_power += p_MV0
                        evals += 1
                except Exception:
                    continue
            if evals > 0:
                total_p += hour_power / evals
                max_voltage_viol = max(max_voltage_viol, hour_v_viol)
                max_current_viol = max(max_current_viol, hour_c_viol)
                valid_hours += 1
    except Exception:
        return {'score': np.inf, 'avg_p_MV0': np.inf,
                'max_voltage_violation': np.inf,
                'max_current_violation': np.inf,
                'phase_violations': [np.inf] * 9}
    avg_p = total_p / valid_hours if valid_hours > 0 else np.inf
    score = avg_p + voltage_penalty * max_voltage_viol + current_penalty * max_current_viol
    return {'score': float(score), 'avg_p_MV0': float(avg_p),
            'max_voltage_violation': float(max_voltage_viol),
            'max_current_violation': float(max_current_viol),
            'phase_violations': phase_violations.tolist()}

def run_hho_trial(model, params, vscs, load,
                  V_base, V_min, V_max, phase_limits,
                  voltage_penalty, current_penalty,
                  monitored_buses, bounds, num_hawks, max_iter, N_vsc):
    kw = dict(model=model, params=params, vscs=vscs, load=load,
              V_base=V_base, V_min=V_min, V_max=V_max,
              phase_limits=phase_limits, voltage_penalty=voltage_penalty,
              current_penalty=current_penalty, monitored_buses=monitored_buses)
    hawks = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds],
                               size=(num_hawks, 2 * N_vsc))
    rabbit_location = hawks[0].copy()
    rabbit_energy = np.inf
    best_result = None
    converged_iter = max_iter
    iter_scores, iter_power, iter_vviol, iter_cviol = [], [], [], []
    for i in range(num_hawks):
        res = evaluate_24h(hawks[i], **kw)
        if res['score'] < rabbit_energy:
            rabbit_energy = res['score']
            rabbit_location = hawks[i].copy()
            best_result = res
    for t in range(max_iter):
        E1 = 2 * (1 - t / max_iter)
        for i in range(num_hawks):
            E0 = 2 * random.random() - 1
            escaping_energy = E1 * E0
            if abs(escaping_energy) >= 1:
                if random.random() < 0.5:
                    rand_idx = math.floor(num_hawks * random.random())
                    X_rand = hawks[rand_idx]
                    hawks[i] = (X_rand - random.random() *
                                abs(X_rand - 2 * random.random() * hawks[i]))
                else:
                    hawks[i] = (
                        (rabbit_location - np.mean(hawks, axis=0)) -
                        random.random() * (
                            np.array([b[1] - b[0] for b in bounds]) *
                            random.random() + np.array([b[0] for b in bounds])))
            else:
                r = random.random()
                jump = 2 * (1 - random.random())
                if r >= 0.5 and abs(escaping_energy) >= 0.5:
                    hawks[i] = ((rabbit_location - hawks[i]) - escaping_energy *
                                abs(jump * rabbit_location - hawks[i]))
                elif r >= 0.5 and abs(escaping_energy) < 0.5:
                    hawks[i] = (rabbit_location - escaping_energy *
                                abs(rabbit_location - hawks[i]))
                elif r < 0.5 and abs(escaping_energy) >= 0.5:
                    X1 = (rabbit_location - escaping_energy *
                          abs(jump * rabbit_location - hawks[i]))
                    X2 = (X1 + np.multiply(np.random.randn(2 * N_vsc), levy(2 * N_vsc)))
                    r_cur = evaluate_24h(hawks[i], **kw)
                    r1 = evaluate_24h(X1, **kw)
                    r2 = evaluate_24h(X2, **kw)
                    if r1['score'] < r_cur['score']:
                        hawks[i] = X1
                    elif r2['score'] < r_cur['score']:
                        hawks[i] = X2
                else:
                    mean_h = np.mean(hawks, axis=0)
                    X1 = (rabbit_location - escaping_energy *
                          abs(jump * rabbit_location - mean_h))
                    X2 = (X1 + np.multiply(np.random.randn(2 * N_vsc), levy(2 * N_vsc)))
                    r_cur = evaluate_24h(hawks[i], **kw)
                    r1 = evaluate_24h(X1, **kw)
                    r2 = evaluate_24h(X2, **kw)
                    if r1['score'] < r_cur['score']:
                        hawks[i] = X1
                    elif r2['score'] < r_cur['score']:
                        hawks[i] = X2
            hawks[i] = np.clip(hawks[i], [b[0] for b in bounds], [b[1] for b in bounds])
            res = evaluate_24h(hawks[i], **kw)
            if res['score'] < rabbit_energy:
                rabbit_energy = res['score']
                rabbit_location = hawks[i].copy()
                best_result = res
        iter_scores.append(float(rabbit_energy))
        iter_power.append(float(best_result['avg_p_MV0'] / 1000))
        iter_vviol.append(float(best_result['max_voltage_violation']))
        iter_cviol.append(float(best_result['max_current_violation']))
        if (best_result['max_voltage_violation'] == 0 and
                best_result['max_current_violation'] == 0 and
                converged_iter == max_iter):
            converged_iter = t + 1
    return {'final_power_kw': float(best_result['avg_p_MV0'] / 1000),
            'final_score': float(rabbit_energy),
            'converged_iter': converged_iter,
            'max_voltage_violation': float(best_result['max_voltage_violation']),
            'max_current_violation': float(best_result['max_current_violation']),
            'iter_scores': iter_scores, 'iter_power_kw': iter_power,
            'iter_vviol': iter_vviol, 'iter_cviol': iter_cviol,
            'x_best': rabbit_location.tolist()}

def run_pso_trial(model, params, vscs, load,
                  V_base, V_min, V_max, phase_limits,
                  voltage_penalty, current_penalty,
                  monitored_buses, bounds, num_particles, max_iter, N_vsc,
                  w=0.85, c1=1.3, c2=1.3):
    kw = dict(model=model, params=params, vscs=vscs, load=load,
              V_base=V_base, V_min=V_min, V_max=V_max,
              phase_limits=phase_limits, voltage_penalty=voltage_penalty,
              current_penalty=current_penalty, monitored_buses=monitored_buses)
    particles = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds],
                                   size=(num_particles, 2 * N_vsc))
    velocities = np.zeros_like(particles)
    pbest_pos = particles.copy()
    pbest_scores = np.full(num_particles, np.inf)
    gbest_pos = particles[0].copy()
    gbest_score = np.inf
    gbest_result = None
    converged_iter = max_iter
    iter_scores, iter_power, iter_vviol, iter_cviol = [], [], [], []
    for i in range(num_particles):
        res = evaluate_24h(particles[i], **kw)
        if res['score'] < pbest_scores[i]:
            pbest_scores[i] = res['score']
            pbest_pos[i] = particles[i].copy()
        if res['score'] < gbest_score:
            gbest_score = res['score']
            gbest_pos = particles[i].copy()
            gbest_result = res
    for t in range(max_iter):
        r1 = np.random.random((num_particles, 2 * N_vsc))
        r2 = np.random.random((num_particles, 2 * N_vsc))
        velocities = (w * velocities
                      + c1 * r1 * (pbest_pos - particles)
                      + c2 * r2 * (gbest_pos - particles))
        particles = np.clip(particles + velocities,
                            [b[0] for b in bounds], [b[1] for b in bounds])
        for i in range(num_particles):
            res = evaluate_24h(particles[i], **kw)
            if res['score'] < pbest_scores[i]:
                pbest_scores[i] = res['score']
                pbest_pos[i] = particles[i].copy()
            if res['score'] < gbest_score:
                gbest_score = res['score']
                gbest_pos = particles[i].copy()
                gbest_result = res
        iter_scores.append(float(gbest_score))
        iter_power.append(float(gbest_result['avg_p_MV0'] / 1000))
        iter_vviol.append(float(gbest_result['max_voltage_violation']))
        iter_cviol.append(float(gbest_result['max_current_violation']))
        if (gbest_result['max_voltage_violation'] == 0 and
                gbest_result['max_current_violation'] == 0 and
                converged_iter == max_iter):
            converged_iter = t + 1
    return {'final_power_kw': float(gbest_result['avg_p_MV0'] / 1000),
            'final_score': float(gbest_score),
            'converged_iter': converged_iter,
            'max_voltage_violation': float(gbest_result['max_voltage_violation']),
            'max_current_violation': float(gbest_result['max_current_violation']),
            'iter_scores': iter_scores, 'iter_power_kw': iter_power,
            'iter_vviol': iter_vviol, 'iter_cviol': iter_cviol,
            'x_best': gbest_pos.tolist()}


# ── ANN-HHO ────────────────────────────────────────────────────────────────
# The hawks are the weights W of a small ANN; the ANN maps a static descriptor
# of each VSC to its (P, Q) setpoint, so the result is still ONE fixed 16-element
# setpoint vector inside the same limits (P in [-1, 1] pu, Q in [-0.4, 0.4] pu).
# Structure 4-H-2 with tanh units, shared by the eight VSCs (four inputs, as the
# ANN controller of the published ANN-HHO study).
ANN_IN, ANN_H, ANN_OUT = 4, 4, 2
ANN_DIM = ANN_IN * ANN_H + ANN_H + ANN_H * ANN_OUT + ANN_OUT
W_BOUNDS = (-2.0, 2.0)

def ann_features(model, params, load):
    """Static per-VSC descriptors from the Base-Case 24-h run of the design
    scenario (the setpoint-problem analogue of the inputs V_bus, I_bus, P_ref, Q_ref
    of the ANN controller in the published ANN-HHO study):
      1. minimum phase-voltage magnitude at the VSC AC bus (pu)
      2. maximum feeder-head phase current of its area / limit
      3. VSC rating S_max / 150 kVA
      4. default active-power setpoint p_pu
    Each column is standardised over the eight VSCs."""
    x = X_UNCOORD
    prm = params.copy()
    for i, vsc in enumerate(vscs):
        p, q = x[2*i]*vsc['S_max'], x[2*i+1]*vsc['S_max']
        for ph in 'abc':
            prm[f'p_vsc_{ph}_ref_{vsc["name"]}'] = p/3
            prm[f'q_vsc_{ph}_{vsc["name"]}'] = q/3
    area_of = {'R': 'R01', 'I': 'I01', 'C': 'C01'}
    vmin = {vsc['bus_ac']: np.inf for vsc in vscs}
    imax = {a: 0.0 for a in area_of.values()}
    load.set_loads(0, prm)
    model.ini(prm, 'xy_0.json')
    for hour in range(24):
        load.set_loads(hour, prm)
        for s in range(6):
            model.Dt = 3600/5
            model.run(hour*3600 + s*3600/5, prm)
            for vsc in vscs:
                b = vsc['bus_ac']
                vs = [model.get_value(f'v_{ph}nm_{b}') for ph in 'abc']
                v = min(abs(u) for u in vs if u is not None)/V_base
                vmin[b] = min(vmin[b], v)
            for a in imax:
                for ph in range(3):
                    i_m = np.hypot(model.get_value(f'i_t_MV0_{a}_2_{ph}_r'),
                                   model.get_value(f'i_t_MV0_{a}_2_{ph}_i'))
                    imax[a] = max(imax[a], i_m/phase_limits[a])
    raw = np.array([[vmin[v['bus_ac']], imax[area_of[v['bus_ac'][0]]],
                     v['S_max']/150e3, v['p_pu']] for v in vscs])
    z = (raw - raw.mean(0))/(raw.std(0) + 1e-12)
    return raw, z

def ann_decode(W, feats):
    """ANN weights -> 16-element setpoint vector x (same ordering as PSO/HHO)."""
    k = 0
    W1 = W[k:k+ANN_IN*ANN_H].reshape(ANN_H, ANN_IN); k += ANN_IN*ANN_H
    b1 = W[k:k+ANN_H];                               k += ANN_H
    W2 = W[k:k+ANN_H*ANN_OUT].reshape(ANN_OUT, ANN_H); k += ANN_H*ANN_OUT
    b2 = W[k:k+ANN_OUT]
    h = np.tanh(feats @ W1.T + b1)
    o = np.tanh(h @ W2.T + b2)                       # in (-1, 1)
    x = np.empty(2*N_vsc)
    x[0::2] = o[:, 0] * bounds[0][1]                 # P in (-1, 1) pu
    x[1::2] = o[:, 1] * bounds[1][1]                 # Q in (-0.4, 0.4) pu
    return x

def run_ann_hho_trial(model, params, vscs, load,
                      V_base, V_min, V_max, phase_limits,
                      voltage_penalty, current_penalty,
                      monitored_buses, num_hawks, max_iter, feats,
                      kappa=0.44, df_th=0.05, eta_G=0.6,
                      lam=1e12, eps=0.01, mu=1e-4, w_floor=0.05, c_grad=0.05):
    """HHO with the three ANN-HHO enhancements of the published ANN-HHO study
    (Electric Power Systems Research):
       (i) variance-based adaptive weights alpha, beta, gamma,
       (ii) ANN-weight-normalised constraint penalty Omega = lam*viol/(||W||+eps),
       (iii) gradient-informed energy boosting E_boost = E_base * B(t).
    All HHO phases are kept as in run_hho_trial; only E is replaced by E_boost.
    Reported quantities (score, power, violations) are the unchanged DT score."""
    kw = dict(model=model, params=params, vscs=vscs, load=load,
              V_base=V_base, V_min=V_min, V_max=V_max,
              phase_limits=phase_limits, voltage_penalty=voltage_penalty,
              current_penalty=current_penalty, monitored_buses=monitored_buses)
    lb = np.full(ANN_DIM, W_BOUNDS[0]); ub = np.full(ANN_DIM, W_BOUNDS[1])
    dim = ANN_DIM

    def ev(W):
        return evaluate_24h(ann_decode(W, feats), **kw)

    def comps(res):
        return np.array([res['avg_p_MV0']/1000, res['max_voltage_violation'],
                         res['max_current_violation']])

    def fitness(c, W, wts):
        a, b, g = wts
        omega = lam*(b*c[1] + g*c[2])/(np.linalg.norm(W) + eps)
        return a*c[0] + omega + mu*float(W @ W)

    def adaptive_weights(C):
        # variance of each objective component over the hawks, made scale-free
        s = np.array([np.var(C[:, k]/(np.mean(np.abs(C[:, k])) + 1e-300))
                      for k in range(3)])
        w = np.full(3, 1/3) if s.sum() == 0 else s/s.sum()
        w = np.maximum(w, w_floor)
        return w/w.sum()

    hawks = np.random.uniform(lb, ub, size=(num_hawks, dim))
    C = np.zeros((num_hawks, 3))
    rabbit_location, rabbit_c, best_result = hawks[0].copy(), None, None
    for i in range(num_hawks):
        res = ev(hawks[i]); C[i] = comps(res)
        if best_result is None or res['score'] < best_result['score']:
            rabbit_location, rabbit_c, best_result = hawks[i].copy(), C[i].copy(), res
    converged_iter = max_iter
    iter_scores, iter_power, iter_vviol, iter_cviol = [], [], [], []
    hist_B, hist_G, hist_df, hist_w = [], [], [], []

    for t in range(max_iter):
        wts = adaptive_weights(C)
        F = np.array([fitness(C[i], hawks[i], wts) for i in range(num_hawks)])
        F_rab = fitness(rabbit_c, rabbit_location, wts)
        # population diversity of the fitness
        d_f = float(np.std(F)/(abs(np.mean(F)) + 1e-300))
        # gradient norm at the rabbit, one random-direction finite difference
        d = np.random.randn(dim); d /= np.linalg.norm(d)
        Wp = np.clip(rabbit_location + c_grad*(ub - lb)*d, lb, ub)
        Fp = fitness(comps(ev(Wp)), Wp, wts)
        g_norm = abs(Fp - F_rab)/(np.linalg.norm(Wp - rabbit_location) + 1e-300) \
                 * math.sqrt(dim)/(abs(F_rab) + 1e-300)
        G = g_norm/(1 + g_norm)
        B = 1 + kappa*max(0.0, (df_th - d_f)/df_th)*(1 - eta_G*G)
        hist_B.append(float(B)); hist_G.append(float(G))
        hist_df.append(d_f); hist_w.append(wts.tolist())

        E1 = 2 * (1 - t / max_iter)
        for i in range(num_hawks):
            E0 = 2 * random.random() - 1
            escaping_energy = E1 * E0 * B                     # E_boost
            if abs(escaping_energy) >= 1:
                if random.random() < 0.5:
                    rand_idx = math.floor(num_hawks * random.random())
                    X_rand = hawks[rand_idx]
                    hawks[i] = (X_rand - random.random() *
                                abs(X_rand - 2 * random.random() * hawks[i]))
                else:
                    hawks[i] = ((rabbit_location - np.mean(hawks, axis=0)) -
                                random.random() * ((ub - lb) * random.random() + lb))
            else:
                r = random.random()
                jump = 2 * (1 - random.random())
                if r >= 0.5 and abs(escaping_energy) >= 0.5:
                    hawks[i] = ((rabbit_location - hawks[i]) - escaping_energy *
                                abs(jump * rabbit_location - hawks[i]))
                elif r >= 0.5 and abs(escaping_energy) < 0.5:
                    hawks[i] = (rabbit_location - escaping_energy *
                                abs(rabbit_location - hawks[i]))
                else:
                    ref = hawks[i] if abs(escaping_energy) >= 0.5 else np.mean(hawks, axis=0)
                    X1 = (rabbit_location - escaping_energy *
                          abs(jump * rabbit_location - ref))
                    X2 = X1 + np.multiply(np.random.randn(dim), levy(dim))
                    X1 = np.clip(X1, lb, ub); X2 = np.clip(X2, lb, ub)
                    f_cur = fitness(comps(ev(hawks[i])), hawks[i], wts)
                    f1 = fitness(comps(ev(X1)), X1, wts)
                    f2 = fitness(comps(ev(X2)), X2, wts)
                    if f1 < f_cur:
                        hawks[i] = X1
                    elif f2 < f_cur:
                        hawks[i] = X2
            hawks[i] = np.clip(hawks[i], lb, ub)
            res = ev(hawks[i]); C[i] = comps(res)
            if fitness(C[i], hawks[i], wts) < fitness(rabbit_c, rabbit_location, wts):
                rabbit_location, rabbit_c, best_result = hawks[i].copy(), C[i].copy(), res
        iter_scores.append(float(best_result['score']))
        iter_power.append(float(best_result['avg_p_MV0'] / 1000))
        iter_vviol.append(float(best_result['max_voltage_violation']))
        iter_cviol.append(float(best_result['max_current_violation']))
        if (best_result['max_voltage_violation'] == 0 and
                best_result['max_current_violation'] == 0 and
                converged_iter == max_iter):
            converged_iter = t + 1
    return {'final_power_kw': float(best_result['avg_p_MV0'] / 1000),
            'final_score': float(best_result['score']),
            'converged_iter': converged_iter,
            'max_voltage_violation': float(best_result['max_voltage_violation']),
            'max_current_violation': float(best_result['max_current_violation']),
            'iter_scores': iter_scores, 'iter_power_kw': iter_power,
            'iter_vviol': iter_vviol, 'iter_cviol': iter_cviol,
            'hist_B': hist_B, 'hist_G': hist_G, 'hist_df': hist_df, 'hist_w': hist_w,
            'W_best': rabbit_location.tolist(),
            'x_best': ann_decode(rabbit_location, feats).tolist()}


# ── experiment drivers ─────────────────────────────────────────────────────
def common_kw(model, params, load):
    return dict(model=model, params=params, vscs=vscs, load=load,
                V_base=V_base, V_min=V_min, V_max=V_max,
                phase_limits=phase_limits, voltage_penalty=voltage_penalty,
                current_penalty=current_penalty, monitored_buses=monitored_buses)

def get_features():
    f = os.path.join(RESULTS_DIR, 'ann_features.json')
    if os.path.exists(f):
        d = json.load(open(f))
        return np.array(d['raw']), np.array(d['z'])
    model, load, params = make_fresh_model(EXCEL_FILE, CASE, params_0, vscs)
    raw, z = ann_features(model, params, load)
    json.dump({'columns': ['V_min_pu', 'I_area_max_over_limit', 'S_max_over_150kVA', 'p_pu_default'],
               'vsc': [v['name'] for v in vscs], 'raw': raw.tolist(), 'z': z.tolist()},
              open(f, 'w'), indent=2)
    return raw, z

def run_trial(algo, seed):
    """One optimisation run on the design scenario with a given seed.
    The same seed is used for every method."""
    global N_EVALS
    np.random.seed(seed); random.seed(seed)
    gc.collect()
    model, load, params = make_fresh_model(EXCEL_FILE, CASE, params_0, vscs)
    kw = common_kw(model, params, load)
    N_EVALS = 0
    t0 = time.time()
    if algo == 'PSO':
        r = run_pso_trial(**kw, bounds=bounds, num_particles=POP, max_iter=ITERS, N_vsc=N_vsc)
    elif algo == 'HHO':
        r = run_hho_trial(**kw, bounds=bounds, num_hawks=POP, max_iter=ITERS, N_vsc=N_vsc)
    elif algo == 'ANN-HHO':
        _, z = get_features()
        r = run_ann_hho_trial(**kw, num_hawks=POP, max_iter=ITERS, feats=z)
    r.update(algo=algo, seed=seed, pop=POP, iters=ITERS,
             n_evals=N_EVALS, elapsed_sec=round(time.time() - t0, 1))
    del model, load
    return r

def validate(x, case):
    """24-h evaluation of a fixed setpoint vector in one scenario, with the
    violations also expressed in physical units (V, A)."""
    model, load, params = make_fresh_model(EXCEL_FILE, case, params_0, vscs)
    prm = params.copy()
    for i, vsc in enumerate(vscs):
        p, q = x[2*i]*vsc['S_max'], x[2*i+1]*vsc['S_max']
        for ph in 'abc':
            prm[f'p_vsc_{ph}_ref_{vsc["name"]}'] = p/3
            prm[f'q_vsc_{ph}_{vsc["name"]}'] = q/3
    dv_max, di_max, p_sum, q_sum, n = 0.0, 0.0, 0.0, 0.0, 0
    load.set_loads(0, prm)
    model.ini(prm, 'xy_0.json')
    p_hours = []
    for hour in range(24):
        load.set_loads(hour, prm)
        ph_p = []
        for s in range(6):
            model.Dt = 3600/5
            model.run(hour*3600 + s*3600/5, prm)
            for bus in monitored_buses:
                for ph in 'abc':
                    v = abs(model.get_value(f'v_{ph}nm_{bus}'))
                    dv_max = max(dv_max, v - V_max*V_base, V_min*V_base - v)
            for a in phase_limits:
                for ph in range(3):
                    i_m = np.hypot(model.get_value(f'i_t_MV0_{a}_2_{ph}_r'),
                                   model.get_value(f'i_t_MV0_{a}_2_{ph}_i'))
                    di_max = max(di_max, i_m - phase_limits[a])
            ph_p.append(model.get_value('p_MV0'))
            q_sum += abs(model.get_value('q_MV0')); n += 1
        p_hours.append(np.mean(ph_p))
    res = evaluate_24h(x, **common_kw(model, params, load))   # identical DT score
    del model, load
    return {'avg_p_kw': float(np.mean(p_hours))/1000,
            'energy_kwh': float(np.sum(p_hours))/1000,            # 24 x 1 h
            'avg_absq_kvar': q_sum/n/1000,
            'v_viol_V': max(0.0, dv_max), 'i_viol_A': max(0.0, di_max),
            'feasible': bool(dv_max <= 0 and di_max <= 0),
            'dt_score': res['score'], 'dt_vviol': res['max_voltage_violation'],
            'dt_cviol': res['max_current_violation']}


if __name__ == '__main__':
    # usage: python ann_hho_topo3.py <ALGO> <n_trials>   -> results/trials_<ALGO>.json
    algo, n = sys.argv[1], int(sys.argv[2])
    out = os.path.join(RESULTS_DIR, f'trials_{algo}.json')
    done = json.load(open(out)) if os.path.exists(out) else []
    for k in range(len(done) + 1, n + 1):
        r = run_trial(algo, seed=1000 + k)
        r['trial_num'] = k
        done.append(r)
        json.dump(done, open(out, 'w'), indent=1)
        print(f"{algo} trial {k}: P={r['final_power_kw']:.2f} kW  "
              f"Vv={r['max_voltage_violation']:.3g}  Iv={r['max_current_violation']:.3g}  "
              f"conv={r['converged_iter']}  evals={r['n_evals']}  t={r['elapsed_sec']}s",
              flush=True)
