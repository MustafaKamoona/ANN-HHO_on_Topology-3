"""Voltage, current, and imported-power indicators of the Topology-3 setpoints.

Re-evaluates the Base Case (default setpoints, Q = 0, same converter droop) and the
ten final setpoints of PSO, HHO, and ANN-HHO (results/trials_*.json) over 24 h in the
four scenarios, with the same sampling as ann_hho_topo3.validate (6 samples per hour).
No optimization is repeated. Output: results/profiles.json
"""
import os
import json
import numpy as np
import ann_hho_topo3 as m

METHODS = ['PSO', 'HHO', 'ANN-HHO']
FEEDER = {'R01': 'Residential', 'I01': 'Industrial', 'C01': 'Commercial'}


def profile(x, case):
    model, load, params = m.make_fresh_model(m.EXCEL_FILE, case, m.params_0, m.vscs)
    prm = params.copy()
    for i, vsc in enumerate(m.vscs):
        p, q = x[2*i]*vsc['S_max'], x[2*i+1]*vsc['S_max']
        for ph in 'abc':
            prm[f'p_vsc_{ph}_ref_{vsc["name"]}'] = p/3
            prm[f'q_vsc_{ph}_{vsc["name"]}'] = q/3
    vmin, vmax, dev, nv = np.inf, -np.inf, 0.0, 0
    load_max = {a: 0.0 for a in m.phase_limits}
    p_hours = []
    load.set_loads(0, prm)
    model.ini(prm, 'xy_0.json')
    for hour in range(24):
        load.set_loads(hour, prm)
        ph_p = []
        for s in range(6):
            model.Dt = 3600/5
            model.run(hour*3600 + s*3600/5, prm)
            for bus in m.monitored_buses:
                for ph in 'abc':
                    v = abs(model.get_value(f'v_{ph}nm_{bus}'))/m.V_base
                    vmin, vmax = min(vmin, v), max(vmax, v)
                    dev += abs(v - 1.0); nv += 1
            for a, lim in m.phase_limits.items():
                for ph in range(3):
                    i_m = np.hypot(model.get_value(f'i_t_MV0_{a}_2_{ph}_r'),
                                   model.get_value(f'i_t_MV0_{a}_2_{ph}_i'))
                    load_max[a] = max(load_max[a], i_m/lim)
            ph_p.append(model.get_value('p_MV0'))
        p_hours.append(np.mean(ph_p))
    del model, load
    return {'avg_p_kw': float(np.mean(p_hours))/1000,
            'v_min_pu': float(vmin), 'v_max_pu': float(vmax),
            'v_mean_absdev_pu': dev/nv,
            'loading_pct': {FEEDER[a]: 100*v for a, v in load_max.items()},
            'max_loading_pct': 100*max(load_max.values())}


VAL = json.load(open(os.path.join(m.RESULTS_DIR, 'validation.json')))


def _one(job):
    """Each evaluation runs in a fresh process (the compiled solver can crash when
    several models are created in one process). The imported power must reproduce
    results/validation.json; otherwise the evaluation is repeated."""
    import subprocess, sys
    a, k, scen = job
    ref = VAL['Uncoord.'][scen] if a == 'Base' else VAL[a][k][scen]
    for attempt in range(5):
        r = subprocess.run([sys.executable, os.path.join(m.HERE, 'profiles.py'), a, str(k), scen],
                           capture_output=True, text=True)
        lines = r.stdout.strip().splitlines()
        if r.returncode == 0 and lines:
            res = json.loads(lines[-1])
            if abs(res['avg_p_kw'] - ref['avg_p_kw']) < 1e-6:
                return job, res
    raise RuntimeError(f'{job} failed: {r.stderr[-300:]}')


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 4:                                   # worker: one evaluation
        a, k, scen = sys.argv[1], int(sys.argv[2]), sys.argv[3]
        x = m.X_UNCOORD if a == 'Base' else np.array(
            json.load(open(os.path.join(m.RESULTS_DIR, f'trials_{a}.json')))[k]['x_best'])
        r = profile(x, m.SCENARIOS[scen])
        print(json.dumps(r, default=float))
        sys.exit(0)
    from concurrent.futures import ThreadPoolExecutor
    jobs = [('Base', 0, s) for s in m.SCENARIOS] +            [(a, k, s) for a in METHODS for k in range(10) for s in m.SCENARIOS]
    out = {'Base': {}, **{a: [dict() for _ in range(10)] for a in METHODS}}
    with ThreadPoolExecutor(1) as ex:
        for (a, k, s), r in ex.map(_one, jobs):
            if a == 'Base':
                out['Base'][s] = r
            else:
                out[a][k][s] = r
    json.dump(out, open(os.path.join(m.RESULTS_DIR, 'profiles.json'), 'w'), indent=1)
    print('saved results/profiles.json')
