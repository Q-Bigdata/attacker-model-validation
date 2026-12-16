"""s05_run.py -- run the Monte Carlo study in chunks (each chunk can run in its
own process). Usage: python code/s05_run.py A|B|C|refit"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                 # noqa: E402
import attacker_models as am       # noqa: E402
import s05_montecarlo as s05       # noqa: E402

PANEL = 'data/panel_country_year_target.csv'
R_MAIN, R_MOM, R_OTHER, R_POWER, R_REFIT = 150, 60, 50, 60, 8
CHUNKS = {
    'A': [('BR-urn', R_MAIN, s05.MC_MODELS), ('Stationary', R_MAIN, s05.MC_MODELS),
          ('Campaign', R_MAIN, s05.MC_MODELS)],
    'B': [('QRu-hat', R_MOM, s05.MC_MODELS), ('QR+0.5', R_MOM, s05.MC_MODELS),
          ('LK-hat', R_OTHER, s05.MC_MODELS_LK), ('SF-hat', R_OTHER, s05.MC_MODELS),
          ('EQ-hat', R_OTHER, s05.MC_MODELS)],
    'C': [('QR+0.1', R_POWER, s05.POWER_MODELS), ('QR+0.2', R_POWER, s05.POWER_MODELS),
          ('QR+0.3', R_POWER, s05.POWER_MODELS)],
}


def setup():
    D = am.load_panel(PANEL, 'K12')
    years = D['years']
    fits = am.fit_all(D, [y for y in years if 1975 <= y <= 2021],
                      models=['BR', 'QR', 'QRu', 'LK', 'SF', 'EQ'])
    path = 'output/mc_campaign_calibration.json'
    if os.path.exists(path):
        camp = json.load(open(path))
    else:
        b = am.baseline(D['n'], D['rid'], D['nreg'], fits['BR']['rho'], fits['BR']['alpha'])
        tm = np.isin(years, [y for y in years if 1975 <= y <= 2021])[None, :] & (D['n'].sum(-1) > 0)
        nn, bb = D['n'][tm], b[tm]
        Nc = nn.sum(-1, keepdims=True)
        target = float((((nn - Nc * bb) ** 2) / (Nc * bb)).sum() / (tm.sum() * (D['K'] - 1)))
        camp, grid = s05.calibrate_campaign(D, target)
        grid.to_csv('output/mc_campaign_grid.csv', index=False)
        json.dump({k: float(v) for k, v in camp.items()}, open(path, 'w'))
    return D, fits, camp


if __name__ == '__main__':
    chunk = sys.argv[1]
    D, fits, camp = setup()
    specs = s05.dgps(D, fits, camp)
    if chunk == 'refit':
        s05.run(D, specs, [('BR-urn', R_REFIT, s05.MC_MODELS), ('QRu-hat', R_REFIT, s05.MC_MODELS)],
                'output/mc_refit_annual.csv', refit_every=1)
    else:
        s05.run(D, specs, CHUNKS[chunk], f'output/mc_reps_{chunk}.csv')
