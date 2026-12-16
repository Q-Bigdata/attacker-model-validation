"""s01_forecasts.py -- rolling-origin out-of-sample forecast competition.

Main specification: K12 classes, every model re-estimated each forecast year on
1975..T-1 (expanding window), base-rate hyper-parameters estimated jointly with
the strategic parameters for QR, QRu, LK, BR2 and QRu2 and under BR for the
others (SF, SFb, EQ, EQb use the BR core). Forecast years 1990-2021.

Variants (re-estimated from scratch): two-step common core; rolling 15-year
window; surprise lagged two years; K10 and K21 class schemes; armed non-state
class dropped. Subsample variants are computed from the main run in s03.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attacker_models as am  # noqa: E402

PANEL = 'data/panel_country_year_target.csv'
VARIANTS = {
    'main': dict(scheme='K12', kw={}),
    'twostep': dict(scheme='K12', kw=dict(joint=False)),
    'window15': dict(scheme='K12', kw=dict(window=15)),
    'lag2': dict(scheme='K12', kw=dict(dlag=2)),
    'K10': dict(scheme='K10', kw={}),
    'K21': dict(scheme='K21', kw={}),
    'noARM': dict(scheme='K12', drop=('ARM',), kw={}),
}
MODELS_VARIANT = ['BR', 'BR2', 'QR', 'QRu', 'QRu2', 'LK', 'SF', 'SFb', 'EQ', 'EQb']


def snap_qr(oos, path):
    """Where the constrained QR estimate is at the boundary phi = 0, QR is BR:
    replace QR's scores (and forecasts) by BR's so that optimizer tolerance in
    (rho, alpha) does not create spurious differences. Idempotent."""
    at0 = set(path.loc[path['QR_0'] < 1e-3, 'year'])
    if not at0:
        return oos
    br = oos[oos.model == 'BR'].set_index(['year', 'country'])[['ll', 'brier']]
    q = (oos.model == 'QR') & oos.year.isin(at0)
    idx = pd.MultiIndex.from_frame(oos.loc[q, ['year', 'country']])
    oos.loc[q, ['ll', 'brier']] = br.loc[idx].values
    return oos


def run(name, outdir='output'):
    v = VARIANTS[name]
    D = am.load_panel(PANEL, v['scheme'], v.get('drop', ()))
    t0 = time.time()
    keep = name == 'main'
    oos, path, P = am.rolling_oos(D, first=1990, train_start=1975,
                                  models=MODELS_VARIANT, keep_p=keep, **v['kw'])
    oos = snap_qr(oos, path)
    if keep:
        for t, y in enumerate(D['years']):
            if y in set(path.loc[path['QR_0'] < 1e-3, 'year']):
                P['QR'][:, t] = P['BR'][:, t]
    oos.to_csv(f'{outdir}/oos_{name}.csv', index=False)
    path.to_csv(f'{outdir}/params_{name}.csv', index=False)
    if keep:
        np.savez_compressed(f'{outdir}/forecasts_main.npz',
                            **{m: P[m] for m in P}, n=D['n'], years=D['years'])
    print(name, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    for name in (sys.argv[1:] or list(VARIANTS)):
        run(name)
