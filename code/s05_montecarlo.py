"""s05_montecarlo.py -- does the protocol recover the truth, and how do its
tests behave, in panels that look like the data?

Every simulated panel keeps each country-year's real number of attacks. The
whole competition (rolling origin, 1990-2021) is rerun on each panel with
every model re-estimated by the same estimators as in the paper; to save time
models are refitted every five forecast years (a subset is rerun with annual
refits to check that this does not matter).

Data-generating processes (DGPs)
  BR-urn       adaptive base rate: next year's mix is the EW, shrunk share
  Stationary   each country draws from a fixed share (non-strategic, no dynamics)
  Campaign     non-strategic persistent campaigns with overdispersion: log shares
               follow a country-class AR(1) around a fixed share, plus a
               Dirichlet-multinomial draw
  QR+0.5 ...   displacement (strategic avoidance) with phi in {0.1,0.2,0.3,0.5}
  QRu-hat      signed tilt at the full-sample joint estimate (momentum)
  LK, SF, EQ   at their full-sample estimates
Outputs: output/mc_reps.csv (one row per panel), mc_refit_check.csv
"""
import time
import numpy as np
import pandas as pd
import attacker_models as am
from s02_inference import ClusterBoot, wide

MC_MODELS = ['BR', 'QR', 'QRu', 'SF', 'EQ']           # LK is fitted only on LK panels:
MC_MODELS_LK = ['BR', 'QR', 'QRu', 'LK', 'SF', 'EQ']  # by Proposition 4 it tracks QRu
POWER_MODELS = ['BR', 'QR', 'QRu']


def stationary_share(D, alpha=20.0):
    n = D['n'].sum(1)                                   # country totals over all years
    R = np.zeros((D['nreg'], D['K']))
    np.add.at(R, D['rid'], n)
    pr = (R + 1) / (R.sum(-1, keepdims=True) + D['K'])
    return (n + alpha * pr[D['rid']]) / (n.sum(-1, keepdims=True) + alpha)


def dgps(D, fits, camp):
    br, qru, lk = fits['BR'], fits['QRu'], fits['LK']
    s = stationary_share(D)
    out = {
        'BR-urn': dict(dgp='model', model='BR', rho=br['rho'], alpha=br['alpha'], theta=()),
        'Stationary': dict(dgp='stationary', stat_share=s, rho=br['rho'], alpha=br['alpha']),
        'Campaign': dict(dgp='campaign', stat_share=s, psi=camp['psi'], sigma=camp['sigma'],
                         conc=camp['conc'], rho=br['rho'], alpha=br['alpha']),
        'QRu-hat': dict(dgp='model', model='QRu', rho=qru['rho'], alpha=qru['alpha'],
                        theta=qru['theta']),
        'LK-hat': dict(dgp='model', model='LK', rho=lk['rho'], alpha=lk['alpha'],
                       theta=lk['theta']),
        'SF-hat': dict(dgp='model', model='SF', rho=br['rho'], alpha=br['alpha'],
                       theta=fits['SF']['theta']),
        'EQ-hat': dict(dgp='model', model='EQ', rho=br['rho'], alpha=br['alpha'],
                       theta=fits['EQ']['theta']),
    }
    for phi in (0.1, 0.2, 0.3, 0.5):
        out[f'QR+{phi}'] = dict(dgp='model', model='QR', rho=br['rho'], alpha=br['alpha'],
                                theta=(phi,))
    return out


def simulate(D, spec, rng):
    kw = {k: v for k, v in spec.items() if k not in ('dgp',)}
    return am.simulate(D, spec['dgp'], rng, **kw)


def pearson_chat(D, n_sim):
    D2 = dict(D, n=n_sim)
    years = D['years']
    tr = [y for y in years if 1975 <= y <= 2021]
    fit = am.fit_all(D2, tr, models=['BR'])['BR']
    b = am.baseline(n_sim, D['rid'], D['nreg'], fit['rho'], fit['alpha'])
    tm = np.isin(years, tr)[None, :] & (n_sim.sum(-1) > 0)
    nn, bb = n_sim[tm], b[tm]
    Nc = nn.sum(-1, keepdims=True)
    return (((nn - Nc * bb) ** 2) / (Nc * bb)).sum() / (tm.sum() * (D['K'] - 1)), fit


def calibrate_campaign(D, target_chat, seed=1, psi=0.6, grid=(0.2, 0.35, 0.5, 0.7),
                       concs=(20.0, 50.0, 150.0)):
    """Pick (sigma, conc) so that the in-sample Pearson dispersion of BR on the
    simulated panel is closest to the empirical value."""
    s = stationary_share(D)
    best = None
    rows = []
    for sigma in grid:
        for conc in concs:
            rng = np.random.default_rng(seed)
            sim = am.simulate(D, 'campaign', rng, rho=0.5, alpha=20.0, stat_share=s,
                              psi=psi, sigma=sigma, conc=conc)
            c, fit = pearson_chat(D, sim)
            rows.append(dict(sigma=sigma, conc=conc, chat=c, rho=fit['rho']))
            if best is None or abs(np.log(c / target_chat)) < best[0]:
                best = (abs(np.log(c / target_chat)), sigma, conc, c)
    return dict(psi=psi, sigma=best[1], conc=best[2], chat_sim=best[3],
                chat_target=target_chat), pd.DataFrame(rows)


def one_rep(D, name, spec, seed, models, refit_every=5, B=499):
    rng = np.random.default_rng(seed)
    sim = simulate(D, spec, rng)
    D2 = dict(D, n=sim)
    oos, path, _ = am.rolling_oos(D2, first=1990, train_start=1975, refit_every=refit_every,
                                  models=models)
    W = wide(oos)
    tot = {m: W[m].sum() / W['N'].sum() for m in models}
    winner = max(tot, key=tot.get)
    rec = dict(dgp=name, seed=seed, refit_every=refit_every, winner=winner,
               **{f'score_{m}': tot[m] for m in models})
    boot = ClusterBoot(W, B, seed=seed)
    for m in ('QR', 'QRu'):
        d = (W[m] - W['BR']).values
        dr = boot.ratio(d, W['N'].values)
        rec[f'd_{m}'] = d.sum() / W['N'].sum()
        rec[f'p_{m}'] = min(1.0, 2 * min((dr <= 0).mean(), (dr >= 0).mean()))
    # full-sample estimates on the simulated panel (joint and two-step)
    years = D['years']
    tr = [y for y in years if 1975 <= y <= 2021]
    fits = am.fit_all(D2, tr, models=['BR', 'QR', 'QRu'])
    F = am.Fitter(D2, np.isin(years, tr)[None, :] & (sim.sum(-1) > 0))
    bb = F.base(fits['BR']['rho'], fits['BR']['alpha'])
    th2, _ = F.fit_given('QRu', bb, F.dl(bb, fits['BR']['alpha']))
    rec.update(phi_QRu=fits['QRu']['theta'][0], rho_QRu=fits['QRu']['rho'],
               phi_QR=fits['QR']['theta'][0], rho_BR=fits['BR']['rho'], phi_QRu_2s=th2[0])
    return rec


def run(D, specs, plan, out, seed0=20261211, refit_every=5):
    """plan: list of (dgp_name, n_reps, models)."""
    import os
    rows, done = [], set()
    if os.path.exists(out):                  # resume: keep finished panels
        prev = pd.read_csv(out)
        rows = prev.to_dict('records')
        done = set(zip(prev.dgp, prev.seed))
    t0 = time.time()
    for name, R, models in plan:
        for r in range(R):
            seed = seed0 + 1000 * (list(specs).index(name) + 1) + r
            if (name, seed) in done:
                continue
            rows.append(one_rep(D, name, specs[name], seed, models, refit_every))
            if (r + 1) % 10 == 0:
                pd.DataFrame(rows).to_csv(out, index=False)
                print(name, r + 1, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)
