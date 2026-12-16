"""s03_insample.py -- full-sample (1975-2021) estimates, the level-k profile
likelihood, sensitivity of phi to the base-rate decay, and the two-stage
country-cluster bootstrap for the signed elasticity phi.

Outputs: output/table_insample.csv, lk_profile.csv, phi_vs_rho.csv,
phi_boot_<tag>.csv (one row per bootstrap draw).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
import attacker_models as am

NPAR = {'BR': 2, 'BR2': 4, 'QR': 3, 'QRu': 3, 'QRu2': 5, 'LK': 5, 'SF': 4, 'SFb': 4,
        'EQ': 4, 'EQb': 4}


def full_fit(D, models=am.MODELS_MAIN):
    years = D['years']
    tr = [y for y in years if 1975 <= y <= 2021]
    fits = am.fit_all(D, tr, models=models)
    N = D['n'].sum(-1)
    tm = np.isin(years, tr)[None, :] & (N > 0)
    Natt = N[tm].sum()
    # Pearson dispersion of BR in sample
    b = am.baseline(D['n'], D['rid'], D['nreg'], fits['BR']['rho'], fits['BR']['alpha'])
    nn, bb = D['n'][tm], b[tm]
    Nc = nn.sum(-1, keepdims=True)
    chat = (((nn - Nc * bb) ** 2) / (Nc * bb)).sum() / (tm.sum() * (D['K'] - 1))
    rows = []
    for m in models:
        f = fits[m]
        rows.append(dict(model=m, k=NPAR[m], ll=f['ll'], score_per_attack=f['ll'] / Natt,
                         rho=f['rho'], alpha=f['alpha'], rho2=f.get('rho2', np.nan),
                         omega=f.get('omega', np.nan),
                         **{f'theta{i}': v for i, v in enumerate(f['theta'])}))
    t = pd.DataFrame(rows).set_index('model')
    ll0, k0 = t.loc['BR', 'll'], t.loc['BR', 'k']
    t['dAIC'] = -2 * (t.ll - ll0) + 2 * (t.k - k0)
    t['dBIC'] = -2 * (t.ll - ll0) + np.log(Natt) * (t.k - k0)
    t['dQAIC'] = -2 * (t.ll - ll0) / chat + 2 * (t.k - k0)
    if 'LK' in t.index:
        phi, f0, f1, f2 = fits['LK']['theta']
        t.loc['LK', 'effective_slope'] = f2 * phi ** 2 - f1 * phi
    for m in ('QR', 'QRu', 'QRu2'):
        if m in t.index:
            t.loc[m, 'effective_slope'] = -fits[m]['theta'][0]
    t.attrs.update(chat=chat, n_attacks=int(Natt), n_cy=int(tm.sum()))
    return t, fits, chat, int(Natt), int(tm.sum())


def lk_profile(D, fits, grid=np.linspace(0, 1, 11)):
    """Profile log-likelihood of LK over the level-2 share f2 (rho, alpha, phi
    and the split of 1-f2 between levels 0 and 1 re-optimized)."""
    years = D['years']
    tr = [y for y in years if 1975 <= y <= 2021]
    N = D['n'].sum(-1)
    tm = np.isin(years, tr)[None, :] & (N > 0)
    F = am.Fitter(D, tm)
    st = fits['LK']
    rows = []
    for f2 in grid:
        def f(x):
            rho, alpha, phi, s1 = am._sig(x[0]), np.exp(x[1]), x[2], am._sig(x[3])
            rest = 1 - f2
            th = (phi, rest * (1 - s1), rest * s1, f2)
            b = F.base(rho, alpha)
            return -F.ll('LK', th, b, F.dl(b, alpha))
        best = None
        for phi0, s0 in [(st['theta'][0], 0.0), (0.4, -2.0), (0.2, 2.0)]:
            x0 = np.array([am._logit(st['rho']), np.log(st['alpha']), phi0, s0])
            r = minimize(f, x0, method='L-BFGS-B',
                         bounds=[(-6, 6), (np.log(0.05), np.log(2000)), (0, 6), (-12, 12)])
            if best is None or r.fun < best.fun:
                best = r
        rho, alpha, phi, s1 = am._sig(best.x[0]), np.exp(best.x[1]), best.x[2], am._sig(best.x[3])
        f1 = (1 - f2) * s1
        rows.append(dict(f2=f2, ll=-best.fun, phi=phi, f0=(1 - f2) * (1 - s1), f1=f1,
                         rho=rho, alpha=alpha, effective_slope=f2 * phi ** 2 - f1 * phi))
    out = pd.DataFrame(rows)
    out['lr_vs_max'] = 2 * (out.ll.max() - out.ll)
    return out


def phi_vs_rho(D, rhos=(0.25, 0.46, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """Signed QR elasticity with the base-rate decay held at given values
    (alpha re-estimated) -- how phi trades off against the smoother."""
    years = D['years']
    tr = [y for y in years if 1975 <= y <= 2021]
    N = D['n'].sum(-1)
    tm = np.isin(years, tr)[None, :] & (N > 0)
    F = am.Fitter(D, tm)
    rows = []
    for rho in rhos:
        def f(x):
            alpha, phi = np.exp(x[0]), x[1]
            b = F.base(rho, alpha)
            return -F.ll('QRu', (phi,), b, F.dl(b, alpha))
        r = minimize(f, np.array([np.log(30.0), -0.2]), method='L-BFGS-B',
                     bounds=[(np.log(0.05), np.log(2000)), (-3, 6)])
        fb = lambda la: -F.ll('BR', (), F.base(rho, np.exp(la)), None)
        rb = minimize_scalar(fb, bounds=(np.log(0.05), np.log(2000)), method='bounded')
        rows.append(dict(rho=rho, alpha=float(np.exp(r.x[0])), phi=float(r.x[1]), ll_QRu=-r.fun,
                         ll_BR=-rb.fun))
    return pd.DataFrame(rows)


def phi_boot(D, B, seed, tag, outdir='output', start=None):
    """Two-stage country-cluster bootstrap: every draw resamples countries,
    rebuilds the regional and global priors from the resampled countries, and
    re-estimates (rho, alpha) and phi -- jointly (QRu) and by the two-step
    common-core estimator (QRu_2s)."""
    years = D['years']
    tr = [y for y in years if 1975 <= y <= 2021]
    N = D['n'].sum(-1)
    tm = np.isin(years, tr)[None, :] & (N > 0)
    C = D['n'].shape[0]
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(B):
        idx = rng.integers(0, C, C)
        w = np.bincount(idx, minlength=C).astype(float)
        F = am.Fitter(D, tm, w=w)
        core = F.fit_br(x0=(am._logit(start['rho']), np.log(start['alpha'])))
        bb = F.base(core['rho'], core['alpha'])
        th2, _ = F.fit_given('QRu', bb, F.dl(bb, core['alpha']))
        j = F.fit_joint('QRu', dict(rho=core['rho'], alpha=core['alpha'], phi=start['phi']))
        rows.append(dict(draw=b, rho_br=core['rho'], alpha_br=core['alpha'], phi_2s=th2[0],
                         rho_joint=j['rho'], alpha_joint=j['alpha'], phi_joint=j['theta'][0]))
        if (b + 1) % 50 == 0:
            pd.DataFrame(rows).to_csv(f'{outdir}/phi_boot_{tag}.csv', index=False)
    out = pd.DataFrame(rows)
    out.to_csv(f'{outdir}/phi_boot_{tag}.csv', index=False)
    return out
