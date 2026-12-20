"""s07_numbers.py -- write paper/numbers.tex: every number quoted in the text,
as LaTeX macros computed from the files in output/ and data/.
Macro names contain letters only."""
import json
import numpy as np
import pandas as pd
from s00_build_panel import SCHEMES, DISSOLVED

MN = {'BR': 'BR', 'BR2': 'BRtwo', 'QR': 'QR', 'QRu': 'QRu', 'QRu2': 'QRutwo', 'LK': 'LK',
      'SF': 'SF', 'SFb': 'SFb', 'EQ': 'EQ', 'EQb': 'EQb'}
DG = {'BR-urn': 'BRurn', 'Stationary': 'Stationary', 'Campaign': 'Campaign', 'QRu-hat': 'QRuhat',
      'QR+0.5': 'QRpFive', 'QR+0.1': 'QRpOne', 'QR+0.2': 'QRpTwo', 'QR+0.3': 'QRpThree',
      'LK-hat': 'LKhat', 'SF-hat': 'SFhat', 'EQ-hat': 'EQhat'}


def fnum(x, d=4, sign=False):
    if round(x, d) == 0:
        x = 0.0
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    if s.startswith('-'):
        s = '\\ensuremath{-}' + s[1:]
    return s


def fp(p):
    """p-value with its relation, for use as $p\\pMacro$ in math mode."""
    if p < 0.001:
        return '<0.001'
    return f'={p:.3f}'


def main(out='paper/numbers.tex', o='output', strict=True):
    M = {}
    _fill(M, o)
    if strict and ('PhiB' not in M or 'McRmain' not in M):
        raise SystemExit('phi_boot.csv or mc_reps.csv missing: numbers.tex not written')
    if not strict:
        # draft mode only: mark every macro the paper uses but no output defines yet
        import re, glob
        used = set()
        for f in glob.glob('paper/*.tex'):
            used |= set(re.findall(r'\\([A-Za-z]+)', open(f).read()))
        for k in sorted(used):
            if k not in M and (k[:2] in ('mc', 'Mc') or k.startswith('phiJ') or k.startswith('phiTS') or k == 'PhiB'):
                M[k] = '??'
    _write(M, out)
    return M


def _fill(M, o):
    panel = pd.read_csv('data/panel_country_year_target.csv')
    p = panel.copy()
    for k, cols in SCHEMES['K12'].items():
        p[k] = p[cols].sum(axis=1)
    K = list(SCHEMES['K12'])
    tot = p[K].sum()
    M['NCountries'] = str(panel.country.nunique())
    M['NAttacks'] = f'{int(tot.sum()):,}'
    M['NUnknown'] = f'{int(panel.UNK.sum()):,}'
    M['NDissolved'] = {7: 'seven', 6: 'six', 8: 'eight'}.get(
        len([c for c in DISSOLVED if c in set(panel.country)]),
        str(len([c for c in DISSOLVED if c in set(panel.country)])))
    early = panel[panel.year < 2012]
    late = panel[panel.year >= 2012]
    M['UnkEarly'] = f'{100 * early.UNK.sum() / (early.UNK.sum() + early.N.sum()):.1f}'
    M['UnkLate'] = f'{100 * late.UNK.sum() / (late.UNK.sum() + late.N.sum()):.1f}'
    for k in K:
        M[f'Share{k}'] = f'{100 * tot[k] / tot.sum():.1f}'
    vol = panel.groupby('year').N.sum()
    M['VolRatio'] = f'{vol.max() / vol.min():.0f}'

    sc = pd.read_csv(f'{o}/table_scores.csv', index_col=0)
    oos = pd.read_csv(f'{o}/oos_main.csv')
    br = oos[oos.model == 'BR']
    M['NoosCY'] = f'{len(br):,}'
    M['NoosCountries'] = str(br.country.nunique())
    M['NoosAttacks'] = f'{int(br.N.sum()):,}'
    for m in sc.index:
        M[f'Sc{MN[m]}'] = fnum(sc.loc[m, 'per_attack'])
    M['SkillBR'] = f'{100 * (sc.loc["BR", "per_attack"] - np.log(1 / 12)) / -np.log(1 / 12):.1f}'

    pt = pd.read_csv(f'{o}/table_pairwise.csv')
    for _, r in pt.iterrows():
        key = MN[r.a] + MN[r.b]
        M[f'd{key}'] = fnum(r.d_attack, 4, sign=True)
        M[f'a{key}'] = fnum(abs(r.d_attack), 4)
        M[f'lo{key}'] = fnum(r.lo_attack, 4)
        M[f'hi{key}'] = fnum(r.hi_attack, 4)
        pa = r.p_attack_holm if r.family else r.p_attack
        M[f'p{key}'] = fp(pa)
        M[f'cy{key}'] = fnum(r.d_cy, 3, sign=True)
        M[f'cylo{key}'] = fnum(r.lo_cy, 3)
        M[f'cyhi{key}'] = fnum(r.hi_cy, 3)
        M[f'yrs{key}'] = str(int(r.years_better))
        if r.family:
            M[f'gwt{key}'] = fnum(r.t_gw, 2)
            M[f'gwp{key}'] = fp(r.p_gw_holm)
            M[f'gwpraw{key}'] = fp(r.p_gw)
    r = pt[(pt.a == 'QRu') & (pt.b == 'BR2')].iloc[0]
    M['dQRuBRtwoNeg'] = fnum(-r.d_attack, 4)

    pp = pd.read_csv(f'{o}/params_main.csv')
    M['phiPathMin'] = fnum(pp['QRu_0'].min(), 2)
    M['phiPathMax'] = fnum(pp['QRu_0'].max(), 2)
    ins = pd.read_csv(f'{o}/table_insample.csv', index_col=0)
    M['phiJ'] = fnum(ins.loc['QRu', 'theta0'], 3)
    M['rhoJ'] = fnum(ins.loc['QRu', 'rho'], 2)
    M['rhoBR'] = fnum(ins.loc['BR', 'rho'], 2)
    M['alphaBR'] = fnum(ins.loc['BR', 'alpha'], 1)
    M['phiTwo'] = fnum(ins.loc['QRu2', 'theta0'], 3)
    M['brtwoRhoOne'] = fnum(ins.loc['BR2', 'rho'], 2)
    M['brtwoRhoTwo'] = fnum(ins.loc['BR2', 'rho2'], 2)
    M['brtwoOmega'] = fnum(ins.loc['BR2', 'omega'], 2)
    M['sfPhi'] = fnum(ins.loc['SF', 'theta0'], 2)
    M['sfEps'] = fnum(ins.loc['SF', 'theta1'], 3)
    M['sfbEps'] = fnum(ins.loc['SFb', 'theta1'], 4)
    M['eqEta'] = fnum(ins.loc['EQ', 'theta0'], 3)
    M['eqEps'] = fnum(ins.loc['EQ', 'theta1'], 3)
    M['lkPhi'] = fnum(ins.loc['LK', 'theta0'], 3)
    M['lkFzero'] = f'{100 * ins.loc["LK", "theta1"]:.1f}'
    M['lkFone'] = f'{100 * ins.loc["LK", "theta2"]:.1f}'
    M['lkFtwo'] = f'{100 * ins.loc["LK", "theta3"]:.1f}'
    M['lkSlope'] = fnum(-ins.loc['LK', 'effective_slope'], 3)    # f1 phi - f2 phi^2
    meta_in = json.load(open(f'{o}/insample_meta.json'))
    M['chatIn'] = fnum(meta_in['chat'], 2)
    M['eqSetSize'] = fnum(meta_in['eq_set_size'], 1)
    lk = pd.read_csv(f'{o}/lk_profile.csv')
    M['lkLRnine'] = fnum(lk.loc[(lk.f2 - 0.9).abs().idxmin(), 'lr_vs_max'], 1)
    pr = pd.read_csv(f'{o}/phi_vs_rho.csv')
    M['phiAtRhoLo'] = fnum(pr.phi.iloc[0], 2)
    M['phiAtRhoHi'] = fnum(pr.phi.iloc[-1], 2)
    M['phiTS'] = fnum(ins.loc['QRu', 'phi_twostep'], 3)

    conc = pd.read_csv(f'{o}/concentration_loyo.csv')
    c = conc[conc.model == 'QRu']
    M['concQRuTwelveThirteen'] = f'{100 * c[c.year.isin([2012, 2013])].numerator_share.sum():.0f}'
    M['loyoQRuMin'] = fnum(c.loyo.min(), 4)
    M['loyoQRuMax'] = fnum(c.loyo.max(), 4)
    c = conc[conc.model == 'BR2']
    M['loyoBRtwoMin'] = fnum(c.loyo.min(), 4)
    M['loyoBRtwoMax'] = fnum(c.loyo.max(), 4)
    od = pd.read_csv(f'{o}/overdispersion.csv', index_col=0).iloc[:, 0]
    M['chatOOS'] = fnum(od['pearson_chi2_over_df'], 1)
    top5 = pd.read_csv(f'{o}/top5_countries.csv').iloc[:, 0].tolist()
    top5_fmt = ['the Philippines' if c == 'Philippines' else c for c in top5]
    M['BigFive'] = ', '.join(top5_fmt[:-1]) + ', and ' + top5_fmt[-1]

    dec = pd.read_csv(f'{o}/table_decision.csv')
    for X, tag in [(1.0, 'one'), (3.0, 'three')]:
        for m in ['SF', 'EQ', 'QRu', 'BR2']:
            r = dec[(dec.X == X) & (dec.model == m)].iloc[0]
            # percentage points more attacks let through than BR (positive = worse)
            M[f'dec{MN[m]}{tag}'] = fnum(-100 * r.gain_vs_BR, 2)
        M[f'decBR{tag}'] = fnum(100 * dec[(dec.X == X) & (dec.model == 'BR')].loss_per_attack.iloc[0], 1)

    # aviation
    dt = pd.read_csv(f'{o}/disp_main.csv')
    q = lambda des, out, reg='EP': dt[(dt.design == des) & (dt.outcome == out) & (dt.regressor == reg)].iloc[0]
    a = q('main', 'AIR/all')
    M.update(bAir=fnum(a.coef, 3), seAir=fnum(a.se, 3), pAir=fp(a.p), avNair=str(int(a.n_countries)))
    a = q('expo1985_2000 (original, overlapping)', 'AIR/all')
    M.update(bAirOrig=fnum(a.coef, 3), seAirOrig=fnum(a.se, 3), pAirOrig=fp(a.p))
    a = q('placebo break 1996', 'AIR/all')
    M.update(bAirPlacebo=fnum(a.coef, 3), pAirPlacebo=fp(a.p))
    a = q('main', 'TRN/nonAIR')
    M.update(bTrn=fnum(a.coef, 3), loTrn=fnum(a.ci_lo, 3), hiTrn=fnum(a.ci_hi, 3), pTrn=fp(a.p))
    bm = pd.read_csv(f'{o}/disp_benchmark.csv').iloc[0]
    M.update(bFull=fnum(bm.beta_full, 3), pFull=fp(bm.p_full), zFull=fnum(bm.z_full, 2),
             jointNonairP=fp(bm.joint_nonair_p), DispEbar=fnum(bm.Ebar_pp, 1))
    me = pd.read_csv(f'{o}/disp_meta.csv').iloc[0]
    M.update(avN=str(int(me.n_countries)), avNexp=str(int(me.n_exposed)),
             preAir=fnum(100 * me.pre_aviation_share, 2), postAir=fnum(100 * me.post_aviation_share, 2),
             airPretrendP=fp(me.air_pretrend_p), trnPretrendP=fp(me.trn_pretrend_p))

    # bootstrap for phi
    import os
    if os.path.exists(f'{o}/phi_boot.csv'):
        bt = pd.read_csv(f'{o}/phi_boot.csv')
        M['PhiB'] = f'{len(bt):,}'
        M['phiJlo'], M['phiJhi'] = [fnum(v, 3) for v in np.quantile(bt.phi_joint, [.025, .975])]
        M['phiTSlo'], M['phiTShi'] = [fnum(v, 3) for v in np.quantile(bt.phi_2s, [.025, .975])]
        M['phiJpos'] = f'{100 * (bt.phi_joint > 0).mean():.1f}'
    # Monte Carlo
    if not os.path.exists(f'{o}/mc_reps.csv'):
        return
    R = pd.read_csv(f'{o}/mc_reps.csv')
    M['McRmain'] = str(int(R[R.dgp == 'BR-urn'].shape[0]))
    M['McRother'] = str(int(R[R.dgp == 'LK-hat'].shape[0]))
    M['McRmom'] = str(int(R[R.dgp == 'QRu-hat'].shape[0]))
    for d, g in R.groupby('dgp'):
        t = DG[d]
        M[f'mcRej{t}'] = f'{100 * g.rej_QRu.mean():.1f}'
        M[f'mcRejQR{t}'] = f'{100 * g.rej_QR.mean():.1f}'
        M[f'mcRejBR{t}'] = f'{100 * g.rejBR_QRu.mean():.1f}'
        M[f'mcPhiMed{t}'] = fnum(g.phi_QRu.median(), 3)
        M[f'mcBeatQR{t}'] = f'{100 * (g.score_QR > g.score_BR + 1e-6).mean():.0f}'
        M[f'mcDQR{t}'] = fnum(1000 * g.d_QR.mean(), 2)
        M[f'mcDQRu{t}'] = fnum(1000 * g.d_QRu.mean(), 2)
        M[f'mcPhiTSMed{t}'] = fnum(g.phi_QRu_2s.median(), 3)
        for m in ['BR', 'QR', 'QRu', 'LK', 'SF', 'EQ']:
            M[f'mcWin{t}{MN[m]}'] = f'{100 * (g.winner == m).mean():.0f}'



def _write(M, out):
    with open(out, 'w') as f:
        f.write('% Generated by code/s07_numbers.py -- do not edit by hand\n')
        for k, v in M.items():
            assert k.isalpha(), k
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
