"""s00_build_panel.py -- build the country x year x target-type panel.

Input  (data/raw/): terrorist-attacks-by-target.csv and terrorist-incidents.csv,
       downloaded from Our World in Data (https://ourworldindata.org/grapher/...)
       on 2026-12-12 (the date recorded in the files' metadata); both are processed
       from START's Global Terrorism Database (GTD).
Output (data/):     panel_country_year_target.csv with one column per source
       target type (21 known types plus UNK), the total N of known-target attacks,
       and the OWID world region.

The class schemes used in the paper are defined in SCHEMES and applied by
attacker_models.load_panel, so every scheme is built from the same panel.
"""
import pandas as pd

SOURCE_TYPES = {
    # code: source column in the OWID file
    'PRIV': 'Private citizens & property', 'MIL': 'Military', 'POL': 'Police',
    'GOVT': 'Government', 'DIPL': 'Diplomatic', 'BUS': 'Business',
    'TRN': 'Transportation', 'MAR': 'Maritime', 'AIR': 'Airports and airplanes',
    'UTIL': 'Utilities', 'TEL': 'Telecommunication', 'FOOD': 'Food or water supply',
    'RELG': 'Religious targets', 'EDU': 'Educational institutions',
    'JOUR': 'Journalists & media', 'NGO': 'NGO', 'TOUR': 'Tourists',
    'ABOR': 'Abortion related', 'VPP': 'Violent political parties',
    'MILI': 'Militia', 'OTHR': 'Other',
}

# Class schemes. K12 is the main scheme of the revised paper; K10 is the scheme
# of the original submission (maritime pooled with ground transport, armed
# non-state targets pooled with other civilian targets); K21 keeps every type.
SCHEMES = {
    'K12': {
        'PRIV': ['PRIV'], 'MIL': ['MIL'], 'POL': ['POL'], 'GOV': ['GOVT', 'DIPL'],
        'BUS': ['BUS'], 'TRN': ['TRN'], 'MAR': ['MAR'], 'AIR': ['AIR'],
        'INF': ['UTIL', 'TEL', 'FOOD'], 'REL': ['RELG', 'EDU'],
        'ARM': ['VPP', 'MILI'], 'OTH': ['JOUR', 'NGO', 'TOUR', 'ABOR', 'OTHR'],
    },
    'K10': {
        'PRIV': ['PRIV'], 'MIL': ['MIL'], 'POL': ['POL'], 'GOV': ['GOVT', 'DIPL'],
        'BUS': ['BUS'], 'TRN': ['TRN', 'MAR'], 'AIR': ['AIR'],
        'INF': ['UTIL', 'TEL', 'FOOD'], 'REL': ['RELG', 'EDU'],
        'OTH': ['JOUR', 'NGO', 'TOUR', 'ABOR', 'VPP', 'MILI', 'OTHR'],
    },
    'K21': {k: [k] for k in SOURCE_TYPES},
}
CLASS_LABELS = {
    'PRIV': 'Private citizens and property', 'MIL': 'Military', 'POL': 'Police',
    'GOV': 'Government and diplomatic', 'BUS': 'Business', 'TRN': 'Ground transport',
    'MAR': 'Maritime', 'AIR': 'Aviation', 'INF': 'Utilities, telecom., food and water',
    'REL': 'Religious and educational', 'ARM': 'Armed non-state actors',
    'OTH': 'Other civilian',
}
AGGREGATES = {
    'World', 'Africa', 'Asia', 'Europe', 'North America', 'Oceania', 'South America',
    'International', 'Australasia & Oceania', 'Central America & Caribbean', 'Central Asia',
    'East Asia', 'Eastern Europe', 'Middle East & North Africa', 'South Asia',
    'Southeast Asia', 'Sub-Saharan Africa', 'Western Europe'}
REGION_FIX = {'Macedonia': 'Europe', 'New Hebrides': 'Oceania',
              "People's Republic of the Congo": 'Africa', 'Republic of the Congo': 'Africa',
              'Rhodesia': 'Africa', 'South Yemen': 'Asia', 'West Bank and Gaza Strip': 'Asia',
              'Zaire': 'Africa'}
# Entities that ceased to exist; they are kept as separate units (each with its
# own history), which is how the GTD records them.
DISSOLVED = ['Soviet Union', 'Yugoslavia', 'Czechoslovakia', 'West Germany (FRG)',
             'East Germany (GDR)', 'South Yemen', 'Zaire', 'Rhodesia', 'New Hebrides',
             "People's Republic of the Congo", 'Serbia-Montenegro', 'South Vietnam',
             'North Yemen']


def main(raw_dir='data/raw', out='data/panel_country_year_target.csv'):
    raw = pd.read_csv(f'{raw_dir}/terrorist-attacks-by-target.csv')
    reg = pd.read_csv(f'{raw_dir}/terrorist-incidents.csv')
    d = raw[~raw.Entity.isin(AGGREGATES)].copy()
    p = pd.DataFrame({'country': d.Entity.values, 'year': d.Year.values})
    for k, col in SOURCE_TYPES.items():
        # a blank cell means that no attack of that type was recorded
        p[k] = d[col].fillna(0).astype(int).values
    p['UNK'] = d['Unknown'].fillna(0).astype(int).values
    p['N'] = p[list(SOURCE_TYPES)].sum(axis=1)
    r = reg[['Entity', 'Year', 'World region according to OWID']].rename(
        columns={'Entity': 'country', 'Year': 'year', 'World region according to OWID': 'region'})
    p = p.merge(r, on=['country', 'year'], how='left')
    mode = p.dropna(subset=['region']).groupby('country').region.agg(lambda s: s.mode().iloc[0])
    p['region'] = p.country.map(mode).fillna(p.country.map(REGION_FIX))
    assert p.region.notna().all()
    p = p.sort_values(['country', 'year']).reset_index(drop=True)
    p.to_csv(out, index=False)
    return p


if __name__ == '__main__':
    p = main()
    print(p.shape, p.country.nunique(), p.N.sum(), p.UNK.sum())
