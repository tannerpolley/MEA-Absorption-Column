"""Evaluate both liquid packages at identical retained Fit-A profile states."""

import pandas as pd

from run import CASES, OUT
from mea_absorption_column.Thermodynamics.enrtl import EnrtlLiquid
from mea_absorption_column.config.column import ENRTL_PRESETS


def main():
    rows = []
    for name, preset in ENRTL_PRESETS.items():
        liquid = EnrtlLiquid(preset)
        for case in CASES:
            path = OUT/'attempts'/f'{case}_fit_a_both_21'/'profile.csv.gz'
            for r in pd.read_csv(path).itertuples():
                state = liquid.solve(r.Tl, (r.Fl_CO2, r.Fl_MEA, r.Fl_H2O))
                _, c = liquid.species_properties(state, r.rho_mol_l)
                rows.append(dict(case=case, z=r.Position, preset=preset, liquid_K=r.Tl,
                                 loading=r.Fl_CO2/r.Fl_MEA, f_fitA_Pa=r.fl_CO2, f_enrtl_Pa=state.fugacity_CO2_Pa,
                                 C_CO2_fitA_mol_m3=r.Cl_CO2_true, C_CO2_enrtl_mol_m3=c[0],
                                 C_MEA_fitA_mol_m3=r.Cl_MEA_true, C_MEA_enrtl_mol_m3=c[1],
                                 H_fitA_Pa_m3_mol=r.H_CO2_mix, H_enrtl_Pa_m3_mol=state.fugacity_CO2_Pa/c[0],
                                 inside_evaluator_domain=state.in_validated_domain))
    pd.DataFrame(rows).to_csv(OUT/'fixed_state.csv.gz',index=False,compression={'method':'gzip','mtime':0})


if __name__ == '__main__':
    main()
