# %%
# Check that rcb_nlp.FluxResidual zeroes out (in the radiative zone) on known
# cloud-free Sonora Diamondback solutions.
import os
import sys
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('picaso_refdata', os.path.expanduser('~/picaso/reference/'))
os.environ.setdefault('PYSYN_CDBS', os.path.join(os.environ['picaso_refdata'], 'grp/redcat/trds'))

import numpy as np
import astropy.units as u
import picaso.justdoit as jdi
from picaso.rcb_nlp import FluxResidual

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from load_diamondback import read_diamondback_structure, diamondback_datapath, readInFile, attached_regex


def find_rcb_diamondback_nc(teff, grav_ms2):
    # load_diamondback.find_rcb_diamondback always prepends 'f' to fsed, so it can't read the 'nc' files
    lines = readInFile(os.path.join(diamondback_datapath, f"diamondback_allmodels/t{teff}g{grav_ms2}nc_m0.0_co1.0.out"))
    for line in reversed(lines):
        m = attached_regex.match(line)
        if m:
            return int(m[1])
    raise ValueError("no RCB found")

TOLF = 5e-3  # t_start's fractional flux tolerance

ck_db = os.path.join(os.environ['picaso_refdata'], 'opacities', 'preweighted', 'sonora_2121grid_feh0.0_co0.46.hdf5')
opacity_ck = jdi.opannection(ck_db=ck_db, method='preweighted')


def residual_for(teff, grav_ms2):
    df = read_diamondback_structure(teff, grav_ms2, "nc")
    pressure, temperature = np.array(df['P'], dtype=float), np.array(df['T'], dtype=float)
    rcb_fortran = find_rcb_diamondback_nc(teff, grav_ms2)

    bundle = jdi.inputs(calculation="browndwarf", climate=True)
    bundle.gravity(gravity=grav_ms2, gravity_unit=u.Unit('m/(s**2)'))
    bundle.effective_temp(teff)
    bundle.inputs_climate(temp_guess=temperature, pressure=pressure, rcb_guess=rcb_fortran - 1, rfacv=0.0)
    bundle.atmosphere(mh=1, cto_relative=1, chem_method='visscher')

    fr = FluxResidual.from_bundle(bundle, opacity_ck, temperature=temperature)
    return pressure, temperature, rcb_fortran, fr, fr(temperature)


def picaso_control(teff, grav_ms2):
    """
    Converge PICASO's own climate() on the Diamondback grid (starting from the Diamondback
    profile), then evaluate FluxResidual on that answer. This isolates FluxResidual from any
    opacity/chemistry mismatch between Diamondback (EGP, 1460-window k-tables) and PICASO.
    """
    df = read_diamondback_structure(teff, grav_ms2, "nc")
    pressure, temperature = np.array(df['P'], dtype=float), np.array(df['T'], dtype=float)
    rcb_fortran = find_rcb_diamondback_nc(teff, grav_ms2)

    bundle = jdi.inputs(calculation="browndwarf", climate=True)
    bundle.gravity(gravity=grav_ms2, gravity_unit=u.Unit('m/(s**2)'))
    bundle.effective_temp(teff)
    bundle.inputs_climate(temp_guess=temperature, pressure=pressure, rcb_guess=rcb_fortran - 3, rfacv=0.0)
    bundle.atmosphere(mh=1, cto_relative=1, chem_method='visscher')
    out = bundle.climate(opacity_ck, verbose=False)
    T_picaso = np.array(out['temperature'], dtype=float)
    rcb_picaso = out['cvz_locs'][1]

    fr = FluxResidual.from_bundle(bundle, opacity_ck, temperature=T_picaso)
    return pressure, T_picaso, rcb_picaso, fr(T_picaso), out


if __name__ == "__main__":
    control = '--picaso-control' in sys.argv
    sys.argv = [a for a in sys.argv if a != '--picaso-control']
    cases = [(teff, g) for teff in (900, 1000, 1300, 1600, 2000, 2400) for g in (100, 1000)]
    if len(sys.argv) > 1:
        cases = [tuple(map(int, a.split(','))) for a in sys.argv[1:]]
    print(f"{'teff':>5} {'g':>5} {'rcb':>4} {'max|r| rad':>11} {'rms r rad':>10} {'argmax':>6} {'max|r| conv':>11}")
    for teff, g in cases:
        pressure, temperature, rcb, fr, r = residual_for(teff, g)
        # Fortran RCB is 1-based; radiative rows in t_start layout are r[0..rcb-1] (0-based rcb-1 = nstr[1])
        rad = r[:rcb]
        conv = r[rcb:]
        print(f"{teff:5d} {g:5d} {rcb:4d} {np.max(np.abs(rad)):11.2e} {np.sqrt(np.mean(rad**2)):10.2e} "
              f"{np.argmax(np.abs(rad)):6d} {np.max(np.abs(conv)) if len(conv) else np.nan:11.2e}")
        if control:
            _, T_p, rcb_p, r_p, out = picaso_control(teff, g)
            rad_p = r_p[:rcb_p + 1]  # t_start radiative rows: r[0..nstr[1]]
            print(f"  PICASO control: converged={out['converged']} rcb(nstr[1])={rcb_p} "
                  f"max|r| rad={np.max(np.abs(rad_p)):.2e}  max|T_picaso/T_db - 1|={np.max(np.abs(T_p/temperature - 1)):.3f}")
        if os.getenv('RESIDUAL_OUTDIR'):
            np.save(os.path.join(os.environ['RESIDUAL_OUTDIR'], f"r_t{teff}g{g}.npy"),
                    np.vstack([pressure, temperature, r]))
