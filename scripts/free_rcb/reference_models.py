"""
Shared setup for the free-RCB scripts: PICASO's converged cloudless reference models in
data/unified_restart (made by scripts/unified.py), and a FluxResidual built the same way
(preweighted sonora_2121grid_feh0.0_co0.46 opacities, Visscher chemistry, mh=1, cto_relative=1).
"""
import json
import os
import warnings
from collections import namedtuple

warnings.filterwarnings('ignore')
os.environ.setdefault('picaso_refdata', os.path.expanduser('~/picaso/reference/'))
os.environ.setdefault('PYSYN_CDBS', os.path.join(os.environ['picaso_refdata'], 'grp/redcat/trds'))

import astropy.units as u
import h5py
import numpy as np
import picaso.justdoit as jdi
from picaso.rcb_nlp import FluxResidual, AdiabatBilinear
from picaso.climate import make_adiabat_bundle

PICASO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESTART = os.path.join(PICASO_ROOT, 'data', 'unified_restart')

FEH = float(os.environ.get('RCB_FEH', 0.0))      # [M/H] of every bundle made here (opacities and chemistry)
ck_db = os.path.join(os.environ['picaso_refdata'], 'opacities', 'preweighted',
                     f'sonora_2121grid_feh{FEH}_co0.46.hdf5')
opacity_ck = jdi.opannection(ck_db=ck_db, method='preweighted')

_cp = json.load(open(os.path.join(os.environ['picaso_refdata'], 'climate_INPUTS',
                                  'specific_heat_p_adiabat_grad.json')))
AdiabatBundle = make_adiabat_bundle(
    np.array(_cp['temperature']), np.array(_cp['pressure']),
    np.array(_cp['adiabat_grad']), np.array(_cp['specific_heat']))
adiabat = AdiabatBilinear.from_bundle(AdiabatBundle)   # exactly PICASO's did_grad_cp


def load_restart(tint, grav):
    """(pressure, temperature, cvz_locs, converged) of a converged cloudless PICASO run."""
    with h5py.File(os.path.join(RESTART, f"unified_tint{tint}_grav{grav}_ns_nc.h5")) as f:
        return (np.array(f['pressure']), np.array(f['temperature']), np.array(f['cvz_locs']),
                int(f['converged'][()]))


def make_bundle(tint, grav, pressure, temperature, nstr1):
    """A cloudless brown-dwarf climate bundle set up as scripts/unified.py does."""
    bundle = jdi.inputs(calculation="browndwarf", climate=True)
    bundle.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
    bundle.effective_temp(tint)
    bundle.inputs_climate(temp_guess=np.copy(temperature), pressure=pressure, rcb_guess=nstr1, rfacv=0.0)
    bundle.atmosphere(mh=10 ** FEH if FEH else 1, cto_relative=1, chem_method='visscher')
    return bundle


def load_initial_guess(tint, grav):
    """The initial guess the stored run started from: (pressure, temp_guess, nstr_upper_init)."""
    with h5py.File(os.path.join(RESTART, f"unified_tint{tint}_grav{grav}_ns_nc.h5")) as f:
        return np.array(f['pressure']), np.array(f['temp_guess']), int(f.attrs['nstr_upper_init'])


def build(tint, grav, pressure, temperature, nstr1):
    """FluxResidual with chemistry and opacities frozen at `temperature`."""
    bundle = make_bundle(tint, grav, pressure, temperature, nstr1)
    return FluxResidual.from_bundle(bundle, opacity_ck, temperature=temperature)
