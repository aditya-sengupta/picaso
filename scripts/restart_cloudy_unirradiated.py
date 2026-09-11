# unifying all the scripts was stupid
# this starts from the irradiated no-cloud runs in restart_cloudless_irradiated.py
# and adds in fixed clouds
# it remains after this to do cloudy unirradiated

# mpiexec -n 64 python -u -m mpi4py scripts/restart_cloudy_irradiated_safe.py

import os
import socket

safe_threads = os.getenv("PICASO_SAFE_THREADS_PER_RANK", "1")
for thread_env in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                   "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_env] = safe_threads

import psutil
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')
import traceback

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import picaso
import picaso.justdoit as jdi
import picaso.justplotit as jpi
import virga
import virga.justdoit as vj
import astropy.units as u
import astropy.constants as c
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from copy import deepcopy
from datetime import datetime
import h5py
import gc
from mpi4py import MPI
from collections import namedtuple

sys.path.append(".")
from out_to_hdf5 import out_to_hdf5
from calculate_t10 import t10, regrid_initial_guess

# codex-written block: gets around recompilation per params in numba
# Reuse bundle classes: Numba specializes on class identity, not just field names.
import picaso.climate as climate_module

def cached_namedtuple_factory(module, initial_types=()): 
    cache = {(cls.__name__, cls._fields): cls for cls in initial_types} 
    def factory(typename, field_names):
        fields = tuple(field_names.replace(",", " ").split() if isinstance(field_names, str) else field_names) 
        key = (typename, fields)
        if key not in cache:
            cache[key] = namedtuple(typename, fields, module=module)
        return cache[key]
    return factory

jdi.namedtuple = cached_namedtuple_factory(jdi.__name__)
climate_module.namedtuple = cached_namedtuple_factory(climate_module.__name__, (climate_module.convergence_criteriaT,))
# end codex-written block

cloudmode = "fixed"
calc_type = "browndwarf"

cloud_species = ["MgSiO3", "Mg2SiO4", "Fe", "Al2O3"]
virga_path = os.getenv('virga')

picaso_path = os.path.dirname(picaso.__path__[0])
__refdata__ = os.getenv('picaso_refdata')

data_path = os.path.join(picaso_path, "data")

mh = '0.0'
CtoO = '0.46'
nlevel = 91
max_attempts = 8
ck_stem = f'sonora_2121grid_feh{mh}_co{CtoO}'
ck_stem += ".hdf5"
ck_db = os.path.join(__refdata__, 'opacities', 'preweighted', ck_stem)

sonora_profile_db = os.path.join(__refdata__,'sonora_grids', 'bobcat', "structures_m+0.0")

# effective^4 = equilibrium^4 + intrinsic^4
tints = np.arange(100, 2401, 50)
fseds = [1, 2, 3, 4, 8]

gravs = [10, 17, 31, 56, 100, 177, 316, 562, 1000, 1778, 3160]
bobcat_temps = np.arange(200, 2401, 100) # it's not quite this, but this'll do fine
bobcat_gravs = np.array([17, 31, 56, 100, 178, 316, 562, 1000, 1780, 3160])

def fsed_str(fsed):
    if fsed == -1:
        return "nc"
    else:
        return "f" + str(fsed)

def fname_from_params(grav, tint, fsed):
    fname_stem = f"unified_tint{tint}_grav{grav}_ns_{fsed_str(fsed)}"
    return os.path.join(args.output_dir or os.path.join(data_path, "unified_restart"), f"{fname_stem}.h5") # codex

def fname_from_params_condensed(grav, tint, fsed):
    fname_stem = f"unified_tint{tint}_grav{grav}_ns_{fsed_str(fsed)}"
    return os.path.join(data_path, "unified_restart_condensed", f"{fname_stem}.h5")

def initial_guess(fname):
    with h5py.File(fname) as f:
        pressure_guess = np.array(f["pressure"])
        temp_guess = np.array(f["temperature"])
        cvz_locs = np.array(f["cvz_locs"])
        if cvz_locs[-2] > 0 and temp_guess[cvz_locs[-2]] < 5199.9 and cvz_locs[5] > cvz_locs[2]:
            nstr_upper = cvz_locs[-2]
        else:
            nstr_upper = cvz_locs[1]

    return pressure_guess, temp_guess, nstr_upper

# codex-written function; i put in each of these intermediate checks myself, this just unifies them
def completed_raw(fname):
    # Validate raw output; a failed or interrupted result must remain eligible.
    try:
        with h5py.File(fname, "r") as f:
            temperature = np.asarray(f["temperature"])
            pressure = np.asarray(f["pressure"])
            return (f["converged"][()] == 1 and temperature.shape == (nlevel,)
                    and pressure.shape == temperature.shape and np.all(np.isfinite(pressure))
                    and np.all(pressure > 0) and np.all(np.diff(pressure) > 0)
                    and np.all(np.isfinite(temperature)) and np.max(temperature) < 5100.0 
                    and "spectrum_output_thermal" in f and "t10" in f.attrs)
    except (OSError, KeyError, ValueError, TypeError): 
        return False 
# end codex-written function

def generate_tasks():
    for grav in gravs:
        for tint in tints:
            for fsed in fseds:
                fname = fname_from_params_condensed(grav, tint, fsed)
                if not os.path.exists(fname) and not completed_raw(fname_from_params(grav, tint, fsed)):
                    yield (grav, tint, fsed)

def run(grav, tint, fsed, opacity_ck, rank=-1):
    fname = fname_from_params(grav, tint, fsed)
    try:
        fname_start = fname_from_params_condensed(grav, tint, -1)
        pressure_start, temperature_start, nstr_upper = initial_guess(fname_start)
        max_pressure = np.max(pressure_start)
        acceptable = False
        attempt = 0
        while not acceptable and attempt < max_attempts:
            attempt += 1
            pressure_grid = np.logspace(np.log10(np.min(pressure_start)), np.log10(max_pressure), nlevel)
            temp_guess = regrid_initial_guess(pressure_start, temperature_start, pressure_grid)
            rcb_pressure = pressure_start[nstr_upper]
            nstr_upper = min(89, np.argmin(np.abs(pressure_grid - rcb_pressure)) + 1) # account for the regrid in picking nstr_upper
            nstr_upper_init = nstr_upper
            temp_guess_init = np.copy(temp_guess)
            print(f"[{grav}, {tint}, {fsed}] attempt={attempt}/{max_attempts} P_bottom={pressure_grid[-1]:.6g} T_guess_max={np.max(temp_guess):.3f} nstr_upper={nstr_upper} rank={rank}") # codex

            cl_run = jdi.inputs(calculation=calc_type, climate = True) # start a calculation - need to not have "brown" in `calculation`. BD almost always means free-floating.
            cl_run.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)')) # input gravity
            cl_run.effective_temp(tint) # input effective temperature
            rfacv = 0.0
            cl_run.inputs_climate(temp_guess=temp_guess, pressure=pressure_grid, rcb_guess=nstr_upper, rfacv=rfacv)
            kz = np.ones_like(pressure_grid) * 1e10 # idk
            virga_planet = vj.Atmosphere(cloud_species, fsed=fsed, mh=1, mmw=2.2)
            virga_planet.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
            virga_planet.ptk(df = pd.DataFrame({'pressure':pressure_grid, 'temperature': temp_guess, 'kz': kz}), kz_min=1e5, latent_heat=True)
            virga_out = vj.compute(virga_planet, as_dict=True, directory=os.path.join(virga_path, "refrind"))
            cl_run.fix_virga_clouds(virga_out)
            cl_run.atmosphere(mh=1, cto_relative=1, chem_method='visscher') # on the fly mixing
            out = cl_run.climate(opacity_ck, save_all_profiles=True, with_spec=True, verbose=False)
            print(f"[{grav}, {tint}, {fsed}] done")
            max_temperature = np.max(out["temperature"])
            acceptable = np.isfinite(max_temperature) and max_temperature < 5100.0
            if not acceptable:
                max_pressure = max_pressure / 2
                print(f"[{grav}, {tint}, {fsed}] too hot, reducing max pressure")
                cl_run = out = temp_guess = temp_guess_init = virga_out = virga_planet = None
                gc.collect()

        if not acceptable:
            raise RuntimeError(f"temperature remained too hot ({max_temperature:.3f} K) after {max_attempts} attempts")

        print(f"[{grav}, {tint}, {fsed}] solver_converged={out['converged']} profiles={np.size(out['all_profiles']) // nlevel}")
        fname_tmp = f"{fname}.tmp.{MPI.Get_processor_name()}.{rank}.{os.getpid()}"
        with h5py.File(fname_tmp, "w") as f:
            f["temp_guess"] = temp_guess_init
            f.attrs["nstr_upper_init"] = nstr_upper_init
            f.attrs["effective_temperature"] = out["spectrum_output"]["effective_temperature"]
            t10_this = t10(pressure_grid, out["temperature"])
            f.attrs["t10"] = t10_this
            print(f"t10 at {grav, tint, fsed} = {t10_this:.3f}")
            out_to_hdf5(out, f)
        os.replace(fname_tmp, fname)

        print(f"[{grav}, {tint}, {fsed}] ✓ Saved to disk")

        del cl_run, out, temp_guess
        if 'temp_guess_init' in locals():
            del temp_guess_init
        if 'temperature_start' in locals():
            del temperature_start
        if 'pressure_start' in locals():
            del pressure_start
        if 'virga_out' in locals():
            del virga_out
        if 'virga_planet' in locals():
            del virga_planet

        return bool(out["converged"] == 1)

    except Exception as e:
        if 'fname_tmp' in locals():
            try:
                os.remove(fname_tmp)
            except OSError:
                pass
        print(f"[{grav}, {tint}, {fsed}] ✗ Error: {e}")
        print(traceback.format_exc())
        return False

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def abort_on_unhandled(exc_type, exc, tb):
    sys.__excepthook__(exc_type, exc, tb)
    if size > 1:
        comm.Abort(1)

sys.excepthook = abort_on_unhandled

# codex-written block: fixes some previous MPI problems with job scheduling.
# Rank zero schedules work; workers request another model as soon as they finish.
tasks = list(generate_tasks()) if rank == 0 else None 
if rank == 0: 
    if len(tasks) != len(set(tasks)): 
        raise RuntimeError("generate_tasks() produced duplicate tasks") 
    pending = len(tasks) 
    print(f"Pending models: {pending}; selected: {len(tasks)}; MPI ranks: {size}") 
task_count = comm.bcast(len(tasks) if rank == 0 else None, root=0) 
if rank == 0: 
    os.makedirs(os.path.join(data_path, "unified_restart"), exist_ok=True) 
comm.Barrier() 
local_completed = 0 
local_failed = 0 
opacity_ck = None 
if size == 1 or rank != 0: 
    started = perf_counter() 
    opacity_ck = jdi.opannection(ck_db=ck_db, method='preweighted') 

if size == 1: 
    for grav, tint, fsed in tasks: 
        result = run(grav, tint, fsed, opacity_ck, rank) 
        local_completed += int(result) 
        local_failed += int(not result) 
elif rank == 0: 
    pending_tasks = iter(tasks) 
    active = 0 
    for worker in range(1, size): 
        task = next(pending_tasks, None) 
        comm.send(task, dest=worker, tag=1) 
        active += int(task is not None) 
    while active: 
        while not comm.Iprobe(source=MPI.ANY_SOURCE, tag=2): 
            sleep(0.05) 
        status = MPI.Status() 
        comm.recv(source=MPI.ANY_SOURCE, tag=2, status=status) 
        task = next(pending_tasks, None) 
        comm.send(task, dest=status.Get_source(), tag=1) 
        if task is None: 
            active -= 1 
else: 
    while True: 
        task = comm.recv(source=0, tag=1) 
        if task is None: 
            break 
        result = run(*task, opacity_ck, rank) 
        local_completed += int(result) 
        local_failed += int(not result) 
        comm.send(result, dest=0, tag=2) 
# end codex-written block


completed = comm.allreduce(local_completed, op=MPI.SUM)
failed = comm.allreduce(local_failed, op=MPI.SUM)

if rank == 0:
    print(f"\n=== Summary ===")
    print(f"Total Completed: {completed}")
    print(f"Total Failed: {failed}")

if failed:
    sys.exit(1)
