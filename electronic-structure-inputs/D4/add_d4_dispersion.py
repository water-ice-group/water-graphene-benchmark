# The script that added the D4 dispersion correction to the training data of
# BLYP-D4, PBE-D4, revPBE-D4 and r2SCAN-D4 (see ../README.md). The CP2K
# calculations of those four were run WITHOUT dispersion (their inputs keep
# the DFTD4 block commented out); this adds D4 energies and forces from the
# dftd4 package on top. Used verbatim for both generations of training data,
# except that each run listed only the functionals it processed; here the
# mapping lists all four.
"""
add-disp-gen.py

Walks each functional subfolder (BLYP-D4, PBE-D4, revPBE-D4), reads the
input.extxyz inside, adds the corresponding D4 dispersion correction to
energy and forces (and stress if present), and writes the result to
input-with-dispersion.extxyz in the same subfolder.
"""

from pathlib import Path
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator
from dftd4.ase import DFTD4
from ase import units
from tqdm import tqdm

# --- Configuration ---------------------------------------------------------

# Map subfolder name -> dftd4 method/xc keyword.
# DFTD4 expects the functional name in lowercase (e.g. 'blyp', 'pbe', 'revpbe').
FUNCTIONALS = {
    'BLYP-D4':   'blyp',
    'PBE-D4':    'pbe',
    'revPBE-D4': 'revpbe',
    'r2SCAN-D4': 'r2scan',
}

INPUT_NAME  = 'input.extxyz'
OUTPUT_NAME = 'input-with-dispersion.extxyz'
LOG_NAME    = 'dispersion-summary.txt'

DAMPING = 'zero'
CUTOFF  = 15.0 * units.Ang

# Root = directory the script lives in
ROOT = Path(__file__).resolve().parent

# --- Per-frame worker ------------------------------------------------------

def add_dispersion_to_frame(frame, d4_calc):
    """Return a new Atoms with energy/forces/stress = base + D4."""
    # Base energy
    if 'energy' in frame.info:
        base_energy = frame.info['energy']
    else:
        base_energy = frame.get_potential_energy()

    # Base forces
    if 'forces' in frame.arrays:
        base_forces = frame.arrays['forces'].copy()
    else:
        base_forces = frame.get_forces().copy()

    # Base stress (optional)
    base_stress = None
    if frame.calc is not None and 'stress' in getattr(frame.calc, 'results', {}):
        base_stress = frame.calc.results['stress'].copy()

    # D4 contributions
    frame.calc = d4_calc
    d4_energy = frame.get_potential_energy()
    d4_forces = frame.get_forces()
    d4_stress = None
    if base_stress is not None:
        try:
            d4_stress = frame.get_stress()
        except Exception:
            d4_stress = None

    # Combine
    total_energy = base_energy + d4_energy
    total_forces = base_forces + d4_forces
    total_stress = (base_stress + d4_stress) if (base_stress is not None and d4_stress is not None) else None

    # Attach a SinglePointCalculator so writers pick up the combined results
    results = {'energy': total_energy, 'forces': total_forces}
    if total_stress is not None:
        results['stress'] = total_stress
    frame.calc = SinglePointCalculator(frame, **results)

    # Traceability metadata
    frame.info['dispersion'] = d4_energy
    frame.info['energy_with_dispersion'] = total_energy

    return frame, base_energy, d4_energy, total_energy

# --- Per-folder driver -----------------------------------------------------

def process_folder(folder: Path, xc: str):
    in_path  = folder / INPUT_NAME
    out_path = folder / OUTPUT_NAME
    log_path = folder / LOG_NAME

    if not in_path.exists():
        print(f"  [skip] {in_path} not found")
        return

    # If output exists, remove it so we don't append to a stale file
    if out_path.exists():
        out_path.unlink()

    print(f"\n=== {folder.name}  (xc={xc}) ===")
    frames = read(in_path, index=':')

    d4_calc = DFTD4(method=xc, damping=DAMPING, xc=xc, cutoff=CUTOFF)

    with open(log_path, 'w') as f:
        f.write('Frame    Base Energy (eV)    D4 Dispersion (eV)    Total (eV)\n')

        pbar = tqdm(frames, desc=f"{folder.name}", unit="frame")
        for i, frame in enumerate(pbar):
            frame, e_base, e_disp, e_tot = add_dispersion_to_frame(frame, d4_calc)
            f.write(f'{i+1:5d}    {e_base:.6f}    {e_disp:.6f}    {e_tot:.6f}\n')
            pbar.set_postfix(disp=f"{e_disp:.4f} eV")
            write(out_path, frame, append=True)

    print(f"  wrote {out_path} ({len(frames)} frames)")
    print(f"  log:  {log_path}")

# --- Main ------------------------------------------------------------------

def main():
    for subdir, xc in FUNCTIONALS.items():
        process_folder(ROOT / subdir, xc)
    print("\nAll done.")

if __name__ == '__main__':
    main()
