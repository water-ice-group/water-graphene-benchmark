"""RPA/QZ as used in the paper: the RPA/TZ model plus the QZ-TZ Delta-model.

The production simulations summed the two MACE models with ASE's
SumCalculator; this module rebuilds exactly that calculator.

    from rpa_qz import make_calculator
    atoms.calc = make_calculator()            # or make_calculator(device="cpu")

or, to run the paper's protocol with it:

    PYTHONPATH=models/RPA-QZ python scripts/run_simulations.py \
        --calculator rpa_qz:make_calculator ...

The device and precision can also be set with the environment variables
RPA_QZ_DEVICE (default cuda) and RPA_QZ_DTYPE (default float64).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "RPA-TZ", "c-h2o-RPA-n100_stagetwo.model")
DELTA = os.path.join(HERE, "c-h2o-RPA-QZ-previous-RPA_stagetwo.model")


def make_calculator(device=None, default_dtype=None):
    from ase.calculators.mixing import SumCalculator
    from mace.calculators import MACECalculator
    device = device or os.environ.get("RPA_QZ_DEVICE", "cuda")
    default_dtype = default_dtype or os.environ.get("RPA_QZ_DTYPE", "float64")
    return SumCalculator([
        MACECalculator(model_paths=BASE, device=device, default_dtype=default_dtype),
        MACECalculator(model_paths=DELTA, device=device, default_dtype=default_dtype),
    ])
