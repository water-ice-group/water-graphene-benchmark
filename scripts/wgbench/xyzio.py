"""Streaming reader for (extended) XYZ trajectories.

The production trajectories behind the paper are ~30 GB each (250 000 frames of
580 atoms), so nothing here loads a whole trajectory. Frames come out in
batches, and only the numeric columns that are asked for are parsed, with
pandas' C tokenizer doing the work.

Supported input
---------------
* Extended XYZ as written by ASE: a ``Lattice="..."`` and a
  ``Properties=species:S:1:pos:R:3:...`` key in every comment line. Velocities
  are taken from a ``vel``/``velocities`` column if there is one, otherwise
  from ``momenta`` divided by the atomic masses (what ASE writes). Forces come
  from ``forces``/``force``.
* Plain XYZ (symbol x y z), with the cell given on the command line.

Units are those of ASE: positions in angstrom, forces in eV/angstrom.
Velocities are only ever used up to a constant factor (the VDOS is normalised
to unit area), so their unit does not matter.

The number of atoms, the species and their order must not change along a
trajectory.
"""

from __future__ import annotations

import io
import itertools
import shlex
from dataclasses import dataclass, field

import numpy as np

try:
    import pandas as pd
except ImportError:          # pragma: no cover - pandas is a hard requirement
    pd = None

# ASE's masses for the elements that appear in these systems, so that
# velocities recovered from momenta are exactly what ASE would give.
ASE_MASSES = {"H": 1.008, "C": 12.011, "O": 15.999, "D": 2.014}


@dataclass
class XYZLayout:
    """What the first frame of a file says about all of its frames."""
    natoms: int
    symbols: np.ndarray                     # (natoms,) str
    cell: np.ndarray | None                 # (3,) orthorhombic box lengths
    columns: dict = field(default_factory=dict)   # name -> first column idx
    velocity_source: str | None = None      # "vel" | "momenta" | None
    has_forces: bool = False


def _parse_comment(line: str) -> dict:
    """key=value pairs of an extended-XYZ comment line (quotes respected)."""
    out = {}
    try:
        tokens = shlex.split(line)
    except ValueError:
        tokens = line.split()
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _cell_from_lattice(lattice: str) -> np.ndarray:
    vals = np.array([float(x) for x in lattice.split()], dtype=float)
    if vals.size != 9:
        raise ValueError(f"Lattice needs 9 numbers, got {vals.size}")
    m = vals.reshape(3, 3)
    off = m - np.diag(np.diag(m))
    if np.any(np.abs(off) > 1e-8):
        raise ValueError("only orthorhombic cells are supported, got "
                         f"Lattice=\"{lattice}\"")
    return np.diag(m).copy()


def _columns_from_properties(props: str) -> dict:
    """Properties=species:S:1:pos:R:3:... -> {name: (first_col, ncols)}."""
    parts = props.split(":")
    if len(parts) % 3:
        raise ValueError(f"malformed Properties string: {props}")
    cols, i = {}, 0
    for name, _typ, n in zip(parts[0::3], parts[1::3], parts[2::3]):
        n = int(n)
        cols[name] = (i, n)
        i += n
    return cols


def read_layout(path: str, cell=None) -> XYZLayout:
    """Inspect the first frame of `path`."""
    with open(path, "r") as f:
        natoms = int(f.readline().split()[0])
        comment = f.readline()
        first = [f.readline().split() for _ in range(natoms)]
    if len(first) != natoms or any(len(r) < 4 for r in first):
        raise ValueError(f"{path}: first frame is truncated or malformed")
    symbols = np.array([r[0] for r in first])

    kv = _parse_comment(comment)
    if "Properties" in kv:
        props = _columns_from_properties(kv["Properties"])
    else:
        props = {"species": (0, 1), "pos": (1, 3)}

    columns = {}
    for want, aliases in (("pos", ("pos", "positions")),
                          ("vel", ("vel", "velo", "velocities")),
                          ("momenta", ("momenta",)),
                          ("forces", ("forces", "force", "frc"))):
        for a in aliases:
            if a in props:
                start, n = props[a]
                if n != 3:
                    raise ValueError(f"{path}: column {a} has {n} components")
                columns[want] = start
                break
    if "pos" not in columns:
        raise ValueError(f"{path}: no positions in Properties")

    if cell is not None:
        box = np.asarray(cell, float).reshape(3)
    elif "Lattice" in kv:
        box = _cell_from_lattice(kv["Lattice"])
    else:
        box = None

    vsrc = "vel" if "vel" in columns else ("momenta" if "momenta" in columns
                                           else None)
    return XYZLayout(natoms=natoms, symbols=symbols, cell=box,
                     columns=columns, velocity_source=vsrc,
                     has_forces="forces" in columns)


def count_frames(path: str, natoms: int) -> int:
    """Number of complete frames, from the line count (fast, no parsing)."""
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 24)
            if not buf:
                break
            n += buf.count(b"\n")
    return n // (natoms + 2)


def iter_frames(path: str, want=("pos",), batch: int = 2000, cell=None,
                max_frames: int | None = None, layout: XYZLayout | None = None):
    """Yield dicts of arrays, `batch` frames at a time.

    Each yielded dict has, for every name in `want` that the file carries,
    an array of shape (n_batch, natoms, 3):

        "pos"     positions (angstrom)
        "vel"     velocities (from a velocity column, or momenta / mass)
        "forces"  forces (eV / angstrom)

    plus "start", the index of the first frame of the batch.
    """
    if pd is None:
        raise ImportError("pandas is required to read trajectories")
    lay = layout or read_layout(path, cell=cell)
    n = lay.natoms
    lpf = n + 2

    plan = []                                   # (key, first col)
    for key in want:
        if key == "pos":
            plan.append(("pos", lay.columns["pos"]))
        elif key == "vel":
            if lay.velocity_source is None:
                raise ValueError(f"{path}: no velocities or momenta stored")
            plan.append(("vel", lay.columns[lay.velocity_source]))
        elif key == "forces":
            if not lay.has_forces:
                raise ValueError(f"{path}: no forces stored")
            plan.append(("forces", lay.columns["forces"]))
        else:
            raise ValueError(f"unknown field {key!r}")
    usecols = sorted({c + k for _, c in plan for k in range(3)})
    pos_in_use = {c: i for i, c in enumerate(usecols)}

    inv_mass = None
    if "vel" in want and lay.velocity_source == "momenta":
        try:
            m = np.array([ASE_MASSES[s] for s in lay.symbols], float)
        except KeyError as e:
            raise ValueError(f"no mass for element {e} (add it to "
                             "ASE_MASSES)") from None
        inv_mass = (1.0 / m)[None, :, None]

    done = 0
    with open(path, "rb") as f:
        while True:
            k = batch if max_frames is None else min(batch, max_frames - done)
            if k <= 0:
                break
            lines = list(itertools.islice(f, lpf * k))
            nfr = len(lines) // lpf
            if nfr == 0:
                break
            body = b"".join(b"".join(lines[i * lpf + 2:(i + 1) * lpf])
                            for i in range(nfr))
            arr = pd.read_csv(io.BytesIO(body), delim_whitespace=True,
                              header=None, usecols=usecols,
                              dtype=np.float64, engine="c").to_numpy()
            if arr.shape[0] != nfr * n:
                raise ValueError(f"{path}: frame near {done} is malformed")
            arr = arr.reshape(nfr, n, len(usecols))
            out = {"start": done}
            for key, c in plan:
                j = pos_in_use[c]
                block = arr[:, :, j:j + 3]
                if key == "vel" and inv_mass is not None:
                    block = block * inv_mass
                out[key] = np.ascontiguousarray(block)
            yield out
            done += nfr
            if len(lines) < lpf * k:            # end of file
                break
