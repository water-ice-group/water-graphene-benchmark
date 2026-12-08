"""The six observables of the scoring framework, computed from trajectories.

Each observable is an *accumulator*: it is fed batches of frames as the
trajectory streams past (see ``xyzio.iter_frames``) and turned into its final
form by ``result()``.  One pass over a trajectory therefore serves all of them.

Every convention below reproduces the analysis that produced the paper's
numbers, so that a new model's observables can be compared directly with the
stored reference observables.  Where the original code is not ours (mdtraj,
MDAnalysis, the Fortran ssVVCF code) the conventions are restated here and the
re-implementation was checked against the original on the production
trajectories (see ``scripts/validation``).

====================  ===================================================
observable            original implementation it reproduces
====================  ===================================================
RDF                   ``mdtraj.compute_rdf``: 150 bins on (0, L_min/2),
                      minimum image, normalised by the number of pairs and
                      the full cell volume.  **r is in nm.**
density profile       ``MDAnalysis LinearDensity`` (binsize 0.1 A, every
                      10th frame), mass density in g cm^-3, atoms wrapped
                      into the cell, z = bin index * binsize.
orientation           <cos theta>(z) of the water dipole (O -> midpoint of
                      its two nearest H) against the distance from the
                      graphene sheet, every 20th frame, 100 bin edges
                      spanning the sampled distances.
VDOS                  velocity autocorrelation, averaged over the atoms of
                      a species, Hann window of 2 ps, 2 ps of zero padding,
                      |FFT|, normalised to unit sum.
VSFG                  ssVVCF (Ohto et al., JCP 143, 124702 (2015)) as in
                      the Fortran code ``ssVVCF_new``: self terms only,
                      finite-difference velocities, slab centred on the mean
                      O height, a sine-ramp surface window, 1 ps of
                      correlation, sin^2 time window, cosine transform.
                      (The non-Condon factor, the Q(w)/w^2 prefactor and the
                      normalisation are applied at scoring time, in
                      benchmark_all_references._preprocess_simulated.)
friction              Green-Kubo, from the total in-plane force on the wall
                      atoms (everything that is neither O nor H).
====================  ===================================================
"""

from __future__ import annotations

import warnings

import numpy as np

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def mic(d, box):
    """Minimum-image displacement in an orthorhombic box (any shape [..., 3])."""
    return d - box * np.round(d / box)


def _frames_in_batch(start, nfr, stride):
    """Indices (within a batch) of the global frames start..start+nfr-1 that
    are multiples of `stride`."""
    first = (-start) % stride
    return np.arange(first, nfr, stride)


class _LagCorrelator:
    """Accumulate S[k] = sum_t sum_j x_j(t) * y_j(t - k), k = 0..maxlag-1.

    The sum over t runs over every pair of frames the stream has seen, i.e.
    t - k >= 0. Frames arrive in batches; each batch is correlated with itself
    and with the `maxlag - 1` frames before it through one matrix product, and
    the lag-k sums are read off the diagonals. This is exact (no FFT
    wrap-around) and needs O(maxlag * ncols) memory, whatever the length of
    the trajectory.
    """

    def __init__(self, maxlag: int, ncols: int, symmetric: bool = False):
        self.maxlag = int(maxlag)
        self.ncols = int(ncols)
        self.symmetric = symmetric       # y is x (autocorrelation)
        self.S = np.zeros(self.maxlag)
        self.hy = np.zeros((0, ncols))
        self.n = 0

    def add(self, x, y=None):
        x = np.asarray(x, float)
        y = x if (y is None or self.symmetric) else np.asarray(y, float)
        B = x.shape[0]
        if B == 0:
            return
        ys = np.concatenate([self.hy, y], axis=0)        # (H + B, ncols)
        H = ys.shape[0] - B
        W = ys.shape[0]
        # G[i, j] = x[i] . ys[j]; batch frame i is row H + i of ys, so lag k
        # pairs sit on G[i, H + i - k], a diagonal of stride W + 1
        G = np.ascontiguousarray(x @ ys.T).ravel()
        for k in range(min(self.maxlag, W)):
            i0 = max(0, k - H)
            if i0 >= B:
                break
            start = i0 * (W + 1) + H - k
            self.S[k] += G[start::W + 1][:B - i0].sum()
        keep = self.maxlag - 1
        self.hy = ys[-keep:] if keep > 0 else ys[:0]
        self.n += B


# ---------------------------------------------------------------------------
# RDF
# ---------------------------------------------------------------------------

RDF_PAIRS = (("O", "O"), ("H", "O"), ("H", "H"))


class RDF:
    """Element-pair RDFs, mdtraj conventions (r and the box in nm)."""

    def __init__(self, symbols, box, stride=20, n_bins=150, pairs=RDF_PAIRS):
        self.symbols = np.asarray(symbols)
        self.box_nm = np.asarray(box, float) / 10.0
        self.stride = int(stride)
        self.r_max = self.box_nm.min() / 2.0
        self.n_bins = int(n_bins)
        self.edges = np.linspace(0.0, self.r_max, self.n_bins + 1)
        self.pairs = pairs
        self.idx = {}
        for a, b in pairs:
            ia = np.where(self.symbols == a)[0]
            ib = np.where(self.symbols == b)[0]
            self.idx[(a, b)] = (ia, ib)
        self.hist = {p: np.zeros(self.n_bins) for p in pairs}
        self.inv_vol_sum = 0.0
        self.n_frames = 0

    def _npairs(self, a, b):
        ia, ib = self.idx[(a, b)]
        return len(ia) * (len(ia) - 1) // 2 if a == b else len(ia) * len(ib)

    def add(self, batch):
        pos = batch["pos"]
        for i in _frames_in_batch(batch["start"], pos.shape[0], self.stride):
            x = pos[i] / 10.0
            for (a, b) in self.pairs:
                ia, ib = self.idx[(a, b)]
                d = mic(x[ia][:, None, :] - x[ib][None, :, :], self.box_nm)
                r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
                if a == b:
                    r = r[np.triu_indices(len(ia), k=1)]
                h, _ = np.histogram(r, bins=self.n_bins,
                                    range=(0.0, self.r_max))
                self.hist[(a, b)] += h
            self.inv_vol_sum += 1.0 / np.prod(self.box_nm)
            self.n_frames += 1

    def result(self):
        r = 0.5 * (self.edges[1:] + self.edges[:-1])
        V = (4.0 / 3.0) * np.pi * (self.edges[1:] ** 3 - self.edges[:-1] ** 3)
        out = {}
        for (a, b) in self.pairs:
            norm = self._npairs(a, b) * self.inv_vol_sum * V
            out[f"{a}-{b}"] = (r.copy(), self.hist[(a, b)] / norm)
        return out


# ---------------------------------------------------------------------------
# Density profile
# ---------------------------------------------------------------------------

# MDAnalysis' masses (tables.masses), which LinearDensity weights by.
MDA_MASSES = {"H": 1.008, "C": 12.011, "O": 15.999}
N_AVOGADRO = 6.02214076e23        # MDAnalysis.units.constants


class Density:
    """Mass-density profile along z per element (MDAnalysis LinearDensity)."""

    def __init__(self, symbols, box, stride=10, binsize=0.1,
                 elements=("O", "H", "C")):
        self.symbols = np.asarray(symbols)
        # MDAnalysis keeps the box in float32; the bin count follows from it
        self.box = np.asarray(box, np.float32).astype(float)
        self.stride = int(stride)
        self.binsize = float(binsize)
        bins = (np.asarray(box, np.float32) // np.float32(binsize)).astype(int)
        self.nbins = int(bins.max())
        self.slice_vol = float(np.prod(self.box)) / bins[2]
        self.zmax = float(self.box.max())
        self.elements = [e for e in elements if np.any(self.symbols == e)]
        self.idx = {e: np.where(self.symbols == e)[0] for e in self.elements}
        self.hist = {e: np.zeros(self.nbins) for e in self.elements}
        self.n_frames = 0

    def add(self, batch):
        pos = batch["pos"]
        for i in _frames_in_batch(batch["start"], pos.shape[0], self.stride):
            for e in self.elements:
                z = pos[i, self.idx[e], 2].astype(np.float32).astype(float)
                z = z - np.floor(z / self.box[2]) * self.box[2]
                h, _ = np.histogram(z, bins=self.nbins,
                                    range=(0.0, self.zmax),
                                    weights=np.full(z.size, MDA_MASSES[e]))
                self.hist[e] += h
            self.n_frames += 1

    def result(self):
        k = N_AVOGADRO * 1e-24
        z = np.arange(self.nbins) * self.binsize
        return {e: (z.copy(), self.hist[e] / self.n_frames / (k * self.slice_vol))
                for e in self.elements}


# ---------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------


class Orientation:
    """cos(theta) of every water dipole and the O-wall distance, per frame."""

    def __init__(self, symbols, box, stride=20, wall_z=None):
        self.symbols = np.asarray(symbols)
        self.box = np.asarray(box, float)
        self.stride = int(stride)
        self.iO = np.where(self.symbols == "O")[0]
        self.iH = np.where(self.symbols == "H")[0]
        self.wall_z = wall_z
        self.cos, self.dist = [], []

    def add(self, batch):
        pos = batch["pos"]
        for i in _frames_in_batch(batch["start"], pos.shape[0], self.stride):
            x = pos[i]
            if self.wall_z is None:
                # the lowest atom of the first analysed frame: the sheet
                self.wall_z = float(x[:, 2].min())
            xo, xh = x[self.iO], x[self.iH]
            d = mic(xh[None, :, :] - xo[:, None, :], self.box)  # (nO, nH, 3)
            r2 = np.einsum("ijk,ijk->ij", d, d)
            two = np.argpartition(r2, 1, axis=1)[:, :2]
            rows = np.arange(len(self.iO))[:, None]
            v = 0.5 * d[rows, two].sum(axis=1)                   # O -> H-midpoint
            self.cos.append(v[:, 2] / np.linalg.norm(v, axis=1))
            self.dist.append(np.abs(self.wall_z - xo[:, 2]))

    @staticmethod
    def average_costheta_vs_z(ori, dist, nbins=100):
        """average_costheta_vs_z_from_arrays() of the original analysis."""
        dist = np.asarray(dist).flatten()
        ori = np.asarray(ori).flatten()
        m = ~np.isnan(dist) & ~np.isnan(ori)
        dist, ori = dist[m], ori[m]
        bins = np.linspace(dist.min(), dist.max(), nbins)
        zc = 0.5 * (bins[:-1] + bins[1:])
        avg = np.full(len(zc), np.nan)
        for i in range(len(zc)):
            mb = (dist >= bins[i]) & (dist < bins[i + 1])
            if np.any(mb):
                avg[i] = np.mean(ori[mb])
        return zc, avg

    def result(self):
        ori = np.array(self.cos)
        dist = np.array(self.dist)
        z, avg = self.average_costheta_vs_z(ori, dist)
        return {"water": (z, avg), "_raw_distances": dist}


# ---------------------------------------------------------------------------
# VDOS
# ---------------------------------------------------------------------------


def acf_to_spectrum(acf_pos_lags, dt_fs, Dt=2000.0, Dt_pad=2000.0):
    """get_spectra() of the original analysis, from the k >= 0 half of a
    symmetric autocorrelation function (k = 0 .. nw at least)."""
    c = 299792458.0
    nw = int(Dt / dt_fs / 2.0)
    npad = int(Dt_pad / dt_fs / 2.0)
    half = np.asarray(acf_pos_lags, float)[:nw + 1]
    data = np.concatenate([half[:0:-1], half])          # lags -nw .. nw
    ww = 2 * nw + 1
    data = data * np.hanning(ww)
    data = np.pad(data, (npad + 1, npad), "constant", constant_values=0.0)
    freq = np.fft.rfftfreq(data.size, d=1e-15 * dt_fs)
    inten = np.abs(np.fft.rfft(data))
    inten = inten / inten.sum()
    return freq / (100.0 * c), inten


class VDOS:
    """Vibrational density of states per element, from the velocities."""

    def __init__(self, symbols, dt_fs, stride=1, Dt=2000.0, Dt_pad=2000.0,
                 elements=("O", "H")):
        self.symbols = np.asarray(symbols)
        self.stride = int(stride)
        self.dt = float(dt_fs) * self.stride             # fs between samples
        self.Dt, self.Dt_pad = Dt, Dt_pad
        self.nw = int(Dt / self.dt / 2.0)
        self.elements = [e for e in elements if np.any(self.symbols == e)]
        self.idx = {e: np.where(self.symbols == e)[0] for e in self.elements}
        self.corr = {e: _LagCorrelator(self.nw + 1, 3 * len(self.idx[e]),
                                       symmetric=True)
                     for e in self.elements}

    def add(self, batch):
        vel = batch["vel"]
        sel = _frames_in_batch(batch["start"], vel.shape[0], self.stride)
        if sel.size == 0:
            return
        v = vel[sel]
        for e in self.elements:
            x = v[:, self.idx[e], :].reshape(len(sel), -1)
            self.corr[e].add(x)

    def result(self):
        out = {}
        for e in self.elements:
            c = self.corr[e]
            N = c.n
            if N <= self.nw:
                raise ValueError(f"VDOS needs more than {self.nw} samples "
                                 f"({self.Dt} fs / {self.dt} fs), got {N}")
            k = np.arange(c.maxlag)
            acf = c.S / (N - k) / len(self.idx[e])
            out[e] = acf_to_spectrum(acf, self.dt, self.Dt, self.Dt_pad)
        return out


# ---------------------------------------------------------------------------
# VSFG: surface-specific velocity-velocity correlation function
# ---------------------------------------------------------------------------

FS2AU = 41.34137300000000
AU2INVCM = 219474.62909500976


def sfg_window_factor(z, mode, zref1, zref2):
    """get_window_factor() of ssVVCF_new (z relative to the slab centre).

    mode 2 keeps the top surface (z > 0), mode 3 the bottom one (z < 0, with
    a negative sign), mode 1 both, mode 4 everything (+1).
    """
    z = np.asarray(z, float)
    f = np.zeros_like(z)
    if mode == 4:
        return np.ones_like(z)
    ramp_top = np.sin(0.5 * np.pi * (z - zref1) / (zref2 - zref1))
    ramp_bot = np.sin(0.5 * np.pi * (z + zref1) / (zref2 - zref1))
    top_full = z > zref2
    top_ramp = (z > zref1) & ~top_full
    bot_ramp = (z < -zref1) & (z > -zref2)
    bot_full = z < -zref2
    if mode in (1, 2):
        f[top_full] = 1.0
        f[top_ramp] = ramp_top[top_ramp]
    if mode in (1, 3):
        f[bot_ramp] = ramp_bot[bot_ramp]
        f[bot_full] = -1.0
    return f


def water_topology(x, symbols, box, cutoff=1.35):
    """Two H per O, each H going to its nearest O (as compute_topology)."""
    symbols = np.asarray(symbols)
    iO = np.where(symbols == "O")[0]
    iH = np.where(symbols == "H")[0]
    d = mic(x[iH][:, None, :] - x[iO][None, :, :], box)
    r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
    near = np.argmin(r, axis=1)
    if np.any(r[np.arange(len(iH)), near] > cutoff):
        raise ValueError("an H atom is further than "
                         f"{cutoff} A from every O in the first frame")
    hs = [[] for _ in iO]
    for h, o in zip(iH, near):
        hs[o].append(h)
    bad = [i for i, h in enumerate(hs) if len(h) != 2]
    if bad:
        raise ValueError(f"{len(bad)} O atoms do not have exactly two H in "
                         "the first frame; only neat water is supported")
    return iO, np.array([h[0] for h in hs]), np.array([h[1] for h in hs])


class SSVVCF:
    """Im chi2 from the ssVVCF, one surface window (mode) at a time.

    Velocities are finite differences of consecutive positions, as in the
    Fortran code, so the trajectory must be written every step that the
    spectrum is meant to resolve (1 fs in the paper).
    """

    def __init__(self, symbols, box, dt_fs, modes, lag_fs=1000.0):
        """modes: {name: (nmode, zref1, zref2)}, e.g.
        {"mode2": (2, 4.25, 5.25), "mode3": (3, 4.5, 5.5)}."""
        self.symbols = np.asarray(symbols)
        self.box = np.asarray(box, float)
        self.dt = float(dt_fs)
        self.modes = dict(modes)
        self.ncf = int(lag_fs / self.dt)
        if self.ncf < 10:
            raise ValueError("lag/dt < 10")
        self.topo = None
        self.prev = None
        self.n_frames = 0
        self.corr = {}

    def add(self, batch):
        pos = batch["pos"]
        nfr = pos.shape[0]
        if self.topo is None:
            self.topo = water_topology(pos[0], self.symbols, self.box)
            nb = 2 * len(self.topo[0])
            for m in self.modes:
                # two products per lag: a(t) p(t-k) and p(t) a(t-k)
                self.corr[m] = (_LagCorrelator(self.ncf, nb),
                                _LagCorrelator(self.ncf, nb))
        iO, iH1, iH2 = self.topo
        nb = 2 * len(iO)
        A = {m: np.zeros((nfr, nb)) for m in self.modes}
        P = np.zeros((nfr, nb))

        if self.prev is None:
            # first frame of the trajectory: no velocity yet, so it adds
            # zeros, exactly as frame 1 does in the Fortran code
            prev, lo = pos[0], 1
        else:
            prev, lo = self.prev, 0
        if lo < nfr:
            x = pos[lo:]
            xp = np.concatenate([prev[None], pos[lo:-1]], axis=0) \
                if nfr - lo > 1 else prev[None]
            dx = x - xp
            if np.any(np.abs(dx) > 0.5 * self.box):      # wrapped trajectory
                dx = mic(dx, self.box)
            v = dx / self.dt
            zrel = x[:, iO, 2] - x[:, iO, 2].mean(axis=1, keepdims=True)
            a_l, p_l = [], []
            for iH in (iH1, iH2):
                dv = v[:, iH] - v[:, iO]
                r = x[:, iH] - x[:, iO]
                rn = np.linalg.norm(r, axis=2)
                far = rn > 6.0
                if np.any(far):
                    r[far] = mic(r[far], self.box)
                    rn = np.linalg.norm(r, axis=2)
                p_l.append(np.einsum("tij,tij->ti", dv, r) / rn)
                a_l.append(dv[:, :, 2])
            a = np.concatenate(a_l, axis=1)
            P[lo:] = np.concatenate(p_l, axis=1)
            zz = np.concatenate([zrel, zrel], axis=1)
            for m, (nmode, z1, z2) in self.modes.items():
                A[m][lo:] = sfg_window_factor(zz, nmode, z1, z2) * a
        self.prev = pos[-1].copy()
        for m in self.modes:
            c_ap, c_pa = self.corr[m]
            c_ap.add(A[m], P)          # sum a(t) p(t-k)
            c_pa.add(P, A[m])          # sum p(t) a(t-k)
        self.n_frames += nfr

    def correlation(self, mode):
        c_ap, c_pa = self.corr[mode]
        # x2 for the iO1/iO2 symmetrisation of a self pair, x2 for xx + yy
        return 4.0 * (c_ap.S + c_pa.S) / self.n_frames

    def spectrum(self, mode, nzeros=2000):
        """FT.py applied to the sin^2-windowed correlation function."""
        from scipy.fftpack import dct
        cf = self.correlation(mode)
        i = np.arange(1, self.ncf + 1)
        wcf = cf * np.sin(np.pi * (i - self.ncf) / (2.0 * self.ncf)) ** 2
        data = np.concatenate([wcf, np.zeros(nzeros)])
        sig = dct(data, type=1)
        step = self.dt * FS2AU
        freq = np.linspace(0, 1.0 / (2.0 * step), sig.size) * AU2INVCM * 2 * np.pi
        return freq, sig

    def result(self):
        return {m: self.spectrum(m) for m in self.modes}


# ---------------------------------------------------------------------------
# Window choice for the VSFG: from the O density around the slab centre
# ---------------------------------------------------------------------------

# The upper (air-water) window is centred 3.1 A inside the upper Gibbs
# dividing surface, the lower (graphene-water) one 2.0 A inside the lower
# one, each ramp 1 A wide, rounded to 0.25 A. These are the offsets of the
# window-selection notebook (03_sfg/preprocess.ipynb); the windows used in the
# paper were set by eye from the same profiles and sit within ~0.3 A of this
# rule.
SFG_TOP_OFFSET = 3.1
SFG_BOTTOM_OFFSET = 2.0
SFG_RAMP = 1.0
SFG_ROUND = 0.25
SFG_BULK_WINDOW = (-2.0, 3.0)


class CentredODensity:
    """O number density along z, relative to the mean O height, 0.1 A bins."""

    def __init__(self, symbols, stride=20, dz=0.1, zrange=65.0):
        self.iO = np.where(np.asarray(symbols) == "O")[0]
        self.stride = int(stride)
        self.dz = dz
        self.centres = np.arange(-zrange, zrange + dz / 2, dz)
        self.hist = np.zeros(self.centres.size)
        self.n_frames = 0

    def add_frame(self, x):
        z = x[self.iO, 2]
        z = z - z.mean()
        n = np.rint((z - self.centres[0]) / self.dz).astype(int)
        n = n[(n >= 0) & (n < self.centres.size)]
        np.add.at(self.hist, n, 1.0)
        self.n_frames += 1

    def add(self, batch):
        pos = batch["pos"]
        for i in _frames_in_batch(batch["start"], pos.shape[0], self.stride):
            self.add_frame(pos[i])

    def profile(self):
        return self.centres.copy(), self.hist / max(self.n_frames, 1) / self.dz


def gibbs_surfaces(z, rho, bulk_window=SFG_BULK_WINDOW):
    """Outermost crossings of half the bulk density on either side of 0."""
    m = (z >= bulk_window[0]) & (z <= bulk_window[1])
    half = 0.5 * float(np.mean(rho[m]))
    diff = rho - half
    idx = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) < 0)[0]
    cr = [z[i] - diff[i] * (z[i + 1] - z[i]) / (diff[i + 1] - diff[i])
          for i in idx]
    neg = [c for c in cr if c < 0]
    pos = [c for c in cr if c > 0]
    if not neg or not pos:
        raise ValueError("could not locate both Gibbs dividing surfaces")
    return min(neg), max(pos)


def sfg_windows_from_profile(z, rho):
    """{"mode2": (2, zref1, zref2), "mode3": (3, zref1, zref2)} plus the
    Gibbs dividing surfaces they were derived from."""
    zn, zp = gibbs_surfaces(z, rho)

    def win(mid):
        mid = SFG_ROUND * round(mid / SFG_ROUND)
        return (mid - SFG_RAMP / 2, mid + SFG_RAMP / 2)

    top = win(zp - SFG_TOP_OFFSET)
    bot = win(abs(zn) - SFG_BOTTOM_OFFSET)
    return {"mode2": (2, *top), "mode3": (3, *bot)}, (zn, zp)


# ---------------------------------------------------------------------------
# Friction
# ---------------------------------------------------------------------------

TAU_LIST_FS = np.array([0, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500,
                        600, 700, 800, 900, 1000, 1500, 2000, 2500, 3000,
                        4000], dtype=float)
KB_EV = 8.6173332e-5
FRICTION_UNIT = 1.602176565e-9 * 1e-15 / 1e-30 / 1e4   # -> 1e4 N s m^-3


def autocorr_fft(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    f = np.fft.fft(x, n=2 * n)
    res = np.fft.ifft(f * f.conjugate()).real[:n]
    return res / (n - np.arange(n))


def _lambda_to_fit(t, l0, t1, t2):
    return l0 * (np.exp(-t / t1) - np.exp(-t / t2))


def fit_lambda(tau_ps, lam):
    from scipy.optimize import curve_fit
    mask = tau_ps > 0
    try:
        # the optimiser tries large exponents on its way; that is expected
        with np.errstate(over="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(_lambda_to_fit, xdata=tau_ps[mask], ydata=lam[mask],
                             p0=[np.nanmax(lam), 10.0, 1.0], maxfev=20000)
        l0, t1, t2 = p
        u = t2 / t1
        return p, l0 * (1.0 - u) / (1.0 + u)
    except Exception:                                    # noqa: BLE001
        return np.array([np.nan, np.nan, np.nan]), np.nan


class WallForce:
    """Total in-plane force on the wall (every atom that is neither O nor H)."""

    def __init__(self, symbols, box):
        s = np.asarray(symbols)
        self.iwall = np.where((s != "O") & (s != "H"))[0]
        if self.iwall.size == 0:
            raise ValueError("no wall atoms (anything but O and H) found")
        self.box = np.asarray(box, float)
        self.fx, self.fy = [], []

    def add(self, batch):
        f = batch["forces"][:, self.iwall, :]
        self.fx.append(f[:, :, 0].sum(axis=1))
        self.fy.append(f[:, :, 1].sum(axis=1))

    def result(self, dt_fs=1.0, T=300.0, tau_list_fs=TAU_LIST_FS):
        """compute_friction_for_block() of the original analysis."""
        fx = np.concatenate(self.fx)
        fy = np.concatenate(self.fy)
        beta = 1.0 / (KB_EV * T)
        area = self.box[0] * self.box[1]
        prefactor = 0.5 * (1.0 / area) * beta
        acx, acy = autocorr_fft(fx), autocorr_fft(fy)
        raw = np.zeros(len(tau_list_fs))
        for i, tau in enumerate(tau_list_fs):
            n_tau = int(tau / dt_fs)
            if n_tau <= 0:
                continue
            n_tau = min(n_tau, len(acx))
            raw[i] = dt_fs * np.sum(acx[:n_tau] + acy[:n_tau])
        lam = prefactor * FRICTION_UNIT * raw
        lam_static = float(np.mean(fx ** 2 + fy ** 2))
        tau_ps = tau_list_fs / 1000.0
        params, gk = fit_lambda(tau_ps, lam)
        tau_F = gk / (prefactor * FRICTION_UNIT * lam_static)
        return {"tau_list_fs": np.asarray(tau_list_fs, float),
                "lambda_raw": raw, "lambda_converted": lam,
                "lambda_static": lam_static, "friction_gk": float(gk),
                "tau_F_fs": float(tau_F), "fit_params": params,
                "n_frames": int(fx.size), "area_A2": float(area),
                "prefactor": float(prefactor)}


def aggregate_friction(blocks):
    """Mean / SEM over replicas, the n100_aggregate step of the original."""
    def stats(v):
        v = np.asarray(v, float)
        n = len(v)
        mean = float(np.nanmean(v))
        std = float(np.nanstd(v, ddof=1)) if n > 1 else 0.0
        return mean, std, (std / np.sqrt(n) if n > 1 else 0.0)

    lam = np.array([b["lambda_converted"] for b in blocks])
    n = len(blocks)
    lam_mean = np.nanmean(lam, axis=0)
    lam_std = (np.nanstd(lam, axis=0, ddof=1) if n > 1
               else np.zeros_like(lam_mean))
    lam_sem = lam_std / np.sqrt(n) if n > 1 else np.zeros_like(lam_mean)
    tau = blocks[0]["tau_list_fs"]
    params, gk_mean_curve = fit_lambda(tau / 1000.0, lam_mean)
    return {
        "tau_list_fs": tau, "lambda_stack": lam,
        "lambda_mean": lam_mean, "lambda_std": lam_std, "lambda_sem": lam_sem,
        "friction_gk_blocks": np.array([b["friction_gk"] for b in blocks]),
        "friction_gk": stats([b["friction_gk"] for b in blocks]),
        "lambda_static_blocks": np.array([b["lambda_static"] for b in blocks]),
        "lambda_static": stats([b["lambda_static"] for b in blocks]),
        "tau_F_blocks": np.array([b["tau_F_fs"] for b in blocks]),
        "tau_F": stats([b["tau_F_fs"] for b in blocks]),
        "fit_params_mean_curve": params,
        "friction_from_mean_curve": gk_mean_curve,
        "n_blocks": n,
    }
