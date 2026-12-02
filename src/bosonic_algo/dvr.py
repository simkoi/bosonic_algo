"""Two-dimensional uniform sinc-DVR for the Shin--Metiu (r,R) Hamiltonian.

DVR columns are indexed by flat index i*len(R)+a for (r_i,R_a).
The matrix-free action avoids storing the N_grid^2 dense potential matrix.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .physics import shin_metiu_potential


def _uniform_grid(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"{name} grid must have at least two finite points")
    differences = np.diff(values)
    if np.any(differences <= 0) or not np.allclose(differences, differences[0], rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} grid must be strictly increasing and uniformly spaced")
    return values, float(differences[0])


def sinc_kinetic(n: int, dx: float, mass: float, hbar: float = 1.0) -> np.ndarray:
    """Sinc-DVR kinetic energy with the standard infinite-grid second derivative."""
    n = int(n)
    if n < 2 or dx <= 0 or mass <= 0 or hbar <= 0:
        raise ValueError("Require n>=2 and positive dx, mass, hbar")
    d = np.arange(n)[:, None] - np.arange(n)[None, :]
    t = np.empty((n, n), dtype=float)
    np.fill_diagonal(t, hbar**2 * np.pi**2 / (6 * mass * dx**2))
    mask = d != 0
    t[mask] = hbar**2 * (-1.0)**d[mask] / (mass * dx**2 * d[mask]**2)
    return t


class SincDVRHamiltonian:
    """Hermitian Hamiltonian; (r,R) tensor ordering and no periodic wraparound."""

    def __init__(self, r, R, model: dict, *, fit=None):
        self.r, self.dr = _uniform_grid(r, "r")
        self.R, self.dR = _uniform_grid(R, "R")
        self.model = dict(model)
        self.fit = fit
        self.hbar = float(model["hbar"])
        self.Tr = sinc_kinetic(len(self.r), self.dr, float(model["me"]), self.hbar)
        self.TR = sinc_kinetic(len(self.R), self.dR, float(model["M"]), self.hbar)
        rr, RR = np.meshgrid(self.r, self.R, indexing="ij")
        if fit is None:
            self.V = np.asarray(shin_metiu_potential(rr, RR, model), dtype=float)
        else:
            self.V = np.asarray(fit.potential(rr, RR), dtype=float)
        if self.V.shape != (len(self.r), len(self.R)) or not np.isfinite(self.V).all():
            raise ValueError("Potential contains nonfinite grid values (check nuclear singularities)")
        self.dimension = len(self.r) * len(self.R)
        self.trace = float(
            len(self.R) * np.trace(self.Tr)
            + len(self.r) * np.trace(self.TR)
            + self.V.sum()
        )
        self.operator = LinearOperator(
            (self.dimension, self.dimension), dtype=np.complex128,
            matvec=self._matvec, rmatvec=self._matvec,
            matmat=self._matmat, rmatmat=self._matmat,
        )

    def _matmat(self, columns):
        columns = np.asarray(columns, dtype=np.complex128)
        if columns.ndim != 2 or columns.shape[0] != self.dimension:
            raise ValueError("DVR columns must have dimension (Nr*NR, n_columns)")
        psi = columns.reshape(len(self.r), len(self.R), -1)
        result = (
            np.einsum("ab,bck->ack", self.Tr, psi)
            + np.einsum("abk,cb->ack", psi, self.TR)
            + self.V[:, :, None] * psi
        )
        return result.reshape(self.dimension, -1)

    def _matvec(self, vector):
        return self._matmat(np.asarray(vector).reshape(self.dimension, 1))[:, 0]

    def dense(self) -> np.ndarray:
        """Dense matrix for small-grid validation only."""
        return (
            np.kron(self.Tr, np.eye(len(self.R)))
            + np.kron(np.eye(len(self.r)), self.TR)
            + np.diag(self.V.ravel(order="C"))
        )

    def propagate_columns(self, times, sources, targets=None):
        """Return <target_I|exp(-iHt/hbar)|source_J> at each nonnegative time.

        sources and targets are DVR coefficient matrices (n_grid, n_states).
        If targets is omitted, return the propagated source columns themselves.
        Time stepping uses expm_multiply and the analytic Hamiltonian trace.
        """
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
            raise ValueError("times must be finite, nonnegative and strictly increasing")
        sources = np.asarray(sources, dtype=np.complex128)
        if sources.ndim == 1:
            sources = sources[:, None]
        if sources.ndim != 2 or sources.shape[0] != self.dimension:
            raise ValueError("sources must have shape (n_grid, n_sources)")
        if targets is not None:
            targets = np.asarray(targets, dtype=np.complex128)
            if targets.ndim == 1:
                targets = targets[:, None]
            if targets.ndim != 2 or targets.shape[0] != self.dimension:
                raise ValueError("targets must have shape (n_grid, n_targets)")
        state = sources.copy()
        outputs = []
        previous = 0.0
        for t in times:
            dt = float(t - previous)
            if dt:
                factor = -1j * dt / self.hbar
                state = expm_multiply(
                    factor * self.operator, state, traceA=factor * self.trace,
                )
            outputs.append(state.copy() if targets is None else targets.conj().T @ state)
            previous = t
        return np.stack(outputs)
