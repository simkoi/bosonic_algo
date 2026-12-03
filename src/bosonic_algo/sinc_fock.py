"""Project true sinc-DVR cardinal functions into the project's Fock basis.

Unlike Gaussian surrogates, chi_j(x)=sinc((x-x_j)/dx)/sqrt(dx) is an exactly
orthonormal infinite-line sinc-DVR cardinal function. The *projected*
finite-Fock columns generally are not orthonormal.

All flat coordinate and Fock ordering follows (r,R), with R index fastest.
The projection integrals use the compact Fourier support of the sinc basis,
avoiding slow integration of its oscillatory 1/x real-space tails.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .dvr import SincDVRHamiltonian, _uniform_grid
from .physics import coordinate_lengths, kinetic_1d, potential_matrix
from .physics import shin_metiu_potential


def sinc_dvr_functions(x, nodes):
    """Normalized cardinal sinc-DVR functions evaluated at physical x values.

    Shape: (len(x), len(nodes)); chi_j(x_k)=delta_jk/sqrt(dx).
    Normalization is over the full infinite line, not a finite plot window.
    """
    nodes, dx = _uniform_grid(nodes, "sinc DVR")
    return np.sinc(
        (np.asarray(x, dtype=float)[..., None] - nodes) / dx
    ) / np.sqrt(dx)


def _normalized_hermite_functions(x, n):
    """Stable recurrence for normalized harmonic-oscillator eigenfunctions."""
    x = np.asarray(x, dtype=float)
    h = np.empty((n, len(x)), dtype=float)
    h[0] = np.pi**(-0.25) * np.exp(-0.5 * x*x)
    if n > 1:
        h[1] = np.sqrt(2.) * x * h[0]
    for k in range(1, n-1):
        h[k+1] = (
            np.sqrt(2./(k+1)) * x * h[k]
            - np.sqrt(k/(k+1)) * h[k-1]
        )
    return h


def sinc_fock_coefficients(nodes, *, cutoff, oscillator_length,
                           origin=0.0, quadrature_order=384):
    r"""Compute C[n,j]=<HO_n|chi_j> via band-limited Fourier quadrature.

    chi_j(x) = sinc((x-x_j)/dx)/sqrt(dx)
    C[n,j] = sqrt(dx/(2*pi*l)) * (i**n) *
        integral_{-pi*l/dx}^{pi*l/dx}
        h_n(q) exp(i*q*(x0-x_j)/l) dq,
    where h_n is a normalized dimensionless Hermite function.

    Quadrature order should be converged for small spacing and distant nodes;
    test by doubling it. Coefficients are real for zero-momentum real states.
    """
    nodes, dx = _uniform_grid(nodes, "sinc DVR")
    cutoff = int(cutoff)
    order = int(quadrature_order)
    if cutoff < 1 or order < 8 or oscillator_length <= 0:
        raise ValueError("cutoff>=1, quadrature_order>=8 and positive length required")
    if not np.isfinite(origin):
        raise ValueError("origin must be finite")
    qmax = np.pi * oscillator_length / dx
    z, weight = roots_legendre(order)
    q = qmax * z
    weight = qmax * weight
    h = _normalized_hermite_functions(q, cutoff)
    phase = np.exp(
        1j * np.outer(q, (float(origin)-nodes)/oscillator_length)
    )
    result = (
        np.sqrt(dx/(2*np.pi*oscillator_length))
        * (1j**np.arange(cutoff))[:, None]
        * ((h * weight[None, :]) @ phase)
    )
    if np.max(np.abs(result.imag)) > 1e-9:
        raise RuntimeError(
            "Sinc-Fock projection has an unexpected imaginary part: "
            "increase quadrature_order"
        )
    return result.real


@dataclass
class SincFockProjection:
    """Selected cardinal DVR basis columns represented in a truncated Fock basis.

    grid_indices are flattened (ir * len(R) + iR). The column matrix C has
    shape (Nr_fock*NR_fock, n_selected_grid_points).
    """
    r_grid: np.ndarray
    R_grid: np.ndarray
    grid_indices: np.ndarray
    C_r: np.ndarray
    C_R: np.ndarray
    C: np.ndarray

    @classmethod
    def from_dvr(cls, dvr: SincDVRHamiltonian, cfg: dict, *,
                 grid_indices=None, quadrature_order=384):
        b, model = cfg["basis"], cfg["model"]
        Nr, NR = int(b["Nr"]), int(b["NR"])
        lr, lR = coordinate_lengths(model)
        Cr = sinc_fock_coefficients(
            dvr.r, cutoff=Nr, oscillator_length=lr,
            origin=model["r0"], quadrature_order=quadrature_order,
        )
        CR = sinc_fock_coefficients(
            dvr.R, cutoff=NR, oscillator_length=lR,
            origin=model["R0"], quadrature_order=quadrature_order,
        )
        if grid_indices is None:
            indices = np.arange(dvr.dimension)
        else:
            indices = np.asarray(grid_indices)
            if indices.ndim != 1 or len(indices) == 0:
                raise ValueError("grid_indices must be a nonempty 1D array")
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("grid_indices must be integers")
            indices = indices.astype(int)
        if np.any(indices < 0) or np.any(indices >= dvr.dimension):
            raise IndexError("DVR grid index is outside selected (r,R) grid")
        if len(set(indices.tolist())) != len(indices):
            raise ValueError("DVR grid indices must be unique")
        columns = np.column_stack([
            np.kron(Cr[:, ir], CR[:, iR])
            for ir, iR in (divmod(int(k), len(dvr.R)) for k in indices)
        ])
        return cls(
            dvr.r.copy(), dvr.R.copy(), indices.copy(),
            Cr, CR, columns,
        )

    @property
    def grid_pairs(self):
        """Integer (ir,iR) labels in the original sinc-DVR basis."""
        return np.column_stack(np.divmod(self.grid_indices, len(self.R_grid)))

    @property
    def centers(self):
        """Physical (r,R) positions for each selected DVR column."""
        ij = self.grid_pairs
        return np.column_stack((self.r_grid[ij[:, 0]], self.R_grid[ij[:, 1]]))

    @property
    def overlap(self):
        """S=C^dagger C; t=0 projected propagator (not necessarily I)."""
        return self.C.conj().T @ self.C

    @property
    def captured_norms(self):
        """Fraction of each normalized sinc-DVR state represented in Fock."""
        return np.real(np.diag(self.overlap))

    def diagnostics(self, *, rank_tolerance=1e-10):
        s = 0.5*(self.overlap+self.overlap.conj().T)
        eigen = np.linalg.eigvalsh(s)
        threshold = max(float(np.max(eigen)), 1.)*rank_tolerance
        rank = int(np.sum(eigen > threshold))
        return {
            "selected_grid_points": len(self.grid_indices),
            "fock_dimension": self.C.shape[0],
            "rank": rank,
            "min_capture": float(self.captured_norms.min()),
            "max_capture": float(self.captured_norms.max()),
            "max_overlap_error": float(np.max(np.abs(s-np.eye(len(s))))),
            "min_gram_eigenvalue": float(eigen[0]),
            "max_gram_eigenvalue": float(eigen[-1]),
            "condition_number": (
                float(eigen[-1]/eigen[0]) if eigen[0] > threshold
                else float("inf")
            ),
        }

    def orthonormal_columns(self, *, min_eigenvalue=1e-8):
        """Löwdin columns Q=C S^(-1/2); requires full column rank.

        Q represents orthogonalized *projections* of sinc functions; it is
        not identical to the original sinc basis when Fock capture is poor.
        """
        s = 0.5*(self.overlap+self.overlap.conj().T)
        eigen, vectors = np.linalg.eigh(s)
        if eigen[0] <= min_eigenvalue:
            raise ValueError(
                f"Projected sinc-DVR basis is rank-deficient or ill-conditioned "
                f"(min Gram eigenvalue {eigen[0]:.3g}); increase Fock cutoffs "
                "or reduce the selected DVR grid."
            )
        invhalf = (vectors / np.sqrt(eigen)) @ vectors.conj().T
        return self.C @ invhalf

    def dual_kernel(self, raw_kernel, *, min_eigenvalue=1e-8):
        """S^-1 K: evolution in nonorthogonal projected-DVR coefficients.

        At t=0 this is I if S is full rank. It is not a unitary matrix in
        the ordinary Euclidean metric; the relevant metric is S.
        """
        s = self.overlap
        eig = np.linalg.eigvalsh(s)
        if eig[0] <= min_eigenvalue:
            raise ValueError("Cannot form dual basis: Gram matrix is singular")
        K = np.asarray(raw_kernel, dtype=complex)
        if K.shape[-2:] != s.shape:
            raise ValueError("Kernel must end with selected DVR index dimensions")
        return np.linalg.solve(s, K)


class FiniteFockHamiltonian:
    """Matrix-free cavity-free exact Fock Hamiltonian for selected DVR columns.

    Keeps the dense Gauss-Hermite-projected potential as in classical.py,
    but never builds a dense full two-mode Kronecker Hamiltonian.
    """

    def __init__(self, cfg, *, fit=None):
        if cfg["cavity"]["enabled"]:
            raise ValueError("Finite-Fock reference currently requires cavity disabled")
        b, m = cfg["basis"], cfg["model"]
        self.Nr, self.NR = int(b["Nr"]), int(b["NR"])
        lr, lR = coordinate_lengths(m)
        self.Tr = kinetic_1d(self.Nr, m["me"], lr, m["hbar"])
        self.TR = kinetic_1d(self.NR, m["M"], lR, m["hbar"])
        self.V = potential_matrix(
            (lambda r, R: shin_metiu_potential(r, R, m))
            if fit is None else fit.potential,
            cfg,
        )
        self.hbar = float(m["hbar"])
        self.dimension = self.Nr * self.NR
        self.trace = float(np.real(
            self.NR*np.trace(self.Tr)
            + self.Nr*np.trace(self.TR)
            + np.trace(self.V)
        ))
        self.operator = LinearOperator(
            (self.dimension, self.dimension), dtype=np.complex128,
            matvec=self._matvec, rmatvec=self._matvec,
            matmat=self._matmat, rmatmat=self._matmat,
        )

    def _matmat(self, columns):
        psi = np.asarray(columns, dtype=np.complex128)
        if psi.ndim != 2 or psi.shape[0] != self.dimension:
            raise ValueError("Expected Fock columns (Nr*NR, n_columns)")
        psi = psi.reshape(self.Nr, self.NR, -1)
        result = (
            np.einsum("ab,bck->ack", self.Tr, psi)
            + np.einsum("abk,cb->ack", psi, self.TR)
            + (self.V @ psi.reshape(self.dimension, -1)).reshape(psi.shape)
        )
        return result.reshape(self.dimension, -1)

    def _matvec(self, v):
        return self._matmat(np.asarray(v).reshape(self.dimension, 1))[:, 0]

    def propagate_columns(self, times, sources, *, targets=None):
        """Propagate physical Fock ket coefficients without renormalization."""
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or len(times) == 0
            or not np.isfinite(times).all() or times[0] < 0
            or np.any(np.diff(times) <= 0)):
            raise ValueError("times must be nonnegative and strictly increasing")
        sources = np.asarray(sources, dtype=complex)
        if sources.ndim == 1:
            sources = sources[:, None]
        if sources.ndim != 2 or sources.shape[0] != self.dimension:
            raise ValueError("Sources must have shape (Fock dimension, n_states)")
        if targets is not None:
            targets = np.asarray(targets, dtype=complex)
            if targets.ndim == 1:
                targets = targets[:, None]
            if targets.ndim != 2 or targets.shape[0] != self.dimension:
                raise ValueError("Targets must have shape (Fock dimension, n_targets)")
        state = sources.copy()
        records = []
        previous = 0.0
        for t in times:
            dt = float(t - previous)
            if dt:
                factor = -1j*dt/self.hbar
                state = expm_multiply(
                    factor*self.operator, state, traceA=factor*self.trace,
                )
            records.append(
                state.copy() if targets is None else targets.conj().T @ state
            )
            previous = t
        return np.stack(records)


def compare_sinc_dvr_fock(dvr, cfg, times, *, grid_indices,
                          fit=None, quadrature_order=384,
                          include_dual=True):
    """Classical comparison with common selected true sinc-DVR grid labels.

    Returns K_dvr, K_fock_projected, Fock Gram S, per-column capture
    probabilities, and optional dual coefficient representation. Both
    Hamiltonians use exactly the same fitted Fourier potential when fit
    is specified, otherwise the provided DVR's potential and exact
    Shin--Metiu Fock potential.
    """
    projection = SincFockProjection.from_dvr(
        dvr, cfg, grid_indices=grid_indices,
        quadrature_order=quadrature_order,
    )
    reference = (SincDVRHamiltonian(dvr.r, dvr.R, cfg["model"], fit=fit)
                 if fit is not None else dvr)
    selected = np.eye(dvr.dimension, dtype=complex)[:, projection.grid_indices]
    k_dvr = reference.propagate_columns(times, selected, targets=selected)
    fock = FiniteFockHamiltonian(cfg, fit=fit)
    k_fock = fock.propagate_columns(times, projection.C, targets=projection.C)
    results = {
        "times": np.asarray(times, dtype=float),
        "grid_indices": projection.grid_indices.copy(),
        "grid_pairs": projection.grid_pairs,
        "centers": projection.centers,
        "kernel_dvr": k_dvr,
        "kernel_fock_projected": k_fock,
        "overlap_fock": projection.overlap,
        "captured_norms": projection.captured_norms,
        "projection_diagnostics": projection.diagnostics(),
        "projection": projection,
    }
    if include_dual:
        try:
            results["kernel_fock_dual"] = projection.dual_kernel(k_fock)
            Q = projection.orthonormal_columns()
            results["kernel_fock_orthonormalized"] = fock.propagate_columns(
                times, Q, targets=Q,
            )
        except ValueError as exc:
            results["orthonormalization_warning"] = str(exc)
    return results
