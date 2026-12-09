"""Hermite (harmonic-oscillator) DVR in the project's finite Fock space.

For each mode, the eigenvectors of the truncated coordinate operator form
an EXACT orthonormal change of basis from finite Fock space to a
Gauss-Hermite DVR. No sinc-to-Fock projection or Gaussian surrogate is used.

Matter tensor ordering is (r, R), with R index fastest, as in classical.py.
The separate quadrature-DVR Hamiltonian uses a DIAGONAL potential sampled
at Hermite nodes; this is an approximation to the Fock-projected potential.
Both are available for scientifically interpretable comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .physics import coordinate_lengths, kinetic_1d, shin_metiu_potential, x_fock
from .sinc_fock import FiniteFockHamiltonian


def _valid_indices(grid_indices, dimension, *, max_full=256):
    if grid_indices is None:
        if dimension > max_full:
            raise ValueError(
                f"{dimension} DVR points would allocate a large set of state "
                "columns; explicitly pass selected grid_indices or increase "
                "the selection size deliberately."
            )
        return np.arange(dimension, dtype=int)
    indices = np.asarray(grid_indices)
    if indices.ndim != 1 or not len(indices):
        raise ValueError("grid_indices must be a nonempty 1D integer sequence")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("grid_indices must be integers")
    indices = indices.astype(int)
    if np.any(indices < 0) or np.any(indices >= dimension):
        raise IndexError("Hermite DVR index outside available Fock dimension")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Selected DVR indices must be unique")
    return indices


@dataclass(frozen=True)
class HermiteDVR1D:
    """Orthonormal DVR of the truncated coordinate operator.

    Fock-to-DVR column matrix `U[:,i]` is the position eigenket |x_i>.
    The eigenvector sign is fixed by requiring U[0,i]>0. This matters when
    communicating COMPLEX propagator matrix elements to collaborators.

    `gaussian_weights` integrate functions against exp(-q**2)dq, where
    q=(x-origin)/oscillator_length. The `physical_weights` are the
    corresponding effective weights for bare physical wavefunctions.
    """

    coordinates: np.ndarray
    U: np.ndarray
    gaussian_weights: np.ndarray
    physical_weights: np.ndarray
    oscillator_length: float
    origin: float

    @classmethod
    def from_fock(cls, cutoff: int, *, oscillator_length: float,
                  origin: float = 0.0):
        cutoff = int(cutoff)
        if cutoff < 2 or oscillator_length <= 0 or not np.isfinite(oscillator_length):
            raise ValueError("Fock cutoff must be >=2 and oscillator length positive")
        if not np.isfinite(origin):
            raise ValueError("Position origin must be finite")
        q, U = np.linalg.eigh(x_fock(cutoff))
        # eigh returns real eigenvectors; fix the otherwise arbitrary
        # phase of each DVR ket by its nonzero HO-ground-state coefficient.
        U = np.asarray(U, dtype=float)
        U *= np.where(U[0, :] < 0, -1., 1.)[None, :]
        w = np.sqrt(np.pi)*U[0, :]**2
        physical_w = oscillator_length*w*np.exp(q*q)
        return cls(
            coordinates=origin+oscillator_length*q,
            U=U,
            gaussian_weights=w,
            physical_weights=physical_w,
            oscillator_length=float(oscillator_length),
            origin=float(origin),
        )

    @property
    def size(self):
        return len(self.coordinates)

    @property
    def dimensionless_nodes(self):
        return (self.coordinates-self.origin)/self.oscillator_length

    def ho_wavefunctions(self, positions):
        """<x|n> real normalized oscillator wavefunctions, n=0..N-1."""
        x = np.asarray(positions, dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("positions must be a finite 1D vector")
        q = (x-self.origin)/self.oscillator_length
        states = np.empty((len(q), self.size), dtype=float)
        states[:, 0] = (np.pi**(-0.25)/np.sqrt(self.oscillator_length)
                        * np.exp(-q*q/2))
        states[:, 1] = np.sqrt(2.)*q*states[:, 0]
        for n in range(1, self.size-1):
            states[:, n+1] = (
                np.sqrt(2./(n+1))*q*states[:, n]
                - np.sqrt(n/(n+1))*states[:, n-1]
            )
        return states

    def cardinal_wavefunctions(self, positions):
        """<x|chi_i>, evaluated in the finite harmonic-oscillator subspace.

        At the DVR nodes: chi_i(x_j)=delta_ij/sqrt(physical_weights[j]).
        """
        return self.ho_wavefunctions(positions) @ self.U


@dataclass
class HermiteDVRSelection:
    """Selected DVR basis states with a Fock coefficient matrix C.

    All columns C are exactly orthonormal, since the DVR is constructed
    from the same finite Fock space. Same attributes as SincFockProjection
    so the existing two-ancilla TGIFS state-preparation logic can be reused.
    """

    grid_indices: np.ndarray
    grid_pairs: np.ndarray
    centers: np.ndarray
    quadrature_weights: np.ndarray
    C: np.ndarray

    @property
    def overlap(self):
        return self.C.conj().T @ self.C


@dataclass(frozen=True)
class HermiteDVRBasis:
    """Two-mode finite-Fock/DVR transformation (r,R), R index fastest."""

    r: HermiteDVR1D
    R: HermiteDVR1D

    @classmethod
    def from_config(cls, cfg):
        lr, lR = coordinate_lengths(cfg["model"])
        model, cutoffs = cfg["model"], cfg["basis"]
        return cls(
            r=HermiteDVR1D.from_fock(
                cutoffs["Nr"], oscillator_length=lr, origin=model["r0"],
            ),
            R=HermiteDVR1D.from_fock(
                cutoffs["NR"], oscillator_length=lR, origin=model["R0"],
            ),
        )

    @property
    def dimension(self):
        return self.r.size*self.R.size

    def select(self, grid_indices=None):
        """Select DVR columns without constructing the entire dense Kronecker U."""
        idx = _valid_indices(grid_indices, self.dimension)
        ir, iR = np.divmod(idx, self.R.size)
        return HermiteDVRSelection(
            grid_indices=idx.copy(),
            grid_pairs=np.column_stack((ir,iR)),
            centers=np.column_stack((
                self.r.coordinates[ir], self.R.coordinates[iR],
            )),
            quadrature_weights=(
                self.r.physical_weights[ir]*self.R.physical_weights[iR]
            ),
            C=np.column_stack([
                np.kron(self.r.U[:, a], self.R.U[:, b])
                for a, b in zip(ir, iR)
            ]),
        )

    def full_transform(self, *, max_dimension=256):
        """Matrix U that maps Hermite-DVR coefficient vectors to Fock vectors."""
        if self.dimension > max_dimension:
            raise ValueError("Full DVR transform is large; use select(grid_indices)")
        return np.kron(self.r.U, self.R.U)


class HermiteDVRHamiltonian:
    """Matrix-free Hermite quadrature-DVR Shin--Metiu Hamiltonian.

    The kinetic operator is *exactly* transformed from the truncated
    Fock p^2 operators. The potential is sampled on the Hermite nodes
    and made diagonal (DVR quadrature approximation). Therefore this
    Hamiltonian is not automatically unitarily equivalent to the
    Gauss-Hermite-integrated finite-Fock potential used by TGIFS references.
    """

    def __init__(self, cfg, *, fit=None, basis=None):
        if cfg["cavity"]["enabled"]:
            raise ValueError(
                "Hermite DVR molecular reference currently requires cavity disabled"
            )
        self.basis = HermiteDVRBasis.from_config(cfg) if basis is None else basis
        m = cfg["model"]
        self.hbar = float(m["hbar"])
        lr, lR = coordinate_lengths(m)
        self.Tr = (
            self.basis.r.U.T
            @ kinetic_1d(self.basis.r.size, m["me"], lr, self.hbar)
            @ self.basis.r.U
        )
        self.TR = (
            self.basis.R.U.T
            @ kinetic_1d(self.basis.R.size, m["M"], lR, self.hbar)
            @ self.basis.R.U
        )
        rr, RR = np.meshgrid(
            self.basis.r.coordinates, self.basis.R.coordinates, indexing="ij"
        )
        self.V = np.asarray(
            shin_metiu_potential(rr, RR, m)
            if fit is None else fit.potential(rr, RR),
            dtype=float,
        )
        self.Nr, self.NR = self.V.shape
        if not np.isfinite(self.V).all():
            raise ValueError(
                "Potential is nonfinite at Hermite DVR nodes; "
                "check the nuclear Coulomb singularities"
            )
        self.dimension = self.Nr*self.NR
        self.trace = float(np.real(
            self.NR*np.trace(self.Tr)
            + self.Nr*np.trace(self.TR)
            + self.V.sum()
        ))
        self.operator = LinearOperator(
            (self.dimension,self.dimension), dtype=np.complex128,
            matvec=self._matvec, rmatvec=self._matvec,
            matmat=self._matmat, rmatmat=self._matmat,
        )

    def _matmat(self, columns):
        cols = np.asarray(columns, dtype=complex)
        if cols.ndim != 2 or cols.shape[0] != self.dimension:
            raise ValueError("DVR columns must have shape (Nr*NR, n_columns)")
        psi = cols.reshape(self.Nr,self.NR,-1)
        result = (
            np.einsum("ab,bck->ack", self.Tr, psi)
            + np.einsum("abk,cb->ack", psi, self.TR)
            + self.V[:,:,None]*psi
        )
        return result.reshape(self.dimension,-1)

    def _matvec(self, vector):
        return self._matmat(np.asarray(vector).reshape(self.dimension,1))[:,0]

    def as_fock_operator(self):
        """Return U H_DVR U^dagger as a matrix-free Fock-space operator.

        This is EXACTLY the *same numerical Hamiltonian* as self.operator,
        expressed in the oscillator basis. It does not construct the separately
        Gauss-Hermite-integrated finite-Fock potential matrix. The tensor
        rotations avoid allocating a dimension-by-dimension Kronecker U.
        """
        Ur = self.basis.r.U
        UR = self.basis.R.U
        Nr, NR, dimension = self.Nr, self.NR, self.dimension

        def matmat(columns):
            columns = np.asarray(columns, dtype=complex)
            if columns.ndim != 2 or columns.shape[0] != dimension:
                raise ValueError("Fock columns must have shape (Nr*NR,n_columns)")
            ncols = columns.shape[1]
            fock = columns.reshape(Nr, NR, ncols)
            dvr = np.einsum("ai,abk,bj->ijk", Ur, fock, UR, optimize=True)
            evolved_dvr = self._matmat(dvr.reshape(dimension, ncols))
            evolved_dvr = evolved_dvr.reshape(Nr, NR, ncols)
            result = np.einsum(
                "ai,ijk,bj->abk", Ur, evolved_dvr, UR, optimize=True
            )
            return result.reshape(dimension, ncols)

        def matvec(column):
            return matmat(np.asarray(column).reshape(dimension, 1))[:, 0]

        return LinearOperator(
            (dimension, dimension), dtype=np.complex128,
            matvec=matvec, rmatvec=matvec,
            matmat=matmat, rmatmat=matmat,
        )

    def propagate_fock_columns(self, times, sources, targets=None):
        """Propagate Fock columns under the *same* Hermite-DVR Hamiltonian.

        Compare against propagate_columns() after applying the exact
        Hermite-DVR/Fock unitary. Any difference is numerical roundoff or
        exponential-solver tolerance, NOT a physical basis approximation.
        """
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or not len(times) or
            not np.isfinite(times).all() or times[0] < 0 or
            np.any(np.diff(times) <= 0)):
            raise ValueError("times must be finite, nonnegative, strictly increasing")
        sources = np.asarray(sources, dtype=complex)
        if sources.ndim == 1:
            sources = sources[:, None]
        if sources.ndim != 2 or sources.shape[0] != self.dimension:
            raise ValueError("Fock sources must match Hermite DVR dimension")
        if targets is not None:
            targets = np.asarray(targets, dtype=complex)
            if targets.ndim == 1:
                targets = targets[:, None]
            if targets.ndim != 2 or targets.shape[0] != self.dimension:
                raise ValueError("Fock targets must match Hermite DVR dimension")
        op = self.as_fock_operator()
        state = sources.copy()
        records = []
        previous = 0.
        for t in times:
            dt = float(t - previous)
            if dt:
                factor = -1j * dt / self.hbar
                state = expm_multiply(
                    factor * op, state, traceA=factor * self.trace,
                )
            records.append(
                state.copy() if targets is None
                else targets.conj().T @ state
            )
            previous = float(t)
        return np.stack(records)

    def dense(self, *, max_dimension=256):
        """Dense quadrature DVR Hamiltonian, only for small system validation."""
        if self.dimension > max_dimension:
            raise ValueError("Dense Hamiltonian too large; use operator")
        return (
            np.kron(self.Tr,np.eye(self.NR))
            + np.kron(np.eye(self.Nr),self.TR)
            + np.diag(self.V.ravel(order="C"))
        )

    def propagate_columns(self, times, sources, targets=None):
        """Return propagated columns or <target|U(t)|source> DVR amplitudes."""
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or not len(times) or
            not np.isfinite(times).all() or times[0] < 0 or
            np.any(np.diff(times) <= 0)):
            raise ValueError("times must be finite, nonnegative, strictly increasing")
        sources = np.asarray(sources,dtype=complex)
        if sources.ndim == 1:
            sources = sources[:,None]
        if sources.ndim != 2 or sources.shape[0] != self.dimension:
            raise ValueError("sources must be DVR vectors of matching dimension")
        if targets is not None:
            targets = np.asarray(targets,dtype=complex)
            if targets.ndim == 1:
                targets = targets[:,None]
            if targets.ndim != 2 or targets.shape[0] != self.dimension:
                raise ValueError("targets must be DVR vectors of matching dimension")
        state = sources.copy()
        records = []
        previous = 0.
        for t in times:
            dt = float(t-previous)
            if dt:
                factor = -1j*dt/self.hbar
                state = expm_multiply(
                    factor*self.operator,state,traceA=factor*self.trace,
                )
            records.append(
                state.copy() if targets is None
                else targets.conj().T@state
            )
            previous = float(t)
        return np.stack(records)


def coordinate_kernel_from_dvr(kernel, weights):
    """Convert orthonormal-DVR matrix elements to continuous coordinate kernel.

    For quadrature weights w_i:
        K_DVR[i,j] = sqrt(w_i*w_j) K(x_i,x_j)
    so a full-grid coordinate-kernel composition uses
        K_2(x_i,x_j) = sum_k w_k K_1(x_i,x_k) K_1(x_k,x_j).
    A *selected submatrix* is not complete; do not compose it as a full
    path-integral kernel unless omitted grid points are provably negligible.
    """
    w = np.asarray(weights, dtype=float)
    k = np.asarray(kernel, dtype=complex)
    if (w.ndim != 1 or len(w)==0 or not np.isfinite(w).all()
        or np.any(w <= 0)):
        raise ValueError("quadrature weights must be finite and positive")
    if k.shape[-2:] != (len(w), len(w)):
        raise ValueError("kernel shape and quadrature weights are incompatible")
    return k / np.sqrt(w[None,:]*w[:,None])


def dvr_kernel_from_coordinate(kernel, weights):
    """Convert a physical coordinate kernel to orthonormal-DVR matrix elements."""
    w = np.asarray(weights, dtype=float)
    k = np.asarray(kernel, dtype=complex)
    if (w.ndim != 1 or len(w)==0 or not np.isfinite(w).all()
        or np.any(w <= 0)):
        raise ValueError("quadrature weights must be finite and positive")
    if k.shape[-2:] != (len(w), len(w)):
        raise ValueError("kernel shape and quadrature weights are incompatible")
    return k * np.sqrt(w[None,:]*w[:,None])


def compare_hermite_dvr(cfg, times, *, grid_indices=None, fit=None,
                        include_fock=True, verify_basis_transform=False):
    """Calculate TWO DVR-indexed short-time kernels for selected Hermite nodes.

    `kernel_hermite_quadrature` uses diagonal V evaluated at Hermite nodes.
    `kernel_fock_transformed` uses the separately Gauss-Hermite-integrated
    Fock-projected potential and is the direct classical TGIFS reference.
    Their difference measures potential *representation* mismatch.
    With verify_basis_transform=True, a second Fock propagation uses
    exactly the same H_DVR (rotated by the unitary U), so its kernel
    agrees with `kernel_hermite_quadrature` to solver tolerance.
    At t=0 all kernels equal identity, with NO Fock projection loss.
    """
    basis = HermiteDVRBasis.from_config(cfg)
    selected = basis.select(grid_indices)
    h_dvr = HermiteDVRHamiltonian(cfg,fit=fit,basis=basis)
    e = np.eye(basis.dimension,dtype=complex)[:,selected.grid_indices]
    result = {
        "times":np.asarray(times,dtype=float),
        "grid_indices":selected.grid_indices.copy(),
        "grid_pairs":selected.grid_pairs.copy(),
        "centers":selected.centers.copy(),
        "r_grid":basis.r.coordinates.copy(),
        "R_grid":basis.R.coordinates.copy(),
        "quadrature_weights":selected.quadrature_weights.copy(),
        "overlap":selected.overlap,
        "kernel_hermite_quadrature":h_dvr.propagate_columns(
            times,e,targets=e,
        ),
        "selection":selected,
    }
    result["kernel_hermite_coordinate"] = coordinate_kernel_from_dvr(
        result["kernel_hermite_quadrature"], selected.quadrature_weights,
    )
    if verify_basis_transform:
        result["kernel_same_hamiltonian_in_fock"] = (
            h_dvr.propagate_fock_columns(
                times, selected.C, targets=selected.C,
            )
        )
        result["basis_transform_error"] = (
            result["kernel_same_hamiltonian_in_fock"]
            - result["kernel_hermite_quadrature"]
        )
    if include_fock:
        h_fock = FiniteFockHamiltonian(cfg,fit=fit)
        result["kernel_fock_transformed"] = h_fock.propagate_columns(
            times,selected.C,targets=selected.C,
        )
        result["kernel_fock_coordinate"] = coordinate_kernel_from_dvr(
            result["kernel_fock_transformed"], selected.quadrature_weights,
        )
    return result



def compare_hermite_potential_errors(cfg, times, *, fit,
                                     grid_indices=None, include_fock=True,
                                     verify_basis_transform=True):
    """Separate Fourier-fit, potential-projection, and basis-change errors.

    Two potential choices: exact Shin--Metiu and fitted Fourier potential.
    Two Hamiltonian conventions: Hermite quadrature DVR (diagonal V on nodes)
    and separately Gauss-Hermite-integrated Fock-projected H.

    The basis-equivalence control is deliberately distinct from the
    Fock-projected reference: it propagates with U H_DVR U^dagger, so pure
    change-of-basis error must be approximately zero. For selected DVR
    submatrices, all error metrics refer only to those selected elements.

    Full dense propagators are NOT constructed, but exact Fock potential
    projection can still consume substantial memory for large cutoffs.
    """
    if fit is None:
        raise ValueError("A saved FourierFit is required to compare fit error")
    if fit.metadata.get("model") not in (None, cfg["model"]):
        raise ValueError("Fourier fit model parameters differ from dynamics model")

    exact = compare_hermite_dvr(
        cfg, times, grid_indices=grid_indices, fit=None,
        include_fock=include_fock, verify_basis_transform=verify_basis_transform,
    )
    fitted = compare_hermite_dvr(
        cfg, times, grid_indices=grid_indices, fit=fit,
        include_fock=include_fock, verify_basis_transform=verify_basis_transform,
    )
    k_exact = exact["kernel_hermite_quadrature"]
    k_fit = fitted["kernel_hermite_quadrature"]
    out = {
        "times": exact["times"],
        "grid_indices": exact["grid_indices"],
        "grid_pairs": exact["grid_pairs"],
        "centers": exact["centers"],
        "r_grid": exact["r_grid"],
        "R_grid": exact["R_grid"],
        "quadrature_weights": exact["quadrature_weights"],
        "overlap": exact["overlap"],
        "selection": exact["selection"],
        "kernel_dvr_exact": k_exact,
        "kernel_dvr_fitted": k_fit,
        "error_fit_dvr": k_fit - k_exact,
        "max_abs_fit_error_dvr": np.max(abs(k_fit - k_exact), axis=(1,2)),
    }
    if verify_basis_transform:
        out["kernel_dvr_exact_in_fock"] = exact["kernel_same_hamiltonian_in_fock"]
        out["kernel_dvr_fitted_in_fock"] = fitted["kernel_same_hamiltonian_in_fock"]
        out["error_basis_exact"] = exact["basis_transform_error"]
        out["error_basis_fitted"] = fitted["basis_transform_error"]
        out["max_abs_basis_error_exact"] = np.max(
            abs(out["error_basis_exact"]), axis=(1,2)
        )
        out["max_abs_basis_error_fitted"] = np.max(
            abs(out["error_basis_fitted"]), axis=(1,2)
        )
    if include_fock:
        f_exact = exact["kernel_fock_transformed"]
        f_fit = fitted["kernel_fock_transformed"]
        out["kernel_fock_exact"] = f_exact
        out["kernel_fock_fitted"] = f_fit
        out["error_fit_fock"] = f_fit - f_exact
        out["max_abs_fit_error_fock"] = np.max(
            abs(out["error_fit_fock"]), axis=(1,2)
        )
        # This discrepancy is NOT due to changing basis: the Fock-projected
        # potential and the coordinate-diagonal DVR potential are different
        # finite-dimensional Hamiltonian approximations.
        out["error_potential_representation_exact"] = f_exact - k_exact
        out["error_potential_representation_fitted"] = f_fit - k_fit
        out["max_abs_potential_representation_exact"] = np.max(
            abs(out["error_potential_representation_exact"]), axis=(1,2)
        )
        out["max_abs_potential_representation_fitted"] = np.max(
            abs(out["error_potential_representation_fitted"]), axis=(1,2)
        )
    return out
