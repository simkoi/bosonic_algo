"""Localized Gaussian packets and truncated-Fock squeezed coherent states.

All grid centers use (r,R) ordering. The physical widths are the position
standard deviations, not the Gaussian amplitude exponent denominators.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from .physics import x_fock


def squeeze_for_width(sigma: float, oscillator_length: float) -> float:
    """Squeezing s in D(alpha) S(s)|0>, with sigma=l*exp(-s)/sqrt(2)."""
    if sigma <= 0 or oscillator_length <= 0:
        raise ValueError("sigma and oscillator_length must be positive")
    return float(np.log(oscillator_length / (np.sqrt(2) * sigma)))


def alpha_for_center(center: float, origin: float, oscillator_length: float) -> float:
    if oscillator_length <= 0:
        raise ValueError("oscillator_length must be positive")
    return float((center - origin) / (np.sqrt(2) * oscillator_length))


def analytic_gaussian_overlap(centers, sigma_r: float, sigma_R: float):
    """Overlap S_IJ for normalized, real, zero-momentum product Gaussians."""
    centers = _centers(centers)
    if min(sigma_r, sigma_R) <= 0:
        raise ValueError("Widths must be positive")
    dr = centers[:, None, 0] - centers[None, :, 0]
    dR = centers[:, None, 1] - centers[None, :, 1]
    return np.exp(-dr**2 / (8 * sigma_r**2) - dR**2 / (8 * sigma_R**2))


def _centers(centers):
    c = np.asarray(centers, dtype=float)
    if c.ndim != 2 or c.shape[1] != 2 or len(c) == 0 or not np.isfinite(c).all():
        raise ValueError("centers must be a nonempty array of (r,R) coordinates")
    return c


def gaussian_columns_on_dvr(dvr, centers, sigma_r: float, sigma_R: float,
                            *, normalize: bool = True):
    """Sample continuous normalized packets and absorb DVR quadrature weights.

    Returned columns have shape (len(r)*len(R), n_centers). On a sufficiently
    fine and wide grid, column overlaps approach analytic_gaussian_overlap.
    Optional discrete renormalization removes boundary/quadrature norm error.
    """
    centers = _centers(centers)
    if min(sigma_r, sigma_R) <= 0:
        raise ValueError("Widths must be positive")
    rr, RR = np.meshgrid(dvr.r, dvr.R, indexing="ij")
    dr = rr[..., None] - centers[:, 0]
    dR = RR[..., None] - centers[:, 1]
    pref = (2*np.pi*sigma_r**2)**(-0.25) * (2*np.pi*sigma_R**2)**(-0.25)
    psi = pref * np.exp(-dr**2/(4*sigma_r**2) - dR**2/(4*sigma_R**2))
    columns = (np.sqrt(dvr.dr*dvr.dR) * psi).reshape(dvr.dimension, len(centers))
    if normalize:
        norms = np.linalg.norm(columns, axis=0)
        if np.any(norms < 1e-12):
            raise ValueError("Gaussian packet is not supported on the DVR grid")
        columns /= norms[None, :]
    return columns.astype(np.complex128)


@lru_cache(maxsize=128)
def _fock_squeeze(s: float, cutoff: int):
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1).astype(complex)
    return expm(0.5 * s * (a@a - a.conj().T@a.conj().T))


@lru_cache(maxsize=256)
def _fock_displace(alpha: float, cutoff: int):
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1).astype(complex)
    return expm(alpha*a.conj().T - alpha*a)


def truncated_squeezed_state(center: float, sigma: float, *, cutoff: int,
                             oscillator_length: float, origin: float = 0.0):
    """Unitary truncated-Fock D(alpha)S(s)|0> (not a projected ideal state).

    Constructing truncated generators produces normalized states by design.
    Their moments may differ appreciably from desired moments at low cutoffs.
    """
    cutoff = int(cutoff)
    if cutoff < 2:
        raise ValueError("Fock cutoff must be >= 2")
    s = squeeze_for_width(sigma, oscillator_length)
    alpha = alpha_for_center(center, origin, oscillator_length)
    ket = _fock_displace(alpha, cutoff) @ _fock_squeeze(s, cutoff)[:, 0]
    return ket / np.linalg.norm(ket)


def fock_product_columns(centers, sigma_r: float, sigma_R: float, *,
                         Nr: int, NR: int, lr: float, lR: float,
                         r0: float = 0.0, R0: float = 0.0):
    """Fock coefficient columns ordered (r,R), matching the project."""
    centers = _centers(centers)
    columns = []
    for r, R in centers:
        er = truncated_squeezed_state(
            r, sigma_r, cutoff=Nr, oscillator_length=lr, origin=r0,
        )
        nu = truncated_squeezed_state(
            R, sigma_R, cutoff=NR, oscillator_length=lR, origin=R0,
        )
        columns.append(np.kron(er, nu))
    return np.column_stack(columns)


def fock_packet_diagnostics(ket, *, oscillator_length: float,
                            origin: float = 0.0, edge_levels: int = 2):
    """Measured mean, position width, Fock occupation and edge population."""
    ket = np.asarray(ket, dtype=complex)
    if ket.ndim != 1 or len(ket) < 2 or not np.isclose(np.vdot(ket,ket), 1.0, atol=1e-8):
        raise ValueError("Expected a normalized Fock ket")
    if edge_levels < 1:
        raise ValueError("edge_levels must be positive")
    x = origin*np.eye(len(ket)) + oscillator_length*x_fock(len(ket))
    mean = float(np.vdot(ket, x @ ket).real)
    mean2 = float(np.vdot(ket, x @ x @ ket).real)
    probs = np.abs(ket)**2
    return {
        "mean": mean,
        "sigma": float(np.sqrt(max(0.0, mean2 - mean*mean))),
        "mean_n": float(np.dot(np.arange(len(ket)), probs)),
        "edge_population": float(probs[-min(edge_levels,len(ket)):].sum()),
    }


def orthonormalized_kernel(kernel, overlap, *, min_eigenvalue=1e-8):
    """Löwdin S^(-1/2) K S^(-1/2) for a well-conditioned packet basis."""
    s = np.asarray(overlap, dtype=complex)
    eig, vec = np.linalg.eigh(s)
    if eig[0] <= min_eigenvalue:
        raise ValueError(
            f"Gaussian overlap matrix is ill-conditioned: min eigenvalue={eig[0]:.3g}"
        )
    inv = (vec / np.sqrt(eig)) @ vec.conj().T
    return np.einsum("ij,...jk,kl->...il", inv, np.asarray(kernel), inv)
