"""Classical propagator references for DVR and the same finite-Fock basis as TGIFS.

Comparing Gaussian-projected sinc-DVR, finite-Fock and TGIFS amplitudes
separates basis errors, Fourier-fit errors and TGIFS/Trotter errors.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from .dvr import SincDVRHamiltonian
from .gaussian_basis import gaussian_columns_on_dvr, fock_product_columns
from .physics import coordinate_lengths, potential_matrix, kinetic_1d
from .physics import shin_metiu_potential


def propagate_hermitian_matrix(H, states, times, *, hbar=1.0, targets=None):
    """Small dense-H reference for <target|exp(-iHt/hbar)|source>.

    First axis of result indexes time; last two axes index target and source.
    targets=None means use states as targets. Eigenvectors are reused across t.
    """
    H = np.asarray(H, dtype=complex)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or not np.allclose(H, H.conj().T):
        raise ValueError("H must be a Hermitian square matrix")
    if hbar <= 0:
        raise ValueError("hbar must be positive")
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("times must be a nonempty finite vector")
    states = np.asarray(states, dtype=complex)
    if states.ndim == 1:
        states = states[:, None]
    if states.ndim != 2 or states.shape[0] != H.shape[0]:
        raise ValueError("states must have shape (dimension, n_sources)")
    targets = states if targets is None else np.asarray(targets, dtype=complex)
    if targets.ndim == 1:
        targets = targets[:, None]
    if targets.ndim != 2 or targets.shape[0] != H.shape[0]:
        raise ValueError("targets must have shape (dimension, n_targets)")
    energy, eigen = eigh(H)
    src_eig = eigen.conj().T @ states
    target_eig = targets.conj().T @ eigen
    phases = np.exp(-1j * np.outer(times, energy) / hbar)
    return np.einsum("ik,tk,kj->tij", target_eig, phases, src_eig)


def finite_fock_hamiltonian(cfg, *, fit=None):
    """Dense cavity-free Shin--Metiu Hamiltonian matching classical.py.

    This is the exact truncated-Fock Hamiltonian, not the Gaussian gate
    approximation to free kinetic motion used in TGIFS.
    """
    if cfg["cavity"]["enabled"]:
        raise ValueError("Finite-Fock reference initially supports cavity disabled")
    b, model = cfg["basis"], cfg["model"]
    Nr, NR = int(b["Nr"]), int(b["NR"])
    lr, lR = coordinate_lengths(model)
    Tr = kinetic_1d(Nr, model["me"], lr, model["hbar"])
    TR = kinetic_1d(NR, model["M"], lR, model["hbar"])
    V = potential_matrix(
        (lambda r,R: shin_metiu_potential(r,R,model)) if fit is None
        else fit.potential, cfg,
    )
    H = (np.kron(Tr, np.eye(NR))
         + np.kron(np.eye(Nr), TR)
         + V)
    return 0.5*(H + H.conj().T)


def compare_gaussian_references(dvr: SincDVRHamiltonian, centers, *,
                                sigma_r, sigma_R, times, fit=None,
                                fock_config=None):
    """Return classical Gaussian kernel and overlap, plus optional Fock result.

    DVR columns represent normalized Gaussian packets sampled at DVR nodes.
    If fit is not None, construct the corresponding fitted DVR Hamiltonian
    independently of the supplied exact-potential DVR.
    """
    points = np.asarray(centers, dtype=float)
    basis = gaussian_columns_on_dvr(dvr, points, sigma_r, sigma_R)
    s_dvr = basis.conj().T @ basis
    fitted = SincDVRHamiltonian(dvr.r, dvr.R, dvr.model, fit=fit) if fit is not None else dvr
    k_dvr = fitted.propagate_columns(times, basis, targets=basis)
    out = {"times": np.asarray(times), "overlap_dvr": s_dvr, "kernel_dvr": k_dvr}
    if fock_config is not None:
        model, b = fock_config["model"], fock_config["basis"]
        lr, lR = coordinate_lengths(model)
        fock_states = fock_product_columns(
            points, sigma_r, sigma_R, Nr=int(b["Nr"]), NR=int(b["NR"]),
            lr=lr, lR=lR, r0=model["r0"], R0=model["R0"]
        )
        out["overlap_fock"] = fock_states.conj().T @ fock_states
        H = finite_fock_hamiltonian(fock_config, fit=fit)
        out["kernel_fock"] = propagate_hermitian_matrix(
            H, fock_states, times, hbar=model["hbar"],
        )
    return out
