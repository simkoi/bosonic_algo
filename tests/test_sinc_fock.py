"""Checks for actual sinc-DVR functions projected onto a finite Fock basis."""
import importlib.util

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.integrate import simpson

from bosonic_algo.config import MODEL_DEFAULTS, dynamics_config
from bosonic_algo.dvr import SincDVRHamiltonian
from bosonic_algo.physics import coordinate_lengths
from bosonic_algo.sinc_fock import (
    FiniteFockHamiltonian, SincFockProjection, compare_sinc_dvr_fock,
    sinc_dvr_functions, sinc_fock_coefficients,
)


def _small():
    r = np.arange(-2., 2.01, 1.)
    R = np.arange(-4.5, -3.49, .5)
    dvr = SincDVRHamiltonian(r, R, MODEL_DEFAULTS)
    cfg = dynamics_config({
        "basis": {"Nr": 8, "NR": 8, "Nquad_r": 18, "Nquad_R": 18},
        "cavity": {"enabled": False},
        "runtime": {"show_progress": False},
    })
    return dvr, cfg


def test_sinc_cardinality_and_fourier_projection():
    grid = np.arange(-2., 3., 1.)
    values = sinc_dvr_functions(grid, grid)
    assert np.allclose(values, np.eye(len(grid)))

    # Numerical quadrature against normalized full-line HO vacuum: no
    # approximation to Gaussian or to sinc is used in the projection code.
    ell = 1.0
    c = sinc_fock_coefficients(
        grid, cutoff=6, oscillator_length=ell, quadrature_order=384,
    )
    x = np.linspace(-30., 30., 60001)
    ho0 = np.pi**(-.25)/np.sqrt(ell)*np.exp(-.5*(x/ell)**2)
    expected = simpson(ho0[:, None]*sinc_dvr_functions(x, grid), x=x, axis=0)
    assert np.allclose(c[0], expected, atol=2e-6)
    twice = sinc_fock_coefficients(
        grid, cutoff=6, oscillator_length=ell, quadrature_order=768,
    )
    assert np.allclose(c, twice, atol=1e-11)


def test_tensor_product_sinc_projection_and_rank_deficiency():
    dvr, cfg = _small()
    selected = [1, 4, 8]
    p = SincFockProjection.from_dvr(dvr, cfg, grid_indices=selected)
    assert p.C.shape == (64, len(selected))
    assert p.grid_indices.tolist() == selected
    assert np.array_equal(
        p.grid_pairs,
        np.array([divmod(i, len(dvr.R)) for i in selected]),
    )
    for column, index in enumerate(selected):
        ir, iR = divmod(index, len(dvr.R))
        assert np.allclose(
            p.C[:, column], np.kron(p.C_r[:, ir], p.C_R[:, iR])
        )
    assert np.all((p.captured_norms >= 0) & (p.captured_norms <= 1+1e-8))
    assert np.allclose(p.overlap, p.overlap.conj().T)
    assert np.isclose(p.diagnostics()["selected_grid_points"], 3)

    # More selected DVR nodes than available Fock dimensions => singular S.
    cfg_tiny = dynamics_config({
        "basis": {"Nr": 2, "NR": 2, "Nquad_r": 12, "Nquad_R": 12},
    })
    rank_limited = SincFockProjection.from_dvr(
        dvr, cfg_tiny, grid_indices=np.arange(5),
    )
    assert rank_limited.diagnostics()["rank"] <= 4
    with pytest.raises(ValueError, match="rank-deficient"):
        rank_limited.orthonormal_columns()


def test_fock_matrix_free_and_sinc_kernel_at_zero():
    dvr, cfg = _small()
    p = SincFockProjection.from_dvr(dvr, cfg, grid_indices=[2, 4])
    ff = FiniteFockHamiltonian(cfg)
    eye = np.eye(ff.dimension, dtype=complex)
    H = ff.operator @ eye
    assert np.allclose(H, H.conj().T, atol=1e-10)
    assert np.allclose(ff.operator @ p.C, H @ p.C)

    zero = ff.propagate_columns([0., .03], p.C, targets=p.C)
    assert np.allclose(zero[0], p.overlap)
    assert np.allclose(zero[1], p.C.conj().T@expm(-1j*H*.03)@p.C, atol=1e-8)

    result = compare_sinc_dvr_fock(
        dvr, cfg, [0., .03], grid_indices=[2, 4],
        include_dual=True,
    )
    assert result["kernel_dvr"].shape == (2, 2, 2)
    assert np.allclose(result["kernel_dvr"][0], np.eye(2))
    assert np.allclose(
        result["kernel_fock_projected"][0], result["overlap_fock"]
    )


def test_orthonormal_projected_sinc_and_dual_representation():
    dvr, cfg = _small()
    p = SincFockProjection.from_dvr(dvr, cfg, grid_indices=[1, 9])
    Q = p.orthonormal_columns(min_eigenvalue=1e-12)
    assert np.allclose(Q.conj().T@Q, np.eye(2), atol=1e-8)
    assert np.allclose(p.dual_kernel(p.overlap), np.eye(2), atol=1e-8)


@pytest.mark.parametrize("indices", [[-1], [100], [1, 1], [1.0]])
def test_invalid_sinc_grid_indices(indices):
    dvr, cfg = _small()
    with pytest.raises((ValueError, IndexError)):
        SincFockProjection.from_dvr(dvr, cfg, grid_indices=indices)


def _quantum_installed():
    return (importlib.util.find_spec("qiskit") is not None and
            importlib.util.find_spec("bosonic_qiskit") is not None)


@pytest.mark.skipif(_quantum_installed(), reason="Optional dependency test")
def test_sinc_quantum_requires_dependencies():
    from bosonic_algo.fourier import FourierFit
    from bosonic_algo.tgifs_matrix_elements import sinc_direct_statevector_matrix_element
    dvr, cfg = _small()
    p = SincFockProjection.from_dvr(dvr, cfg, grid_indices=[1])
    fit = FourierFit(
        np.array([[1, 0]]), np.array([[.2, 0.]]),
        np.array([.01]), np.array([.0]), .2,
        {"model": MODEL_DEFAULTS},
    )
    with pytest.raises(RuntimeError, match="qiskit"):
        sinc_direct_statevector_matrix_element(
            cfg, fit, p, 0, 0, 0., nsteps=None,
        )


@pytest.mark.skipif(not _quantum_installed(), reason="Requires Bosonic-Qiskit")
def test_sinc_hadamard_matches_direct_on_small_circuit():
    from bosonic_algo.fourier import FourierFit
    from bosonic_algo.tgifs_matrix_elements import (
        sinc_direct_statevector_matrix_element, sinc_hadamard_matrix_element,
    )
    dvr, cfg = _small()
    quantum_cfg = dynamics_config({
        "basis": {"Nr": 2, "NR": 2, "Nquad_r": 12, "Nquad_R": 12},
    })
    p = SincFockProjection.from_dvr(
        dvr, quantum_cfg, grid_indices=[1, 4],
    )
    fit = FourierFit(
        np.array([[1, 0]]), np.array([[.2, 0.]]),
        np.array([.01]), np.array([.0]), .2,
        {"model": MODEL_DEFAULTS},
    )
    for time in (0., .04):
        direct = sinc_direct_statevector_matrix_element(
            quantum_cfg, fit, p, 0, 1, time, nsteps=1 if time else None,
        )
        measured = sinc_hadamard_matrix_element(
            quantum_cfg, fit, p, 0, 1, time, nsteps=1 if time else None,
        )
        assert np.allclose(direct, measured, atol=1e-8)
