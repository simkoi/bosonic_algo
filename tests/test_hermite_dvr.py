"""Finite-Fock/Hermite DVR basis and propagator regression tests."""
import importlib.util

import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import expm

from bosonic_algo.config import MODEL_DEFAULTS, dynamics_config
from bosonic_algo.fourier import FourierFit
from bosonic_algo.hermite_dvr import (
    HermiteDVR1D, HermiteDVRBasis, HermiteDVRHamiltonian,
    compare_hermite_dvr,
)
from bosonic_algo.matrix_element_reference import finite_fock_hamiltonian


@pytest.fixture
def hermite_cfg():
    return dynamics_config({
        "basis": {"Nr": 4, "NR": 4, "Nquad_r": 24, "Nquad_R": 24},
        "time": {"start": 0., "stop": .2, "points": 3},
        "tgifs": {"substeps": 1},
        "runtime": {"show_progress": False},
        "cavity": {"enabled": False},
    })


def _constant_fit(constant=0.4):
    return FourierFit(
        np.array([[1, 0]], dtype=int),
        np.array([[.2, 0]], dtype=float),
        np.array([0.]), np.array([0.]), constant,
        {"model": MODEL_DEFAULTS},
    )


@pytest.mark.parametrize("N", [2, 4, 8, 16])
def test_hermite_nodes_weights_and_cardinal_property(N):
    ell, origin = 2.3, -.7
    basis = HermiteDVR1D.from_fock(
        N, oscillator_length=ell, origin=origin,
    )
    q, w = hermgauss(N)
    assert np.allclose(basis.dimensionless_nodes, q, atol=2e-14)
    assert np.allclose(basis.gaussian_weights, w, atol=2e-13)
    assert np.allclose(basis.U.T @ basis.U, np.eye(N), atol=2e-13)
    assert np.all(basis.U[0] > 0)
    assert np.all(basis.physical_weights > 0)
    sampled = basis.ho_wavefunctions(basis.coordinates)
    # Physical HO wavefunctions at quadrature nodes give the DVR eigenvectors.
    assert np.allclose(
        sampled * np.sqrt(basis.physical_weights)[:, None],
        basis.U.T, atol=3e-12,
    )
    cardinal = basis.cardinal_wavefunctions(basis.coordinates)
    expected = np.diag(1 / np.sqrt(basis.physical_weights))
    assert np.allclose(cardinal, expected, atol=3e-12)


def test_two_mode_transform_and_labels(hermite_cfg):
    dvr = HermiteDVRBasis.from_config(hermite_cfg)
    full = dvr.full_transform()
    assert full.shape == (16, 16)
    assert np.allclose(full.T @ full, np.eye(16), atol=1e-13)
    selected_indices = [1, 4, 7, 15]
    sub = dvr.select(selected_indices)
    assert np.array_equal(sub.grid_indices, selected_indices)
    assert np.array_equal(sub.grid_pairs, [[0,1],[1,0],[1,3],[3,3]])
    assert np.allclose(sub.C, full[:, selected_indices])
    assert np.allclose(sub.overlap, np.eye(len(selected_indices)), atol=1e-13)
    for row, (ir, iR) in enumerate(sub.grid_pairs):
        assert np.allclose(
            sub.centers[row],
            [dvr.r.coordinates[ir], dvr.R.coordinates[iR]],
        )
        assert sub.quadrature_weights[row] == pytest.approx(
            dvr.r.physical_weights[ir] * dvr.R.physical_weights[iR]
        )


@pytest.mark.parametrize("bad", [[-1], [16], [0,0], [1.0], []])
def test_hermite_rejects_bad_indices(hermite_cfg, bad):
    dvr = HermiteDVRBasis.from_config(hermite_cfg)
    with pytest.raises((IndexError, ValueError)):
        dvr.select(bad)


def test_hermite_matrix_free_matches_dense_and_propagator(hermite_cfg):
    h = HermiteDVRHamiltonian(hermite_cfg)
    H = h.dense()
    assert np.allclose(H, H.T.conj())
    rng = np.random.default_rng(100)
    v = rng.normal(size=(h.dimension, 3)) + 1j*rng.normal(size=(h.dimension, 3))
    assert np.allclose(h.operator @ v, H @ v, atol=2e-12)
    assert np.isclose(h.trace, np.trace(H))
    e = np.eye(h.dimension, dtype=complex)[:, [1, 3, 7]]
    times = [0., .03, .1]
    k = h.propagate_columns(times, e, targets=e)
    assert np.allclose(k[0], np.eye(3))
    for t, block in zip(times, k):
        reference = e.conj().T @ expm(-1j*t*H) @ e
        assert np.allclose(block, reference, atol=2e-9)


def test_hermite_fock_transformed_kernel_matches_direct_fock(hermite_cfg):
    indices = [1, 3, 6]
    out = compare_hermite_dvr(
        hermite_cfg, [0., .1], grid_indices=indices, fit=None,
    )
    V = out["selection"].C
    H = finite_fock_hamiltonian(hermite_cfg)
    assert np.allclose(out["overlap"], np.eye(3), atol=1e-13)
    assert np.allclose(out["kernel_hermite_quadrature"][0], np.eye(3))
    assert np.allclose(out["kernel_fock_transformed"][0], np.eye(3))
    expected = V.conj().T @ expm(-1j * .1 * H) @ V
    assert np.allclose(
        out["kernel_fock_transformed"][1], expected, atol=2e-9,
    )


def test_constant_potential_quadrature_and_fock_agree(hermite_cfg):
    # For a constant potential, the two Hamiltonian representations are
    # exactly related by the finite-Fock basis transformation. Nonconstant
    # potentials can disagree due to the Hermite quadrature approximation.
    fit = _constant_fit()
    out = compare_hermite_dvr(
        hermite_cfg, [0., .06], grid_indices=[0, 2, 9],
        fit=fit,
    )
    assert np.allclose(
        out["kernel_hermite_quadrature"],
        out["kernel_fock_transformed"], atol=5e-9,
    )


def _has_quantum():
    return (importlib.util.find_spec("qiskit") is not None
            and importlib.util.find_spec("bosonic_qiskit") is not None)


@pytest.mark.skipif(_has_quantum(), reason="Tests missing quantum dependency")
def test_hermite_quantum_dependency_error(hermite_cfg):
    from bosonic_algo.tgifs_matrix_elements import (
        hermite_direct_statevector_matrix_element,
    )
    selection = HermiteDVRBasis.from_config(hermite_cfg).select([1, 2])
    with pytest.raises(RuntimeError, match="qiskit"):
        hermite_direct_statevector_matrix_element(
            hermite_cfg, _constant_fit(), selection, 0, 1, 0.,
        )


@pytest.mark.skipif(not _has_quantum(), reason="Requires compatible Bosonic-Qiskit")
def test_hermite_hadamard_vs_direct_for_small_circuit(hermite_cfg):
    from bosonic_algo.tgifs_matrix_elements import (
        hermite_direct_statevector_matrix_element,
        hermite_hadamard_matrix_element,
    )
    selection = HermiteDVRBasis.from_config(hermite_cfg).select([1, 2])
    fit = _constant_fit()
    for t in (0., .04):
        kw = {"nsteps": 1 if t else None}
        exact = hermite_direct_statevector_matrix_element(
            hermite_cfg, fit, selection, 0, 1, t, **kw,
        )
        measured = hermite_hadamard_matrix_element(
            hermite_cfg, fit, selection, 0, 1, t, shots=None, **kw,
        )
        assert np.allclose(exact, measured, atol=2e-8)



def test_coordinate_vs_orthonormal_dvr_kernel(hermite_cfg):
    from bosonic_algo.hermite_dvr import (
        coordinate_kernel_from_dvr, dvr_kernel_from_coordinate,
    )
    out = compare_hermite_dvr(
        hermite_cfg, [0., .02], grid_indices=[0, 2, 9], include_fock=False,
    )
    k = out["kernel_hermite_quadrature"]
    w = out["quadrature_weights"]
    coord = coordinate_kernel_from_dvr(k, w)
    assert np.allclose(coord, out["kernel_hermite_coordinate"])
    assert np.allclose(dvr_kernel_from_coordinate(coord, w), k)
    assert np.allclose(coord[0], np.diag(1/w), atol=1e-10)
    with pytest.raises(ValueError):
        coordinate_kernel_from_dvr(k, [1, 2])
    with pytest.raises(ValueError):
        coordinate_kernel_from_dvr(k, [-1, 1, 1])


def test_same_hamiltonian_basis_rotation_is_exact(hermite_cfg):
    from bosonic_algo.hermite_dvr import HermiteDVRHamiltonian, HermiteDVRBasis
    h = HermiteDVRHamiltonian(hermite_cfg)
    U = HermiteDVRBasis.from_config(hermite_cfg).full_transform()
    H_dvr = h.dense()
    H_fock = h.as_fock_operator() @ np.eye(h.dimension)
    assert np.allclose(H_fock, U @ H_dvr @ U.conj().T, atol=2e-11)
    sel = [0, 2, 7]
    result = compare_hermite_dvr(
        hermite_cfg, [0., .04], grid_indices=sel,
        include_fock=False, verify_basis_transform=True,
    )
    assert np.max(np.abs(result["basis_transform_error"])) < 2e-9


def test_error_budget_separates_fit_and_representation(hermite_cfg):
    from bosonic_algo.hermite_dvr import compare_hermite_potential_errors
    fit = FourierFit(
        np.array([[1, 0]], dtype=int),
        np.array([[.1, 0.]], dtype=float),
        np.array([.05]), np.array([.02]), .35,
        {"model": MODEL_DEFAULTS},
    )
    data = compare_hermite_potential_errors(
        hermite_cfg, [0., .03, .1], fit=fit, grid_indices=[0, 2, 7]
    )
    assert np.allclose(data["kernel_dvr_exact"][0], np.eye(3))
    assert np.allclose(data["kernel_dvr_fitted"][0], np.eye(3))
    assert np.max(abs(data["error_basis_exact"])) < 2e-9
    assert np.max(abs(data["error_basis_fitted"])) < 2e-9
    assert np.allclose(data["error_fit_dvr"],
        data["kernel_dvr_fitted"]-data["kernel_dvr_exact"])
    assert np.allclose(data["error_fit_fock"],
        data["kernel_fock_fitted"]-data["kernel_fock_exact"])
    assert np.max(abs(data["error_fit_dvr"][1:])) > 1e-10


def test_error_budget_requires_fit(hermite_cfg):
    from bosonic_algo.hermite_dvr import compare_hermite_potential_errors
    with pytest.raises(ValueError, match="FourierFit"):
        compare_hermite_potential_errors(
            hermite_cfg, [0., .02], fit=None, grid_indices=[1],
        )


@pytest.mark.skipif(not _has_quantum(), reason="Requires compatible Bosonic-Qiskit")
def test_dense_control_hadamard_matches_direct(hermite_cfg):
    from bosonic_algo.tgifs_matrix_elements import (
        hermite_direct_statevector_matrix_element,
        hermite_hadamard_matrix_element,
    )
    cfg = dynamics_config({
        "basis": {"Nr": 2, "NR": 2, "Nquad_r": 12, "Nquad_R": 12},
        "cavity": {"enabled": False},
        "tgifs": {"substeps": 1},
    })
    selection = HermiteDVRBasis.from_config(cfg).select([0, 1])
    for t in (0., .04):
        kw = {"nsteps": 1} if t else {}
        direct = hermite_direct_statevector_matrix_element(
            cfg, _constant_fit(), selection, 0, 1, t, **kw
        )
        estimate = hermite_hadamard_matrix_element(
            cfg, _constant_fit(), selection, 0, 1, t,
            control_strategy="dense", max_dense_qubits=3, shots=None, **kw
        )
        assert np.allclose(estimate, direct, atol=1e-8)
