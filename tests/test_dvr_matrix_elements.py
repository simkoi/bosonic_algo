"""Dependency-light numerical regression tests for 2D sinc-DVR and packets."""
import numpy as np
import pytest
from scipy.linalg import expm

from bosonic_algo.config import MODEL_DEFAULTS
from bosonic_algo.dvr import SincDVRHamiltonian, sinc_kinetic
from bosonic_algo.gaussian_basis import (
    analytic_gaussian_overlap, gaussian_columns_on_dvr,
    truncated_squeezed_state, fock_packet_diagnostics,
    fock_product_columns, orthonormalized_kernel,
)
from bosonic_algo.matrix_element_reference import (
    propagate_hermitian_matrix, finite_fock_hamiltonian,
    compare_gaussian_references,
)


def _dvr():
    # Grid avoids Coulomb singularities at +/-L_SM/2.
    r = np.linspace(-3.0, 3.0, 13)
    R = np.linspace(-4.0, -2.0, 9)
    return SincDVRHamiltonian(r, R, MODEL_DEFAULTS)


def test_kinetic_and_matrix_free_dense_agree():
    d = _dvr()
    H = d.dense()
    assert np.allclose(H, H.conj().T)
    np.random.seed(40)
    v = np.random.randn(d.dimension) + 1j*np.random.randn(d.dimension)
    assert np.allclose(d.operator @ v, H @ v, atol=1e-11)
    V = np.column_stack([v, 2*v.conj()])
    assert np.allclose(d.operator @ V, H @ V, atol=1e-11)
    assert np.isclose(d.trace, np.trace(H))
    assert np.allclose(sinc_kinetic(4, .5, 1.), sinc_kinetic(4, .5, 1.).T)


def test_exact_dvr_matrix_elements_against_dense_expm():
    d = _dvr()
    indices = [5, 31, 71]
    e = np.eye(d.dimension)[:, indices]
    times = [0.0, 0.02, 0.1]
    values = d.propagate_columns(times, e, targets=e)
    assert values.shape == (3, len(indices), len(indices))
    assert np.allclose(values[0], np.eye(len(indices)))
    for ti, mat in zip(times, values):
        ref = e.conj().T @ expm(-1j * d.dense() * ti) @ e
        assert np.allclose(mat, ref, atol=5e-10)


def test_overlap_and_sampled_packet_norms():
    d = _dvr()
    points = np.array([[0., -3.], [1.0, -3.0], [0.0, -2.5]])
    packets = gaussian_columns_on_dvr(d, points, 0.6, .3)
    measured = packets.conj().T @ packets
    analytic = analytic_gaussian_overlap(points, .6, .3)
    assert np.allclose(np.diag(measured), 1.)
    assert np.allclose(measured, measured.conj().T)
    assert np.allclose(analytic, analytic.T)
    assert np.allclose(np.diag(analytic), 1.)


def test_gaussian_kernel_t_zero_and_orthogonalization():
    d = _dvr()
    points = np.array([[0., -3.], [1., -3.]])
    out = compare_gaussian_references(
        d, points, sigma_r=.55, sigma_R=.25, times=[0., .03]
    )
    assert np.allclose(out["kernel_dvr"][0], out["overlap_dvr"])
    k = orthonormalized_kernel(out["kernel_dvr"], out["overlap_dvr"])
    assert np.allclose(k[0], np.eye(2), atol=1e-10)
    with pytest.raises(ValueError, match="ill-conditioned"):
        orthonormalized_kernel(np.eye(2), np.ones((2,2)))


def test_fock_packet_moments_at_unsqueezed_center():
    sigma = 1/np.sqrt(2)
    state = truncated_squeezed_state(
        center=0., sigma=sigma, cutoff=16, oscillator_length=1.
    )
    assert np.isclose(np.linalg.norm(state), 1.)
    diag = fock_packet_diagnostics(state, oscillator_length=1.)
    assert abs(diag["mean"]) < 1e-10
    assert np.isclose(diag["sigma"], sigma)
    assert diag["edge_population"] < 1e-10
    states = fock_product_columns(
        [[0,0],[.3,.1]], sigma, sigma,
        Nr=8, NR=8, lr=1., lR=1.,
    )
    assert np.allclose(np.linalg.norm(states,axis=0),1.)


def test_dense_fock_reference_and_phase(tiny_config):
    cfg = tiny_config
    H = finite_fock_hamiltonian(cfg)
    assert H.shape == (4,4)
    packets = np.eye(4)[:, :2]
    ref = propagate_hermitian_matrix(H, packets, [0.,.1], hbar=cfg["model"]["hbar"])
    assert np.allclose(ref[0], np.eye(2))
    exact = packets.T.conj() @ expm(-1j*H*.1) @ packets
    assert np.allclose(ref[1], exact, atol=1e-10)


@pytest.mark.parametrize("r,R", [
    ([0,1,2],[0,1,2]),
    ([0,1,2],[-1,0,2]),
])
def test_grid_validation(r,R):
    if list(R) == [-1,0,2]:
        with pytest.raises(ValueError, match="uniform"):
            SincDVRHamiltonian(r,R,MODEL_DEFAULTS)
    else:
        assert SincDVRHamiltonian(r,R,MODEL_DEFAULTS).dimension==9
