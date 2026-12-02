"""Quantum verification tests; safely skipped without Bosonic-Qiskit."""
import importlib.util
import numpy as np
import pytest

from bosonic_algo.fourier import FourierFit
from bosonic_algo.config import MODEL_DEFAULTS
from bosonic_algo.tgifs_matrix_elements import (
    direct_statevector_matrix_element, hadamard_matrix_element,
    hadamard_circuit, overlap_circuit,
)


def _fit():
    return FourierFit(
        np.array([[1, 0]], int),
        np.array([[.2, 0.]], float),
        np.array([.015]), np.array([.01]),
        0.35, {"model": MODEL_DEFAULTS},
    )


def _has_quantum():
    return (importlib.util.find_spec("qiskit") is not None and
            importlib.util.find_spec("bosonic_qiskit") is not None)


def test_quantum_dependency_error(tiny_config):
    if _has_quantum():
        pytest.skip("Requires separate integration run on compatible quantum stack")
    with pytest.raises(RuntimeError, match="qiskit"):
        overlap_circuit(
            tiny_config, _fit(), [0,0], [0,0], 0,
            sigma_r=1., sigma_R=1.,
        )


@pytest.mark.skipif(not _has_quantum(), reason="Install Qiskit and Bosonic-Qiskit")
def test_small_zero_and_finite_time_hadamard_matches_direct(tiny_config):
    cfg = tiny_config
    fit = _fit()
    bra = [0., -.1]
    ket = [.1, -.1]
    for t in [0., .1]:
        direct = direct_statevector_matrix_element(
            cfg, fit, bra, ket, t, sigma_r=1.5,
            sigma_R=.4, nsteps=1 if t else None,
        )
        measured = hadamard_matrix_element(
            cfg, fit, bra, ket, t, sigma_r=1.5,
            sigma_R=.4, nsteps=1 if t else None,
        )
        assert np.allclose(measured, direct, atol=1e-8)


@pytest.mark.skipif(not _has_quantum(), reason="Install Qiskit and Bosonic-Qiskit")
def test_hadamard_circuit_uses_two_ancillas(tiny_config):
    c, test, steps = hadamard_circuit(
        tiny_config, _fit(), [0.,0.], [0.,0.], 0.,
        sigma_r=1.5, sigma_R=.4,
    )
    assert steps == 0
    assert test in c.qubits
    assert any(r.name == "tgifs_anc" for r in c.qregs)
    assert any(r.name == "hadamard_test" for r in c.qregs)
