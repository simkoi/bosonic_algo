"""Arbitrary Gaussian-state TGIFS overlaps and two-ancilla Hadamard tests.

Builds TGIFS gates as in tgifs.py but does not change the existing solver.
All amplitudes include the Fourier constant C0 phase. Register ordering is
(R, r, optional photon, TGIFS ancilla), plus a separate test control.

This circuit route is intended for small verification problems. A controlled
large TGIFS evolution is extremely costly and depends on a compatible
Bosonic-Qiskit/Qiskit version with controllable unitary instructions.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm

from .gaussian_basis import alpha_for_center, squeeze_for_width
from .physics import coordinate_lengths, p_fock


def _quantum():
    try:
        import qiskit
        import bosonic_qiskit
        from qiskit.circuit.library import UnitaryGate
        from qiskit.quantum_info import Statevector
    except ImportError as exc:
        raise RuntimeError(
            "Quantum matrix elements require compatible qiskit and bosonic_qiskit"
        ) from exc
    return qiskit, bosonic_qiskit, UnitaryGate, Statevector


@dataclass
class TGIFSRegisters:
    qR: object
    qr: object
    anc: object
    qph: object | None = None

    @property
    def registers(self):
        return [self.qR, self.qr] + ([self.qph] if self.qph is not None else []) + [self.anc]

    @property
    def qubits(self):
        return [q for reg in self.registers for q in reg]


def _registers(cfg):
    qiskit, bq, _, _ = _quantum()
    NR, Nr = int(cfg["basis"]["NR"]), int(cfg["basis"]["Nr"])
    if Nr < 2 or NR < 2 or Nr.bit_count()!=1 or NR.bit_count()!=1:
        raise ValueError("TGIFS Fock cutoffs must be powers of two >= 2")
    qR = bq.QumodeRegister(1, int(np.log2(NR)), name="Rmode")
    qr = bq.QumodeRegister(1, int(np.log2(Nr)), name="rmode")
    cav = cfg["cavity"]
    qph = None
    if cav["enabled"]:
        nph = int(cav["cutoff_ph"])
        if nph < 2 or nph.bit_count() != 1:
            raise ValueError("Photon cutoff must be a power of two >= 2")
        qph = bq.QumodeRegister(1, int(np.log2(nph)), name="phmode")
    anc = qiskit.QuantumRegister(1, name="tgifs_anc")
    return TGIFSRegisters(qR, qr, anc, qph)


def _cv(regs):
    _, bq, _, _ = _quantum()
    try:
        return bq.CVCircuit(*regs.registers, force_parameterized_unitary_gate=False)
    except TypeError:
        return bq.CVCircuit(*regs.registers)


def _append_tgifs_substep(c, regs, cfg, fit, dt):
    """Same TGIFS/Strang gate ordering and parameters as the existing engine."""
    _, _, UnitaryGate, _ = _quantum()
    model, cav, alg, b = (cfg[k] for k in ("model", "cavity", "tgifs", "basis"))
    Nr, NR = int(b["Nr"]), int(b["NR"])
    lr, lR = coordinate_lengths(model)
    origin_phase = fit.mu_phys[:, 0]*model["R0"] + fit.mu_phys[:, 1]*model["r0"]
    A = fit.A*np.cos(origin_phase) + fit.B*np.sin(origin_phase)
    B = fit.B*np.cos(origin_phase) - fit.A*np.sin(origin_phase)
    kappas = fit.mu_phys * (0.5*np.array([lR,lr]))[None, :]
    anc, qR, qr, qph = regs.anc, regs.qR, regs.qr, regs.qph
    hyz = UnitaryGate(
        np.array([[1,-1j],[1j,-1]], dtype=complex)/np.sqrt(2), label="Hyz"
    )

    def cd(alpha, mode):
        cache = c.__dict__.setdefault("_controlled_displacement_cache", {})
        key = (tuple(mode), complex(alpha))
        if key not in cache:
            c.cv_c_d(alpha, mode, anc[0])
            cache[key] = c.data[-1].operation
        else:
            try:
                c.append(cache[key], [*mode, anc[0]], copy=False)
            except TypeError:
                c.append(cache[key], [*mode, anc[0]])

    def wx(k):
        c.ry(-np.pi/2, anc[0])
        for kk, mode in zip(k, (qR[0], qr[0])):
            if abs(kk) > 1e-14:
                cd(1j*kk/np.sqrt(2), mode)
        c.ry(np.pi/2, anc[0])

    def utheta(k, theta):
        wx(-np.asarray(k))
        c.rz(-2*theta, anc[0])
        wx(np.asarray(k))

    def gcos(k, theta):
        utheta(-k, theta)
        utheta(k, theta)

    def gsin(k, theta):
        c.append(hyz, [anc[0]])
        utheta(-k, -theta)
        utheta(k, theta)
        c.append(hyz, [anc[0]])

    def potential():
        for k, a, bb in zip(kappas, A, B):
            if abs(a) > alg["coeff_tol"]:
                gcos(k, -a*dt/2)
            if abs(bb) > alg["coeff_tol"]:
                gsin(k, -bb*dt/2)

    def kinetic(time, mass, ell, mode, n):
        if alg["kinetic"] == "matrix":
            P = p_fock(n)
            U = expm(-1j*(model["hbar"]*time/(2*mass*ell**2))*(P@P))
            c.cv_gate_from_matrix(U, qumodes=mode, label="kinetic")
        elif alg["kinetic"] == "gaussian":
            s = model["hbar"]*time/(mass*ell**2)
            phi = np.arctan(s/2)
            c.cv_r(-phi/2+np.pi/4, mode)
            if abs(s) > 1e-15:
                c.cv_sq(-np.arcsinh(s/2), mode)
            c.cv_r(-phi/2-np.pi/4, mode)
        else:
            raise ValueError("TGIFS kinetic implementation must be gaussian or matrix")

    def corrected_sum(chi, source, target):
        c.cv_sum(chi, source, target)
        op = c.data.pop().operation
        try:
            c.append(op, [*target, *source], copy=False)
        except TypeError:
            c.append(op, [*target, *source])

    def photon_matter():
        pref = dt*cav["lambda_alpha"]*np.sqrt(cav["omega_alpha"])
        c.cv_r(np.pi/2, qph[0])
        corrected_sum(pref*lR, qR[0], qph[0])
        corrected_sum(-pref*lr, qr[0], qph[0])
        c.cv_r(-np.pi/2, qph[0])
        d0 = model["R0"]-model["r0"]
        if abs(d0) > 1e-14:
            c.cv_d(-1j*pref*d0/np.sqrt(2), qph[0])

    def x2(s, mode, n):
        if abs(s) < 1e-15:
            return
        c.cv_r(np.pi/2, mode)
        kinetic(s, 1., 1., mode, n)
        c.cv_r(-np.pi/2, mode)

    def dse():
        scale = dt*cav["lambda_alpha"]**2
        d0 = model["R0"]-model["r0"]
        x2(scale*lR*lR, qR[0], NR)
        x2(scale*lr*lr, qr[0], Nr)
        chi = -scale*lR*lr
        if abs(chi) >= 1e-15:
            c.cv_r(np.pi/2, qr[0])
            corrected_sum(chi, qR[0], qr[0])
            c.cv_r(-np.pi/2, qr[0])
        if abs(d0) > 1e-14:
            c.cv_d(-1j*scale*d0*lR/np.sqrt(2), qR[0])
            c.cv_d(1j*scale*d0*lr/np.sqrt(2), qr[0])

    kinetic(dt/2, model["M"], lR, qR[0], NR)
    kinetic(dt/2, model["me"], lr, qr[0], Nr)
    if qph is not None:
        c.cv_r(-cav["omega_alpha"]*dt/2, qph[0])
    potential()
    if qph is not None:
        photon_matter()
        if cav["include_dse"]:
            dse()
        c.cv_r(-cav["omega_alpha"]*dt/2, qph[0])
    kinetic(dt/2, model["M"], lR, qR[0], NR)
    kinetic(dt/2, model["me"], lr, qr[0], Nr)
    return c


def packet_circuit(cfg, regs, center, *, sigma_r, sigma_R):
    """Unitary product-packet preparation; no initialize(), so invertible."""
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("center must be (r,R)")
    model = cfg["model"]
    lr,lR = coordinate_lengths(model)
    c = _cv(regs)
    sr = squeeze_for_width(sigma_r, lr)
    sR = squeeze_for_width(sigma_R, lR)
    ar = alpha_for_center(center[0], model["r0"], lr)
    aR = alpha_for_center(center[1], model["R0"], lR)
    c.cv_sq(sr, regs.qr[0])
    c.cv_d(ar, regs.qr[0])
    c.cv_sq(sR, regs.qR[0])
    c.cv_d(aR, regs.qR[0])
    return c


def _nsteps(cfg, time, nsteps):
    if time < 0 or not np.isfinite(time):
        raise ValueError("time must be finite and nonnegative")
    if time == 0:
        return 0
    if nsteps is None:
        t = cfg["time"]
        output_dt = (t["stop"]-t["start"])/max(1,int(t["points"])-1)
        max_dt = output_dt / int(cfg["tgifs"]["substeps"])
        if max_dt <= 0:
            raise ValueError("Must choose positive time spacing or explicit nsteps")
        return max(1, int(np.ceil(time/max_dt)))
    if int(nsteps) != nsteps or nsteps < 1:
        raise ValueError("nsteps must be a positive integer")
    return int(nsteps)


def evolution_circuit(cfg, fit, time: float, *, nsteps: int | None = None,
                      regs=None):
    """Build TGIFS evolution excluding C0 global phase.

    This excludes the scalar phase intentionally; it is restored to
    amplitudes after Hadamard measurements. Global phase on a controlled
    gate is physically meaningful, so the convention must remain explicit.
    """
    regs = _registers(cfg) if regs is None else regs
    count = _nsteps(cfg, float(time), nsteps)
    c = _cv(regs)
    if not count:
        return c, regs, 0
    step = _cv(regs)
    _append_tgifs_substep(step, regs, cfg, fit, float(time)/count)
    instruction = step.to_instruction()
    for _ in range(count):
        c.append(instruction, step.qubits)
    return c, regs, count


def overlap_circuit(cfg, fit, bra_center, ket_center, time, *, sigma_r,
                    sigma_R, nsteps=None):
    """Return a W circuit with <0|W|0> = <phi_bra,0|U|phi_ket,0>."""
    regs = _registers(cfg)
    prep_j = packet_circuit(cfg, regs, ket_center, sigma_r=sigma_r, sigma_R=sigma_R)
    prep_i = packet_circuit(cfg, regs, bra_center, sigma_r=sigma_r, sigma_R=sigma_R)
    evolution, _, count = evolution_circuit(
        cfg, fit, time, nsteps=nsteps, regs=regs,
    )
    w = _cv(regs)
    w.compose(prep_j, inplace=True)
    w.compose(evolution, inplace=True)
    w.compose(prep_i.inverse(), inplace=True)
    return w, count




def _controlled_overlap_gate(w, *, strategy="auto", max_dense_qubits=6):
    """Control a TGIFS overlap circuit, with an exact *small-system* fallback.

    Some Bosonic-Qiskit gates, and nested circuit.to_instruction() objects,
    can be evolved by Statevector but cannot be converted with to_gate().
    For small systems we explicitly evaluate W on every computational-basis
    vector and wrap the resulting dense, unitary matrix in UnitaryGate.
    This is still an actual controlled-gate Hadamard circuit, but is
    exponential in the number of target qubits and not hardware-efficient.

    strategy='native': fail immediately on unsupported gate conversion.
    strategy='dense': always use the small-system matrix construction.
    strategy='auto': try native, then dense if conversion fails.
    """
    _, _, UnitaryGate, Statevector = _quantum()
    if strategy not in ("auto", "native", "dense"):
        raise ValueError("control strategy must be 'auto', 'native' or 'dense'")
    if not isinstance(max_dense_qubits, int) or max_dense_qubits < 1:
        raise ValueError("max_dense_qubits must be a positive integer")

    native_failure = None
    if strategy != "dense":
        try:
            return w.to_gate(label="P_i† U P_j").control(1), "native"
        except Exception as exc:
            native_failure = exc
            if strategy == "native":
                raise RuntimeError(
                    "Native controlled TGIFS conversion failed: "
                    f"{type(exc).__name__}: {exc}. "
                    "For tiny examples, use control_strategy='dense'; "
                    "for larger systems, use direct statevector overlaps "
                    "until the primitive TGIFS gates have controlled decompositions."
                ) from exc

    n = w.num_qubits
    if n > max_dense_qubits:
        why = (f"Native control failed ({type(native_failure).__name__}: "
               f"{native_failure}). " if native_failure is not None else "")
        raise RuntimeError(
            f"{why}Dense controlled-TGIFS fallback limited to "
            f"{max_dense_qubits} target qubits, but this circuit has {n}. "
            "A larger dense unitary scales as 4**n; use "
            "hermite_direct_statevector_matrix_element for large systems "
            "or implement controls at the primitive CV-gate level."
        ) from native_failure

    dim = 1 << n
    matrix = np.empty((dim, dim), dtype=complex)
    try:
        for basis_index in range(dim):
            # Evolving |basis_index> uses the same custom CV instructions
            # as the verified *direct* statevector-overlap implementation.
            matrix[:, basis_index] = (
                Statevector.from_int(basis_index, dims=dim).evolve(w).data
            )
        mismatch = np.max(
            np.abs(matrix.conj().T @ matrix - np.eye(dim))
        )
        if mismatch > 1e-7:
            raise ValueError(
                f"Computed TGIFS overlap operation is not unitary "
                f"(max U†U-I={mismatch:.3g})"
            )
        return UnitaryGate(matrix, label="dense TGIFS overlap").control(1), "dense"
    except Exception as exc:
        why = (f"Native control failed ({type(native_failure).__name__}: "
               f"{native_failure}). " if native_failure is not None else "")
        raise RuntimeError(
            f"{why}Dense control fallback also failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _hadamard_quadrature_circuit(w, controlled_gate, quadrature):
    """Unmeasured test circuit; control register is separate from TGIFS ancilla."""
    qiskit, _, _, _ = _quantum()
    if quadrature not in ("real", "imag"):
        raise ValueError("quadrature must be 'real' or 'imag'")
    test = qiskit.QuantumRegister(1, name="hadamard_test")
    circuit = qiskit.QuantumCircuit(*w.qregs, test)
    circuit.h(test[0])
    circuit.append(controlled_gate, [test[0], *w.qubits])
    if quadrature == "imag":
        circuit.sdg(test[0])
    circuit.h(test[0])
    return circuit, test[0]


def _hadamard_expectations(w, *, shots=None, seed=None,
                           control_strategy="auto", max_dense_qubits=6):
    """Evaluate both Hadamard quadratures, retrying dense if native fails.

    Finite shots are independently *sampled from ideal statevector
    probabilities*, not executed on a quantum device.
    """
    _, _, _, Statevector = _quantum()
    if shots is not None and (
        not isinstance(shots, (int, np.integer)) or shots < 1
    ):
        raise ValueError("shots must be a positive integer or None")
    rng = np.random.default_rng(seed)

    def run(gate):
        results = []
        for quadrature in ("real", "imag"):
            circuit, test_bit = _hadamard_quadrature_circuit(
                w, gate, quadrature
            )
            bit = circuit.find_bit(test_bit).index
            probs = Statevector.from_instruction(circuit).probabilities([bit])
            if shots is None:
                results.append(float(probs[0] - probs[1]))
            else:
                count_zero = rng.binomial(int(shots), float(probs[0]))
                results.append(2*count_zero / int(shots)-1)
        return complex(*results)

    gate, chosen = _controlled_overlap_gate(
        w, strategy=control_strategy, max_dense_qubits=max_dense_qubits,
    )
    try:
        return run(gate)
    except Exception as exc:
        # A native .control() can succeed yet fail when Statevector
        # expands the custom instruction. Retry once using a dense gate.
        if control_strategy != "auto" or chosen != "native":
            raise RuntimeError(
                f"Controlled TGIFS statevector evaluation failed "
                f"({chosen}): {type(exc).__name__}: {exc}"
            ) from exc
        dense_gate, _ = _controlled_overlap_gate(
            w, strategy="dense", max_dense_qubits=max_dense_qubits,
        )
        try:
            return run(dense_gate)
        except Exception as dense_exc:
            raise RuntimeError(
                "Both native and dense TGIFS controls failed. "
                f"Native: {type(exc).__name__}: {exc}. "
                f"Dense: {type(dense_exc).__name__}: {dense_exc}"
            ) from dense_exc


def hadamard_circuit(cfg, fit, bra_center, ket_center, time, *, sigma_r,
                     sigma_R, nsteps=None, quadrature="real",
                     control_strategy="auto", max_dense_qubits=6):
    """Build the two-ancilla Gaussian-state Hadamard circuit.

    For tiny systems where Bosonic-Qiskit instructions are not controllable,
    the controlled operation is constructed from a dense simulated unitary.
    This is not scalable to large Fock cutoffs.
    """
    w, count = overlap_circuit(
        cfg, fit, bra_center, ket_center, time, sigma_r=sigma_r,
        sigma_R=sigma_R, nsteps=nsteps,
    )
    gate, _ = _controlled_overlap_gate(
        w, strategy=control_strategy, max_dense_qubits=max_dense_qubits,
    )
    circuit, control = _hadamard_quadrature_circuit(
        w, gate, quadrature
    )
    return circuit, control, count
def hadamard_matrix_element(cfg, fit, bra_center, ket_center, time, *,
                            sigma_r, sigma_R, nsteps=None, shots=None, seed=None,
                            control_strategy="auto", max_dense_qubits=6):
    """Complex Gaussian-to-Gaussian amplitude from simulated Hadamard tests.

    The small-system dense-control fallback builds an actual Hadamard-test
    circuit but has exponential classical construction cost. For large
    systems, call direct_statevector_matrix_element instead.
    """
    w, _ = overlap_circuit(
        cfg, fit, bra_center, ket_center, time, sigma_r=sigma_r,
        sigma_R=sigma_R, nsteps=nsteps,
    )
    estimate = _hadamard_expectations(
        w, shots=shots, seed=seed, control_strategy=control_strategy,
        max_dense_qubits=max_dense_qubits,
    )
    phase = np.exp(-1j*float(fit.C0)*float(time)/cfg["model"]["hbar"])
    return phase*estimate
def direct_statevector_matrix_element(cfg, fit, bra_center, ket_center, time,
                                      *, sigma_r, sigma_R, nsteps=None):
    """Reference: simulate ket circuit and overlap against bra preparation.

    Uses full TGIFS ancilla-|0> branch, without postselection normalization.
    Designed for small, verification-scale Hilbert spaces.
    """
    _, _, _, Statevector = _quantum()
    regs = _registers(cfg)
    bra = packet_circuit(cfg, regs, bra_center, sigma_r=sigma_r, sigma_R=sigma_R)
    ket = packet_circuit(cfg, regs, ket_center, sigma_r=sigma_r, sigma_R=sigma_R)
    evolution, _, _ = evolution_circuit(cfg, fit, time, nsteps=nsteps, regs=regs)
    propagated = _cv(regs)
    propagated.compose(ket, inplace=True)
    propagated.compose(evolution, inplace=True)
    bra_state = Statevector.from_instruction(bra).data
    ket_state = Statevector.from_instruction(propagated).data
    phase = np.exp(-1j*float(fit.C0)*float(time)/cfg["model"]["hbar"])
    return phase * np.vdot(bra_state, ket_state)



def _sinc_index_pair(projection, bra_index, ket_index):
    """Fetch original (unnormalized) projected-sinc Fock columns."""
    for index in (bra_index, ket_index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < projection.C.shape[1]:
            raise IndexError("DVR column indices must be integers in 0..n_selected-1")
    bra = np.asarray(projection.C[:, int(bra_index)], dtype=complex)
    ket = np.asarray(projection.C[:, int(ket_index)], dtype=complex)
    norm_bra, norm_ket = np.linalg.norm(bra), np.linalg.norm(ket)
    if min(norm_bra, norm_ket) <= 1e-10:
        raise ValueError("Projected sinc-DVR function has negligible Fock norm")
    return bra/norm_bra, ket/norm_ket, norm_bra*norm_ket


def _fock_state_prep(cfg, regs, ket):
    """Unitary state preparation on matter registers only (TGIFS ancilla |0>)."""
    from qiskit.circuit.library import StatePreparation
    ket = np.asarray(ket, dtype=complex)
    dimension = int(cfg["basis"]["NR"]) * int(cfg["basis"]["Nr"])
    if ket.shape != (dimension,) or not np.isclose(np.vdot(ket, ket), 1, atol=1e-8):
        raise ValueError("Expected a normalized two-mode Fock ket")
    circuit = _cv(regs)
    # In little-endian Qiskit ordering, R is the least-significant mode.
    # Hence the (r,R) flattened Fock coefficient vector matches the state
    # preparation qubit order [R-qubits, r-qubits].
    matter_qubits = [*regs.qR[0], *regs.qr[0]]
    circuit.append(StatePreparation(ket), matter_qubits)
    return circuit


def sinc_overlap_circuit(cfg, fit, projection, bra_index, ket_index,
                         time, *, nsteps=None):
    """Return W for normalized projected-sinc states, plus norm product."""
    bra, ket, scale = _sinc_index_pair(projection, bra_index, ket_index)
    regs = _registers(cfg)
    prep_j = _fock_state_prep(cfg, regs, ket)
    prep_i = _fock_state_prep(cfg, regs, bra)
    evolution, _, count = evolution_circuit(cfg, fit, time, nsteps=nsteps, regs=regs)
    w = _cv(regs)
    w.compose(prep_j, inplace=True)
    w.compose(evolution, inplace=True)
    w.compose(prep_i.inverse(), inplace=True)
    return w, scale, count


def sinc_direct_statevector_matrix_element(cfg, fit, projection,
                                           bra_index, ket_index, time,
                                           *, nsteps=None):
    """Fock-projected true sinc-DVR matrix element, with norm and C0 restored."""
    _, _, _, Statevector = _quantum()
    bra, ket, scale = _sinc_index_pair(projection, bra_index, ket_index)
    regs = _registers(cfg)
    bra_prep = _fock_state_prep(cfg, regs, bra)
    ket_prep = _fock_state_prep(cfg, regs, ket)
    evolution, _, _ = evolution_circuit(cfg, fit, time, nsteps=nsteps, regs=regs)
    propagated = _cv(regs)
    propagated.compose(ket_prep, inplace=True)
    propagated.compose(evolution, inplace=True)
    bra_vector = Statevector.from_instruction(bra_prep).data
    evolved_vector = Statevector.from_instruction(propagated).data
    phase = np.exp(-1j*fit.C0*float(time)/cfg["model"]["hbar"])
    return scale * phase * np.vdot(bra_vector, evolved_vector)


def sinc_hadamard_matrix_element(cfg, fit, projection, bra_index, ket_index,
                                 time, *, nsteps=None, shots=None, seed=None,
                                 control_strategy="auto", max_dense_qubits=6):
    """Hadamard estimate of unnormalized projected-sinc/Fock transition.

    HermiteDVRSelection uses the same interface (its columns have unit norm).
    The TGIFS ancilla starts/ends in |0>, separate from the test control.
    The Fourier C0 phase and any sinc projection norm factors are restored.

    strategy='auto' tries native control, then a full-unitary fallback on
    small circuits; this fallback is NOT hardware-efficient.
    """
    w, scale, _ = sinc_overlap_circuit(
        cfg, fit, projection, bra_index, ket_index, time, nsteps=nsteps,
    )
    estimate = _hadamard_expectations(
        w, shots=shots, seed=seed, control_strategy=control_strategy,
        max_dense_qubits=max_dense_qubits,
    )
    phase = np.exp(-1j*fit.C0*float(time)/cfg["model"]["hbar"])
    return scale*phase*estimate
def sinc_tgifs_kernel(cfg, fit, projection, times, *, nsteps=None,
                      method="direct", shots=None, seed=None,
                      control_strategy="auto", max_dense_qubits=6):
    """Return DVR-indexed K[t, I, J] for selected projected sinc-DVR states.

    I,J are positions in projection.grid_indices (r,R) ordering, not Fock
    indices. This is a deliberately small-system reference: a separate
    quantum circuit/statevector calculation is performed per matrix element.
    `method='hadamard'` runs two ancilla quadratures for each complex entry.
    """
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 1 or
        not np.isfinite(times).all() or np.any(times < 0)):
        raise ValueError("times must be nonempty finite nonnegative values")
    if method not in ("direct", "hadamard"):
        raise ValueError("method must be direct or hadamard")
    n = projection.C.shape[1]
    output = np.empty((len(times), n, n), dtype=complex)
    rng = np.random.default_rng(seed)
    for ti, t in enumerate(times):
        for i in range(n):
            for j in range(n):
                if method == "direct":
                    output[ti, i, j] = sinc_direct_statevector_matrix_element(
                        cfg, fit, projection, i, j, float(t), nsteps=nsteps,
                    )
                else:
                    local_seed = int(rng.integers(0, 2**32-1))
                    output[ti, i, j] = sinc_hadamard_matrix_element(
                        cfg, fit, projection, i, j, float(t),
                        nsteps=nsteps, shots=shots, seed=local_seed,
                        control_strategy=control_strategy,
                        max_dense_qubits=max_dense_qubits,
                    )
    return output


def hermite_direct_statevector_matrix_element(cfg, fit, hermite_selection,
                                              bra_index, ket_index, time,
                                              *, nsteps=None):
    """Hermite-DVR complex matrix element, obtained from the TGIFS statevector.

    `hermite_selection` is HermiteDVRBasis.from_config(cfg).select(indices).
    It contains EXACT normalized Fock representations of the selected
    Hermite DVR basis vectors, unlike projected sinc-DVR columns.
    """
    return sinc_direct_statevector_matrix_element(
        cfg, fit, hermite_selection, bra_index, ket_index, time,
        nsteps=nsteps,
    )


def hermite_hadamard_matrix_element(cfg, fit, hermite_selection,
                                   bra_index, ket_index, time, *,
                                   nsteps=None, shots=None, seed=None,
                                   control_strategy="auto", max_dense_qubits=6):
    """Complex Hermite-DVR matrix element from a two-ancilla Hadamard test.

    `shots=None` evaluates ideal statevector probabilities; finite shots
    are sampled in software and are NOT hardware measurements.
    """
    return sinc_hadamard_matrix_element(
        cfg, fit, hermite_selection, bra_index, ket_index, time,
        nsteps=nsteps, shots=shots, seed=seed,
        control_strategy=control_strategy,
        max_dense_qubits=max_dense_qubits,
    )


def hermite_tgifs_kernel(cfg, fit, hermite_selection, times, *,
                        nsteps=None, method="direct", shots=None, seed=None,
                        control_strategy="auto", max_dense_qubits=6):
    """Return (time,bra_DVR,ket_DVR) TGIFS amplitudes for selected Hermite nodes.

    Both axes correspond to `hermite_selection.grid_indices` in (r,R) order.
    The Fourier constant potential phase is included.
    """
    return sinc_tgifs_kernel(
        cfg, fit, hermite_selection, times, nsteps=nsteps,
        method=method, shots=shots, seed=seed,
        control_strategy=control_strategy,
        max_dense_qubits=max_dense_qubits,
    )
