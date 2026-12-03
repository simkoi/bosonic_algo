# Sinc-DVR and squeezed-Gaussian TGIFS matrix elements

This experimental feature lives only on the
`feature/dvr-squeezed-tgifs-matrix-elements-2026-12-02` branch.
It **does not alter** `run_tgifs`, `run_or_load_tgifs`, the existing notebooks
or the saved result format.

## What is calculated?

- True sinc-DVR grid-basis propagator:
  `<chi_i|exp(-i H_DVR t/hbar)|chi_j>`.
- Gaussian-projected DVR kernel: `Phi.conj().T @ U_DVR @ Phi`.
- Finite-Fock Gaussian reference: `<phi_i|exp(-i H_Fock t/hbar)|phi_j>`.
- Direct TGIFS overlap and two-ancilla Hadamard estimate:
  `<phi_i,0_a|U_TGIFS|phi_j,0_a>`, multiplied by
  `exp(-i C0 t/hbar)`.

The **Gaussian packet basis is not a DVR** and is generally nonorthogonal.
At zero time its kernel equals the packet overlap `S`, not the identity.
The optional symmetric-orthogonalization tool raises an error for an
ill-conditioned Gram matrix. DVR sampling normalizes each discretized
Gaussian and absorbs quadrature weights.

## Start

Open `notebooks/04_dvr_matrix_elements.ipynb`, select your local saved
`FIT_ID`, run the classical cells, inspect Gaussian overlap errors and
Fock cutoff diagnostics. The quantum cell is disabled by default.

Public APIs:
- `bosonic_algo.dvr.SincDVRHamiltonian`, `sinc_kinetic`
- `bosonic_algo.gaussian_basis.*`
- `bosonic_algo.matrix_element_reference.*`
- `bosonic_algo.tgifs_matrix_elements.direct_statevector_matrix_element`
- `bosonic_algo.tgifs_matrix_elements.hadamard_matrix_element`

`hadamard_matrix_element(..., shots=None)` calculates ideal expectation
values from statevectors. With positive `shots`, it produces a binomial
shot-based estimate; it is **not** hardware execution. For a given number
of shots, each of the two control quadratures is measured separately.

## Correctness and practical limitations

1. **Readiness:** the classical tools require NumPy/SciPy. The quantum
   submodule lazily imports Qiskit/Bosonic-Qiskit. Quantum integration
   requires a *compatible installed version* and is not covered by the
   dependency-light test environment.
2. **Squeezing:** `sigma=l*exp(-s)/sqrt(2)` and
   `alpha=(x-x0)/(sqrt(2)*l)`. State preparation is `D(alpha)S(s)|0>`.
   Check the installed Bosonic-Qiskit conventions against Fock packet
   position moments and test each requested cutoff.
3. **Ancillas:** TGIFS uses its own ancilla; the Hadamard test has an
   independent control. These routines return the *unnormalized*
   ancilla-|0> transition amplitude, not a normalized postselected
   observable. No divide-by-success-probability is performed.
4. **Phase:** existing TGIFS observables intentionally drop the Fourier
   constant `C0`. Here it is restored on complex amplitudes.
5. **Cavity:** the circuit builder mirrors the existing optional cavity
   and dipole-self-energy ordering. The independent *finite-Fock* reference
   currently supports **cavity off**. Photon-vacuum transitions and the
   reduced photon-traced channel are distinct quantities.
6. **Cost:** a controlled TGIFS circuit can be extremely large and slow.
   No full-grid all-pairs Hadamard sweep is attempted. Work first with
   selected pairs and short times.
7. **Numerical methods:** the finite-Fock reference uses the exact matrix
   exponential of a *truncated* Hamiltonian. The TGIFS algorithm uses
   Gaussian kinetic gates and Strang splitting, so differences are expected.
8. **DVR:** sinc kinetic energy assumes an evenly spaced, finite grid
   truncation. Avoid the Shin--Metiu nuclear Coulomb singularities at
   `R=+-L_SM/2`. Check grid spacing and boundary convergence.

## Tests

`pytest -q tests/test_dvr_matrix_elements.py tests/test_tgifs_matrix_elements.py`

Quantum-specific tests skip when the quantum dependencies are unavailable.
On a compatible quantum environment, verify zero-time overlap, both
Hadamard quadratures against direct statevector overlap, and nonzero-time
phase before attempting larger cutoffs. Tight finite-Fock localization
may be impossible with `Nr=16`; diagnostic mean, width, and high-Fock
edge occupation must be checked before claiming a DVR approximation.


## Primary workflow: *actual sinc-DVR functions* in the Fock basis

The Gaussian workflow above is optional and is **not the requested DVR
representation**. Use `bosonic_algo.sinc_fock` for a true sinc-DVR basis:

```python
from bosonic_algo.sinc_fock import SincFockProjection, compare_sinc_dvr_fock

# dvr = SincDVRHamiltonian(r_grid, R_grid, model)
# cfg = dynamics_config(...) with deliberately converged Fock cutoffs.
indices = [3, 4, 5]  # flattened i_r * len(R_grid) + i_R
projection = SincFockProjection.from_dvr(dvr, cfg, grid_indices=indices)
print(projection.diagnostics())
result = compare_sinc_dvr_fock(dvr, cfg, times, grid_indices=indices, fit=fit)

# Colleague-ready matrices, same DVR indices for each axis:
K_dvr = result["kernel_dvr"]
K_sinc_in_fock = result["kernel_fock_projected"]
S = result["overlap_fock"]
```

The physical cardinal function is
`chi_i(x)=sinc((x-x_i)/dx)/sqrt(dx)`. Its actual Fock coefficients are
`C[n,i]=integral dx HO_n(x)*chi_i(x)`, evaluated by stable Fourier-space
Gauss-Legendre quadrature. Product coefficients have `(r,R)` order.
Check convergence by doubling `quadrature_order` (default 384).

For selected grid points `I,J`:

- `K_dvr(t)=[exp(-iH_DVR t/hbar)]_{IJ}`; its zero-time matrix is the identity.
- `K_sinc_in_fock(t)=[C†exp(-iH_Fock t/hbar)C]_{IJ}`; its zero-time matrix is
  the *Fock capture overlap* `S=C†C`, which is generally not the identity.
- Both representations use the same **physical DVR grid-point labels**.
  A large difference at `t=0` indicates poor sinc-DVR representation in the
  chosen Fock cutoff, not a propagation error.
- The optional `kernel_fock_dual=S^-1 K_sinc_in_fock` represents coefficients
  in the nonorthogonal projected basis and is **not** equal to the true
  sinc-DVR propagator merely because its `t=0` matrix is identity.
- The optional `kernel_fock_orthonormalized` is a Löwdin orthogonalization
  of *projected* sinc states. Rank-deficient or ill-conditioned projected
  bases are rejected; never interpret normalization as recovery of missing
  high-Fock content.

**Necessary feasibility check:** the number of selected sinc-DVR functions
cannot exceed the available finite-Fock dimension if a full-rank projected
basis is required. Even below that limit, a high-dimensional projection may
lose substantial norm because the sinc functions have long tails and high
momentum content. Check `captured_norms`, overlap errors, and cutoff
convergence. The quantum algorithm cannot recover lost norm by postselection.

The direct TGIFS and Hadamard-test variants for real projected sinc states:

```python
from bosonic_algo.tgifs_matrix_elements import (
    sinc_direct_statevector_matrix_element,
    sinc_hadamard_matrix_element,
)
K_direct = sinc_direct_statevector_matrix_element(
    cfg, fit, projection, 0, 1, 0.05, nsteps=1
)
K_hadamard = sinc_hadamard_matrix_element(
    cfg, fit, projection, 0, 1, 0.05, nsteps=1, shots=None
)
```

Both restore the original Fock-projection norms and the Fourier `C0`
phase. The first and second indices address **columns of the selected
DVR-index list**, not arbitrary Fock states. The additional Hadamard qubit
is distinct from the TGIFS ancilla. These APIs are untested against a live
Bosonic-Qiskit environment and require compatible controlled-unitary support.

### Collaborator export

In `notebooks/04_dvr_matrix_elements.ipynb`, set
`SAVE_SINC_RESULTS=True` to write `results/sinc_dvr_fock_comparison.npz`.
The file contains numerical arrays only (`times`, `grid_indices`,
`grid_pairs`, `centers`, `kernel_dvr`, `kernel_fock_projected`,
`overlap_fock`, `captured_norms`). No Qiskit or Fock package is needed to
read or plot it with NumPy. The quantum comparison must be added to the
export after it is actually executed and numerically validated.

Run `pytest -q tests/test_sinc_fock.py` for the additional projection
and basis-comparison tests.
