# Hermite DVR, sinc DVR, and Gaussian-state matrix-element workflows

## Recommended: exact finite-Fock Hermite DVR for path-integral kernels

**New:** `src/bosonic_algo/hermite_dvr.py` constructs the Hermite
(harmonic-oscillator) DVR by diagonalizing each **truncated Fock-space
position operator**. Its orthonormal DVR ket coefficients are the columns
of the position eigenvector matrix `U`, with the arbitrary column
sign fixed by positive vacuum overlap. The discrete nodes are the
Gauss-Hermite nodes scaled by the oscillator length and shifted by the
model's position origin. They are **nonuniform**.

This removes the difficult sinc-to-Fock projection step: for a finite
Fock cutoff, `U†U=I` to numerical precision. It does **not** eliminate
finite-Fock truncation error, quadrature error in the potential, or the
cost of generic quantum state preparation.

### Python API

```python
from bosonic_algo.hermite_dvr import (
    HermiteDVRBasis,
    HermiteDVRHamiltonian,
    compare_hermite_dvr,
    coordinate_kernel_from_dvr,
)

# cfg = dynamics_config(...); fit = load_fit(...)
basis = HermiteDVRBasis.from_config(cfg)
print(basis.r.coordinates, basis.R.coordinates)

# All indices use (r,R) tensor ordering; R is the fastest axis.
indices = [1*basis.R.size+3, 2*basis.R.size+3]
selection = basis.select(indices)
assert selection.C.shape == (basis.dimension, len(indices))

result = compare_hermite_dvr(
    cfg, times, grid_indices=indices, fit=fit,
)
K_quad = result["kernel_hermite_quadrature"]
K_fock = result["kernel_fock_transformed"]
K_coord = result["kernel_fock_coordinate"]
weights = result["quadrature_weights"]
```

`K_fock` is the classical **Fock-Hamiltonian propagator transformed
to Hermite DVR**. It is the most direct classical reference for the
existing TGIFS algorithm. `K_quad` is a distinct, typical
**quadrature-DVR approximation**, where kinetic energy is transformed
exactly but the potential is sampled at Hermite nodes and made diagonal.
For an anharmonic non-polynomial Shin--Metiu potential, these generally
have different eigenvalues and propagation results. Compare them rather
than assuming that Hermite DVR diagonal-potential propagation is an exact
basis transformation of the Fock-projected Hamiltonian.

At zero time, `K_fock(0)=K_quad(0)=I` (for distinct selected states).
For full-basis composition of normalized DVR matrices,

```
K_DVR(2*dt) = K_DVR(dt) @ K_DVR(dt)
```

The supplied **coordinate-space kernel** is related by

```
K(x_i,x_j;t) = K_DVR[i,j;t] / sqrt(w_i*w_j)
```

where `w_i` are the returned effective physical quadrature weights.
The coordinate-space composition uses `sum_k w_k K(x_i,x_k)K(x_k,x_j)`.
Only a complete DVR grid resolves the identity; do not compose
arbitrary selected subblocks as if complete. Path-integral code written
specifically for *uniform sinc* nodes must change its DVR quadrature and
kinetic representation to use nonuniform Hermite nodes.

## Hadamard-test control compatibility

Some Bosonic-Qiskit custom continuous-variable instructions can evolve
statevectors but cannot be converted using Qiskit's
`w.to_gate(...).control(1)`. The quantum Hadamard functions now support
`control_strategy="auto"` (default), `"native"`, or `"dense"`.

With `auto`, Qiskit first attempts a native controlled circuit.
If conversion fails, the implementation constructs the entire W unitary
by evolving computational-basis states and controls its dense matrix,
**only when the target circuit contains no more than
`max_dense_qubits` (default six)**. The workaround is a genuine
controlled-unitary Hadamard-test circuit, but it is exponentially expensive,
not a scalable hardware decomposition.

```python
estimated = hermite_hadamard_matrix_element(
    qcfg, fit, qsel, 0, 1, qt, nsteps=1,
    shots=None, control_strategy="auto", max_dense_qubits=6,
)
```

Use `control_strategy="native"` to see the original Qiskit exception.
For larger Hilbert spaces, the safe simulation benchmark is
`hermite_direct_statevector_matrix_element(...)`, which measures the
same target overlap without a controlled circuit. Scalable Hadamard tests
will require implementing controlled versions of the primitive bosonic
operations. Finite `shots` currently sample ideal statevector probabilities
in software, not real hardware.

---

## Hermite error decomposition: fitted potential vs basis transformation

Use `compare_hermite_potential_errors` to compare exact and fitted
Shin--Metiu potential calculations in **both** Hermite quadrature DVR and
Fock-projected Hamiltonian representations, always using the same DVR
grid-point labels:

```python
from bosonic_algo.hermite_dvr import compare_hermite_potential_errors

budget = compare_hermite_potential_errors(
    cfg, times, fit=fit, grid_indices=indices,
    verify_basis_transform=True, include_fock=True,
)
K_dvr_exact = budget["kernel_dvr_exact"]
K_dvr_fit = budget["kernel_dvr_fitted"]
K_fock_exact = budget["kernel_fock_exact"]
K_fock_fit = budget["kernel_fock_fitted"]

fit_error = budget["error_fit_dvr"]
pure_basis_error = budget["error_basis_fitted"]
potential_representation_error = budget["error_potential_representation_fitted"]
```

- The **fit error** compares exact versus Fourier-fitted potentials within
  the *same* Hamiltonian representation. Separate error arrays are returned
  for quadrature DVR and projected Fock.
- **Pure basis error** compares a DVR Hamiltonian against the **identical
  Hamiltonian transformed into Fock space**. It is near zero to numerical
  tolerance; it does not test the potential approximation.
- **Potential representation error** compares the DVR's diagonal potential
  at the Hermite nodes to the separate Gauss--Hermite-integrated Fock
  potential. It can be nonzero despite the exact unitary DVR/Fock change
  of basis. Do not mislabel this as a basis transformation error.
- TGIFS/Strang and quantum-controlled-gate errors are further distinct
  and must be evaluated against the Fock-projected reference.

The Hermite section of notebook 04 now plots these kernels. Its optional
quantum cell imports `hermite_direct_statevector_matrix_element` directly,
so it does not depend on an earlier import cell having run.

---

### Quantum Hermite matrix elements

The existing two-ancilla TGIFS implementation can reuse Hermite-DVR
state-preparation columns **without** squeezed Gaussian states and without
sinc projection norm factors:

```python
from bosonic_algo.tgifs_matrix_elements import (
    hermite_direct_statevector_matrix_element,
    hermite_hadamard_matrix_element,
    hermite_tgifs_kernel,
)

# selection = basis.select(indices)
Kij = hermite_direct_statevector_matrix_element(
    cfg, fit, selection, 0, 1, 0.05, nsteps=1
)
Kij_H = hermite_hadamard_matrix_element(
    cfg, fit, selection, 0, 1, 0.05, nsteps=1, shots=None
)
K_selected = hermite_tgifs_kernel(
    cfg, fit, selection, [0.0,0.05], nsteps=1, method="direct"
)
```

The Hermite selection's `C` is a **unitary Fock-to-DVR transformation
restricted to selected columns**. The TGIFS routine prepares each such
ket with a general unitary `StatePreparation`. This preparation may be
expensive. The TGIFS ancilla and Hadamard control qubit remain distinct,
and the Fourier constant `C0` phase is restored. Return values are
**ancilla-|0> transition amplitudes**, without postselection
renormalization. The control/decomposition route needs validation with a
compatible installed Bosonic-Qiskit and Qiskit; `shots=None` uses
statevector simulation, not quantum hardware.

### Collaborator-ready output

`notebooks/04_dvr_matrix_elements.ipynb` now starts with the Hermite
example. Set `SAVE_HERMITE_RESULTS=True` to export
`results/hermite_dvr_matrix_elements.npz`. It includes the grid
coordinates, selected row/column indices, quadrature weights, and
both orthonormal-DVR and coordinate-kernel representations, without
requiring your colleagues to use Fock or Qiskit APIs.

Run `pytest -q tests/test_hermite_dvr.py` to exercise Hermite quadrature,
cardinality, orthogonality, Hamiltonian propagation, and weighted-kernel
conventions. Quantum-specific tests are skipped when their dependencies
are missing and have not been validated in a live quantum installation.

---

## Other experiments: sinc DVR and squeezed Gaussians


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
