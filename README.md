# Quantum Circuit Simulator & Compiler (Pure NumPy)

A lightweight, modular quantum computing engine built from scratch in Python and NumPy. Instead of relying on high-level Qiskit simulator abstractions, this project implements the underlying linear algebra, open-quantum-systems noise channels, and hardware topology routing directly—using Qiskit only as an external ground-truth reference to verify exactness.

---

## Why I Built This
High-level quantum SDKs make it easy to run circuits, but they hide the core engineering bottlenecks of classical quantum simulation and compilation:
1. **The Exponential Memory Wall:** Why naive Kronecker-product matrices fail past ~10 qubits and how reshaping statevectors into multi-dimensional tensors drops memory overhead from $O(2^{2n})$ to $O(2^n)$.
2. **Real Hardware Decoherence:** How ideal pure states degrade into mixed states under depolarizing errors, $T_1$/$T_2$ relaxation, and asymmetric readout noise.
3. **Connectivity Constraints:** How sparse hardware graphs force compilers to insert `SWAP` chains—and how every inserted `SWAP` directly lowers experimental fidelity.

---

## Project Structure

```text
quantum_statevector_sim/
├── circuit_ir.py          # Unitary gate library (complex128) & lightweight circuit IR
├── sim_engines.py         # KroneckerEngine O(2^2n) vs. TensorEngine O(2^n) backends
├── observables.py         # Born-rule probabilities, shot sampling, and Pauli expectations
├── noise_engine.py        # Density matrix evolution & Kraus channels (depolarizing, T1, T2)
├── topology_router.py     # Coupling maps (Line, 2D Grid) & BFS shortest-path SWAP router
├── benchmark_suite.py     # Qiskit fidelity certification & memory/runtime scaling plots
├── test_suite.py          # Automated pytest suite covering unitarity, noise, and routing
└── scaling_benchmark.png  # Generated runtime & peak RAM comparison chart