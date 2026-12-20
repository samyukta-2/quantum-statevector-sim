import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from circuit_ir import GATES, rx, ry, rz, p_gate, verify_unitarity, SimpleQuantumCircuit
from sim_engines import KroneckerEngine, TensorEngine
from observables import get_probabilities, sample_shots, expectation_value
from noise_engine import (
    verify_kraus_completeness,
    depolarizing_1q,
    depolarizing_2q,
    amplitude_damping,
    phase_damping,
    DensityMatrixEngine,
    purity,
    state_fidelity,
)
from topology_router import CouplingMap, TopologyRouter, unpermute_statevector


def test_all_gates_unitary():
    for name, mat in GATES.items():
        assert verify_unitarity(mat), f"{name} is not unitary"
    for fn in (rx, ry, rz, p_gate):
        assert verify_unitarity(fn(1.234)), f"{fn.__name__} is not unitary"


def test_engines_match_qiskit():
    custom = SimpleQuantumCircuit(3)
    qiskit_qc = QuantumCircuit(3)

    custom.h(0); qiskit_qc.h(0)
    custom.ry(0.6, 1); qiskit_qc.ry(0.6, 1)
    custom.cx(0, 2); qiskit_qc.cx(0, 2)
    custom.cp(np.pi / 3, 1, 2); qiskit_qc.cp(np.pi / 3, 1, 2)
    custom.ccx(0, 1, 2); qiskit_qc.ccx(0, 1, 2)

    sv_kron = KroneckerEngine.run(custom)
    sv_tens = TensorEngine.run(custom)
    sv_qiskit = Statevector.from_instruction(qiskit_qc).data

    assert np.allclose(sv_kron, sv_tens, atol=1e-12)
    assert np.isclose(np.abs(np.vdot(sv_tens, sv_qiskit)) ** 2, 1.0, atol=1e-12)


def test_observables_and_shots():
    bell = SimpleQuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    psi = TensorEngine.run(bell)

    probs = get_probabilities(psi)
    assert np.isclose(sum(probs.values()), 1.0)
    assert np.isclose(expectation_value(psi, "ZZ"), 1.0)
    assert np.isclose(expectation_value(psi, "XX"), 1.0)
    assert np.isclose(expectation_value(psi, "ZI"), 0.0)

    counts = sample_shots(psi, shots=1000, seed=42)
    assert sum(counts.values()) == 1000
    assert set(counts.keys()) == {"00", "11"}


def test_kraus_and_density_matrix():
    assert verify_kraus_completeness(depolarizing_1q(0.05))
    assert verify_kraus_completeness(amplitude_damping(0.04))
    assert verify_kraus_completeness(phase_damping(0.03))
    k2 = [np.kron(a, b) for a, b in depolarizing_2q(0.06)]
    assert verify_kraus_completeness(k2)

    qc = SimpleQuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    psi_ideal = TensorEngine.run(qc)

    rho_clean = DensityMatrixEngine.run(qc, p1=0.0, p2=0.0, gamma_t1=0.0, lam_t2=0.0)
    assert np.isclose(purity(rho_clean), 1.0, atol=1e-12)
    assert np.isclose(state_fidelity(rho_clean, psi_ideal), 1.0, atol=1e-12)

    rho_noisy = DensityMatrixEngine.run(qc, p1=0.01, p2=0.05, gamma_t1=0.01, lam_t2=0.01)
    assert purity(rho_noisy) < 1.0
    assert state_fidelity(rho_noisy, psi_ideal) < 1.0


def test_topology_routing_preserves_logic():
    qc = SimpleQuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 3)  # Non-adjacent on a line
    qc.cx(3, 1)

    psi_ideal = TensorEngine.run(qc)
    line = CouplingMap.from_line(4)
    routed_qc, final_v2p, swaps = TopologyRouter.route(qc, line)

    assert swaps >= 2
    for name, qubits, _ in routed_qc.instructions:
        if len(qubits) == 2:
            assert line.are_connected(qubits[0], qubits[1])

    psi_routed = TensorEngine.run(routed_qc)
    psi_unperm = unpermute_statevector(psi_routed, final_v2p)
    assert np.isclose(np.abs(np.vdot(psi_ideal, psi_unperm)) ** 2, 1.0, atol=1e-12)