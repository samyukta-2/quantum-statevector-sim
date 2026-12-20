import numpy as np
from circuit_ir import GATES, SimpleQuantumCircuit
from sim_engines import KroneckerEngine, TensorEngine, _get_gate_matrix, P0, P1


def verify_kraus_completeness(kraus_ops: list[np.ndarray], tol: float = 1e-12) -> bool:
    """Checks that sum_k (E_k^dagger @ E_k) == Identity."""
    dim = kraus_ops[0].shape[0]
    total = np.zeros((dim, dim), dtype=np.complex128)
    for op in kraus_ops:
        total += op.conj().T @ op
    return np.allclose(total, np.eye(dim, dtype=np.complex128), atol=tol)


def depolarizing_1q(p: float) -> list[np.ndarray]:
    """Returns [E0, E1, E2, E3] for 1-qubit depolarizing error probability p."""
    if p <= 0.0:
        return [GATES["I"]]
    e0 = np.sqrt(1 - 3 * p / 4) * GATES["I"]
    e1 = np.sqrt(p / 4) * GATES["X"]
    e2 = np.sqrt(p / 4) * GATES["Y"]
    e3 = np.sqrt(p / 4) * GATES["Z"]
    return [e0, e1, e2, e3]


def amplitude_damping(gamma: float) -> list[np.ndarray]:
    """T1 relaxation channel: |1> decays to |0> with probability gamma."""
    if gamma <= 0.0:
        return [GATES["I"]]
    e0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=np.complex128)
    e1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    return [e0, e1]


def phase_damping(lam: float) -> list[np.ndarray]:
    """T2 pure dephasing channel: off-diagonal coherence decays by sqrt(1 - lam)."""
    if lam <= 0.0:
        return [GATES["I"]]
    e0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - lam)]], dtype=np.complex128)
    e1 = np.array([[0.0, 0.0], [0.0, np.sqrt(lam)]], dtype=np.complex128)
    return [e0, e1]

def depolarizing_2q(p2: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns 16 (P_ctrl, P_targ) Kraus pairs for 2-qubit depolarizing error p2."""
    if p2 <= 0.0:
        return [(GATES["I"], GATES["I"])]

    paulis = ["I", "X", "Y", "Z"]
    pairs = []
    for a in paulis:
        for b in paulis:
            if a == "I" and b == "I":
                weight = np.sqrt(1 - 15 * p2 / 16)
                pairs.append((weight * GATES["I"], GATES["I"]))
            else:
                weight = np.sqrt(p2 / 16)
                # Put the scalar weight on only ONE matrix in the pair so we don't square it
                pairs.append((weight * GATES[a], GATES[b]))
    return pairs


class DensityMatrixEngine:
    @staticmethod
    def _apply_1q_kraus(rho: np.ndarray, kraus_ops: list[np.ndarray], q: int, n: int) -> np.ndarray:
        """Applies sum_k (E_k @ rho @ E_k^dagger) on target qubit q."""
        new_rho = np.zeros_like(rho)
        for op in kraus_ops:
            e_full = KroneckerEngine._kron_chain({q: op}, n)
            new_rho += e_full @ rho @ e_full.conj().T
        return new_rho

    @staticmethod
    def _apply_2q_kraus(rho: np.ndarray, kraus_pairs: list[tuple[np.ndarray, np.ndarray]], ctrl: int, targ: int, n: int) -> np.ndarray:
        """Applies 2-qubit Kraus pairs across arbitrary (ctrl, targ) qubits."""
        new_rho = np.zeros_like(rho)
        for op_c, op_t in kraus_pairs:
            e_full = KroneckerEngine._kron_chain({ctrl: op_c, targ: op_t}, n)
            new_rho += e_full @ rho @ e_full.conj().T
        return new_rho

    @classmethod
    def run(
        cls,
        circuit: SimpleQuantumCircuit,
        p1: float = 0.001,
        p2: float = 0.02,
        gamma_t1: float = 0.002,
        lam_t2: float = 0.003,
    ) -> np.ndarray:
        n = circuit.num_qubits
        dim = 2 ** n
        rho = np.zeros((dim, dim), dtype=np.complex128)
        rho[0, 0] = 1.0 + 0j  # Initialize |00...0><00...0|

        k_1q = depolarizing_1q(p1)
        k_t1 = amplitude_damping(gamma_t1)
        k_t2 = phase_damping(lam_t2)
        k_2q = depolarizing_2q(p2)

        for name, qubits, param in circuit.instructions:
            # 1. Ideal Unitary Evolution: rho -> U @ rho @ U^dagger
            if name in ("I", "X", "Y", "Z", "H", "S", "T", "RX", "RY", "RZ"):
                u = _get_gate_matrix(name, param)
                u_full = KroneckerEngine._kron_chain({qubits[0]: u}, n)
            elif name in ("CX", "CZ", "CP"):
                ctrl, targ = qubits
                u = _get_gate_matrix(name, param)
                u_full = (
                    KroneckerEngine._kron_chain({ctrl: P0}, n)
                    + KroneckerEngine._kron_chain({ctrl: P1, targ: u}, n)
                )
            else:
                raise ValueError(f"Gate '{name}' not yet supported in DensityMatrixEngine.")

            rho = u_full @ rho @ u_full.conj().T

            # 2. Apply Hardware Noise Channels After the Gate
            for q in qubits:
                rho = cls._apply_1q_kraus(rho, k_1q, q, n)
                rho = cls._apply_1q_kraus(rho, k_t1, q, n)
                rho = cls._apply_1q_kraus(rho, k_t2, q, n)

            if len(qubits) == 2:
                rho = cls._apply_2q_kraus(rho, k_2q, qubits[0], qubits[1], n)

        return rho


def purity(rho: np.ndarray) -> float:
    """Tr(rho^2): 1.0 for pure states, 1/2^n for maximally mixed states."""
    return float(np.real(np.trace(rho @ rho)))


def state_fidelity(rho: np.ndarray, psi_ideal: np.ndarray) -> float:
    """<psi_ideal | rho | psi_ideal>."""
    return float(np.real(np.vdot(psi_ideal, rho @ psi_ideal)))


def get_noisy_probabilities(rho: np.ndarray, p_0to1: float = 0.02, p_1to0: float = 0.05) -> np.ndarray:
    """Applies asymmetric readout confusion matrix M = M_1^{\otimes n} to diagonal probabilities."""
    n = int(np.log2(rho.shape[0]))
    p_raw = np.real(np.diag(rho))

    m1 = np.array([
        [1.0 - p_0to1, p_1to0],
        [p_0to1, 1.0 - p_1to0],
    ], dtype=np.float64)

    m_full = np.array([[1.0]], dtype=np.float64)
    for _ in range(n):
        m_full = np.kron(m_full, m1)

    return m_full @ p_raw


if __name__ == "__main__":
    # 1. Verify Kraus completeness relations
    assert verify_kraus_completeness(depolarizing_1q(0.05))
    assert verify_kraus_completeness(amplitude_damping(0.03))
    assert verify_kraus_completeness(phase_damping(0.04))
    k2_full = [np.kron(a, b) for a, b in depolarizing_2q(0.05)]
    assert verify_kraus_completeness(k2_full)
    print("[PASS] All Kraus channels satisfy sum(E_k^dagger E_k) == I\n")

    # 2. Build 3-qubit GHZ circuit & get ideal statevector
    ghz = SimpleQuantumCircuit(3)
    ghz.h(0)
    ghz.cx(0, 1)
    ghz.cx(1, 2)
    psi_ideal = TensorEngine.run(ghz)

    # 3. Sweep 2-qubit CX depolarizing error p2
    print(f"{'CX Error (p2)':<15} | {'State Purity':<14} | {'Fidelity vs Ideal':<18} | {'P(000) / P(111) w/ Readout'}")
    print("-" * 78)
    for p2 in [0.0, 0.02, 0.05, 0.10]:
        if p2 == 0.0:
            rho = DensityMatrixEngine.run(ghz, p1=0.0, p2=0.0, gamma_t1=0.0, lam_t2=0.0)
            probs = get_noisy_probabilities(rho, p_0to1=0.0, p_1to0=0.0)
        else:
            rho = DensityMatrixEngine.run(ghz, p1=p2 * 0.1, p2=p2, gamma_t1=0.002, lam_t2=0.003)
            probs = get_noisy_probabilities(rho, p_0to1=0.02, p_1to0=0.05)

        print(f"p2 = {p2:<10.2f} | {purity(rho):<14.6f} | {state_fidelity(rho, psi_ideal):<18.6f} | {probs[0]:.3f} / {probs[-1]:.3f}")