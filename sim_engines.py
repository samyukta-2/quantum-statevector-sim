import numpy as np
from circuit_ir import GATES, rx, ry, rz, p_gate, SimpleQuantumCircuit

P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
SWAP_2Q = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1]
], dtype=np.complex128)


def _get_gate_matrix(name: str, param: float | None) -> np.ndarray:
    if name in GATES:
        return GATES[name]
    if name == "RX":
        return rx(param)
    if name == "RY":
        return ry(param)
    if name == "RZ":
        return rz(param)
    if name == "CX":
        return GATES["X"]
    if name == "CZ":
        return GATES["Z"]
    if name == "CP":
        return p_gate(param)
    if name == "CCX":
        return GATES["X"]
    raise ValueError(f"Unsupported gate: {name}")


# =====================================================================
# ENGINE 1: Naive Kronecker-Product Matrix Backend — O(2^(2n)) Memory
# =====================================================================
class KroneckerEngine:
    @staticmethod
    def _kron_chain(ops_by_qubit: dict[int, np.ndarray], n: int) -> np.ndarray:
        """Builds full 2^n x 2^n matrix in little-endian order (n-1 down to 0)."""
        full_op = np.array([[1.0 + 0j]], dtype=np.complex128)
        for q in range(n - 1, -1, -1):
            op = ops_by_qubit.get(q, GATES["I"])
            full_op = np.kron(full_op, op)
        return full_op

    @classmethod
    def run(cls, circuit: SimpleQuantumCircuit) -> np.ndarray:
        n = circuit.num_qubits
        psi = np.zeros(2 ** n, dtype=np.complex128)
        psi[0] = 1.0 + 0j  # Initialize |00...0>

        for name, qubits, param in circuit.instructions:
            if name in ("I", "X", "Y", "Z", "H", "S", "T", "RX", "RY", "RZ"):
                u = _get_gate_matrix(name, param)
                u_full = cls._kron_chain({qubits[0]: u}, n)
                psi = u_full @ psi

            elif name in ("CX", "CZ", "CP"):
                ctrl, targ = qubits
                u = _get_gate_matrix(name, param)
                term0 = cls._kron_chain({ctrl: P0}, n)
                term1 = cls._kron_chain({ctrl: P1, targ: u}, n)
                psi = (term0 + term1) @ psi

            elif name == "CCX":
                c1, c2, targ = qubits
                u = GATES["X"]
                # |00>, |01>, |10> leave target unchanged; |11> applies X
                t00 = cls._kron_chain({c1: P0, c2: P0}, n)
                t01 = cls._kron_chain({c1: P0, c2: P1}, n)
                t10 = cls._kron_chain({c1: P1, c2: P0}, n)
                t11 = cls._kron_chain({c1: P1, c2: P1, targ: u}, n)
                psi = (t00 + t01 + t10 + t11) @ psi

            elif name == "SWAP":
                q1, q2 = qubits
                # SWAP(q1, q2) = CX(q1, q2) @ CX(q2, q1) @ CX(q1, q2)
                for c, t in ((q1, q2), (q2, q1), (q1, q2)):
                    term0 = cls._kron_chain({c: P0}, n)
                    term1 = cls._kron_chain({c: P1, t: GATES["X"]}, n)
                    psi = (term0 + term1) @ psi

        return psi


# =====================================================================
# ENGINE 2: Tensor-Contraction Backend — O(2^n) Memory
# =====================================================================
class TensorEngine:
    @staticmethod
    def _apply_1q(tensor: np.ndarray, u: np.ndarray, q: int, n: int) -> np.ndarray:
        axis = n - 1 - q  # Little-endian axis mapping
        res = np.tensordot(u, tensor, axes=([1], [axis]))
        return np.moveaxis(res, 0, axis)

    @staticmethod
    def _apply_2q(tensor: np.ndarray, u_4x4: np.ndarray, q_hi: int, q_lo: int, n: int) -> np.ndarray:
        """Applies a 4x4 two-qubit matrix (where q_hi is MSB, q_lo is LSB) along two axes."""
        ax_hi = n - 1 - q_hi
        ax_lo = n - 1 - q_lo
        u_tensor = u_4x4.reshape(2, 2, 2, 2)
        res = np.tensordot(u_tensor, tensor, axes=([2, 3], [ax_hi, ax_lo]))
        return np.moveaxis(res, [0, 1], [ax_hi, ax_lo])

    @staticmethod
    def _apply_3q(tensor: np.ndarray, u_8x8: np.ndarray, q2: int, q1: int, q0: int, n: int) -> np.ndarray:
        ax2, ax1, ax0 = n - 1 - q2, n - 1 - q1, n - 1 - q0
        u_tensor = u_8x8.reshape(2, 2, 2, 2, 2, 2)
        res = np.tensordot(u_tensor, tensor, axes=([3, 4, 5], [ax2, ax1, ax0]))
        return np.moveaxis(res, [0, 1, 2], [ax2, ax1, ax0])

    @classmethod
    def run(cls, circuit: SimpleQuantumCircuit) -> np.ndarray:
        n = circuit.num_qubits
        psi = np.zeros(2 ** n, dtype=np.complex128)
        psi[0] = 1.0 + 0j
        tensor = psi.reshape((2,) * n)

        for name, qubits, param in circuit.instructions:
            if name in ("I", "X", "Y", "Z", "H", "S", "T", "RX", "RY", "RZ"):
                u = _get_gate_matrix(name, param)
                tensor = cls._apply_1q(tensor, u, qubits[0], n)

            elif name in ("CX", "CZ", "CP"):
                ctrl, targ = qubits
                u = _get_gate_matrix(name, param)
                # Build 4x4 controlled gate with ctrl as MSB and targ as LSB
                cu_4x4 = np.kron(P0, GATES["I"]) + np.kron(P1, u)
                tensor = cls._apply_2q(tensor, cu_4x4, ctrl, targ, n)

            elif name == "SWAP":
                q1, q2 = qubits
                tensor = cls._apply_2q(tensor, SWAP_2Q, q1, q2, n)

            elif name == "CCX":
                c1, c2, targ = qubits
                ccx_8x8 = np.eye(8, dtype=np.complex128)
                ccx_8x8[6:, 6:] = GATES["X"]  # Flips target when c1=1, c2=1 (indices 6, 7)
                tensor = cls._apply_3q(tensor, ccx_8x8, c1, c2, targ, n)

        return tensor.reshape(2 ** n)


if __name__ == "__main__":
    # Verify both engines agree on a 3-qubit GHZ + Toffoli test circuit
    qc = SimpleQuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ccx(0, 1, 2)

    sv_kron = KroneckerEngine.run(qc)
    sv_tens = TensorEngine.run(qc)

    assert np.allclose(sv_kron, sv_tens, atol=1e-12), "Engines disagree!"
    print("Engines match! 3-Qubit GHZ Statevector:", np.round(sv_tens, 4))