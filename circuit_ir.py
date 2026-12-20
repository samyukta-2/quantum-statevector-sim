import numpy as np

# 1. Fixed Single-Qubit Unitary Matrices (complex128 for high precision)
GATES = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "H": (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128),
    "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128),
}

# 2. Parameterized Single-Qubit Rotation Gates
def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)

def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)

def rz(theta: float) -> np.ndarray:
    return np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)]
    ], dtype=np.complex128)

def p_gate(lam: float) -> np.ndarray:
    """Phase gate P(lambda) used for Controlled-Phase (CP) in QFT."""
    return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=np.complex128)

def verify_unitarity(matrix: np.ndarray, tol: float = 1e-12) -> bool:
    """Checks U @ U_dagger == I."""
    identity = np.eye(matrix.shape[0], dtype=np.complex128)
    return np.allclose(matrix @ matrix.conj().T, identity, atol=tol)


# 3. Lightweight Quantum Circuit Intermediate Representation (IR)
class SimpleQuantumCircuit:
    def __init__(self, num_qubits: int):
        if num_qubits < 1:
            raise ValueError("Circuit must have at least 1 qubit.")
        self.num_qubits = num_qubits
        # Each entry: (gate_name: str, qubits: list[int], param: float | None)
        self.instructions = []

    def _validate_qubits(self, *qubits):
        for q in qubits:
            if not (0 <= q < self.num_qubits):
                raise IndexError(f"Qubit index {q} out of range for {self.num_qubits}-qubit circuit.")
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"Duplicate qubit indices in gate call: {qubits}")

    # Single-qubit fixed gates
    def i(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("I", [q], None))

    def x(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("X", [q], None))

    def y(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("Y", [q], None))

    def z(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("Z", [q], None))

    def h(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("H", [q], None))

    def s(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("S", [q], None))

    def t(self, q: int):
        self._validate_qubits(q)
        self.instructions.append(("T", [q], None))

    # Single-qubit parameterized gates
    def rx(self, theta: float, q: int):
        self._validate_qubits(q)
        self.instructions.append(("RX", [q], float(theta)))

    def ry(self, theta: float, q: int):
        self._validate_qubits(q)
        self.instructions.append(("RY", [q], float(theta)))

    def rz(self, theta: float, q: int):
        self._validate_qubits(q)
        self.instructions.append(("RZ", [q], float(theta)))

    # Multi-qubit gates
    def cx(self, ctrl: int, targ: int):
        self._validate_qubits(ctrl, targ)
        self.instructions.append(("CX", [ctrl, targ], None))

    def cz(self, ctrl: int, targ: int):
        self._validate_qubits(ctrl, targ)
        self.instructions.append(("CZ", [ctrl, targ], None))

    def cp(self, lam: float, ctrl: int, targ: int):
        self._validate_qubits(ctrl, targ)
        self.instructions.append(("CP", [ctrl, targ], float(lam)))

    def swap(self, q1: int, q2: int):
        self._validate_qubits(q1, q2)
        self.instructions.append(("SWAP", [q1, q2], None))

    def ccx(self, c1: int, c2: int, targ: int):
        self._validate_qubits(c1, c2, targ)
        self.instructions.append(("CCX", [c1, c2, targ], None))


if __name__ == "__main__":
    # Quick self-test
    for name, mat in GATES.items():
        assert verify_unitarity(mat), f"{name} failed unitarity check!"
    for fn in (rx, ry, rz, p_gate):
        assert verify_unitarity(fn(0.73)), f"{fn.__name__} failed unitarity check!"

    qc = SimpleQuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ccx(0, 1, 2)
    print(f"All gates unitary! Recorded {len(qc.instructions)} instructions:", qc.instructions)