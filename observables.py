import numpy as np
from circuit_ir import GATES, SimpleQuantumCircuit
from sim_engines import TensorEngine


def get_probabilities(psi: np.ndarray, tol: float = 1e-12) -> dict[str, float]:
    """Maps basis bitstrings to exact Born-rule probabilities |c_k|^2."""
    n = int(np.log2(len(psi)))
    probs = np.abs(psi) ** 2
    return {
        format(idx, f"0{n}b"): float(p)
        for idx, p in enumerate(probs)
        if p > tol
    }


def sample_shots(psi: np.ndarray, shots: int = 1024, seed: int | None = None) -> dict[str, int]:
    """Simulates discrete QPU measurement shots via multinomial sampling."""
    n = int(np.log2(len(psi)))
    probs = np.abs(psi) ** 2
    probs = probs / np.sum(probs)  # Guard against tiny floating-point drift

    rng = np.random.default_rng(seed)
    outcomes = rng.choice(len(psi), size=shots, p=probs)
    unique, counts = np.unique(outcomes, return_counts=True)

    return {
        format(int(idx), f"0{n}b"): int(cnt)
        for idx, cnt in zip(unique, counts)
    }


def expectation_value(psi: np.ndarray, pauli_string: str) -> float:
    """
    Computes <psi | O | psi> for a Pauli string like 'ZZ' or 'ZIX'.
    Follows Qiskit convention: rightmost character acts on qubit 0.
    """
    n = int(np.log2(len(psi)))
    if len(pauli_string) != n:
        raise ValueError(f"Pauli string '{pauli_string}' length must match {n} qubits.")

    # Because pauli_string[0] is qubit n-1 (MSB) and pauli_string[-1] is qubit 0 (LSB),
    # iterating left-to-right naturally matches np.kron(MSB, ..., LSB).
    op = np.array([[1.0 + 0j]], dtype=np.complex128)
    for char in pauli_string.upper():
        if char not in ("I", "X", "Y", "Z"):
            raise ValueError(f"Invalid Pauli operator '{char}' in '{pauli_string}'.")
        op = np.kron(op, GATES[char])

    exp_val = np.vdot(psi, op @ psi)
    return float(np.real(exp_val))


if __name__ == "__main__":
    # Test on a Bell state |Phi+> = (|00> + |11>) / sqrt(2)
    bell = SimpleQuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    psi_bell = TensorEngine.run(bell)

    print("Exact Probabilities:", get_probabilities(psi_bell))
    print("1024 Shot Counts:   ", sample_shots(psi_bell, shots=1024, seed=42))
    print("<ZZ> Expectation:   ", round(expectation_value(psi_bell, "ZZ"), 4))
    print("<XX> Expectation:   ", round(expectation_value(psi_bell, "XX"), 4))
    print("<ZI> Expectation:   ", round(expectation_value(psi_bell, "ZI"), 4))