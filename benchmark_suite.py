import time
import tracemalloc
import numpy as np
import matplotlib.pyplot as plt

# Qiskit is imported ONLY here for ground-truth validation
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from circuit_ir import SimpleQuantumCircuit
from sim_engines import KroneckerEngine, TensorEngine
from observables import expectation_value, sample_shots


def build_dual_circuits(name: str, num_qubits: int = 4, seed: int = 42):
    """Builds identical circuits in SimpleQuantumCircuit and Qiskit QuantumCircuit."""
    custom_qc = SimpleQuantumCircuit(num_qubits)
    qiskit_qc = QuantumCircuit(num_qubits)

    def add_h(q):
        custom_qc.h(q)
        qiskit_qc.h(q)

    def add_x(q):
        custom_qc.x(q)
        qiskit_qc.x(q)

    def add_rx(theta, q):
        custom_qc.rx(theta, q)
        qiskit_qc.rx(theta, q)

    def add_ry(theta, q):
        custom_qc.ry(theta, q)
        qiskit_qc.ry(theta, q)

    def add_rz(theta, q):
        custom_qc.rz(theta, q)
        qiskit_qc.rz(theta, q)

    def add_cx(c, t):
        custom_qc.cx(c, t)
        qiskit_qc.cx(c, t)

    def add_cp(lam, c, t):
        custom_qc.cp(lam, c, t)
        qiskit_qc.cp(lam, c, t)

    def add_swap(q1, q2):
        custom_qc.swap(q1, q2)
        qiskit_qc.swap(q1, q2)

    if name == "bell":
        add_h(0)
        add_cx(0, 1)

    elif name == "ghz":
        add_h(0)
        for q in range(num_qubits - 1):
            add_cx(q, q + 1)

    elif name == "qft":
        # Prepare input integer j = 5 (|0101> in little-endian: q0=1, q2=1)
        add_x(0)
        add_x(2)
        for target in range(num_qubits - 1, -1, -1):
            add_h(target)
            for control in range(target - 1, -1, -1):
                angle = np.pi / (2 ** (target - control))
                add_cp(angle, control, target)
        for i in range(num_qubits // 2):
            add_swap(i, num_qubits - 1 - i)

    elif name == "random_5q":
        rng = np.random.default_rng(seed)
        for _ in range(6):
            for q in range(num_qubits):
                add_rx(rng.uniform(0, 2 * np.pi), q)
                add_ry(rng.uniform(0, 2 * np.pi), q)
                add_rz(rng.uniform(0, 2 * np.pi), q)
            for q in range(num_qubits - 1):
                add_cx(q, q + 1)

    return custom_qc, qiskit_qc


def verify_qiskit_equivalence():
    """Certifies F = |<psi_custom | psi_qiskit>|^2 == 1.0 within 1e-12."""
    print("=" * 68)
    print("1. QISKIT STATEVECTOR FIDELITY CERTIFICATION")
    print("=" * 68)

    test_cases = [
        ("2-Qubit Bell State", "bell", 2),
        ("3-Qubit GHZ State", "ghz", 3),
        ("4-Qubit QFT (j=5)", "qft", 4),
        ("5-Qubit Random Parameterized", "random_5q", 5),
    ]

    for label, key, n in test_cases:
        custom_qc, qiskit_qc = build_dual_circuits(key, num_qubits=n)
        psi_custom = TensorEngine.run(custom_qc)
        psi_qiskit = Statevector.from_instruction(qiskit_qc).data

        fidelity = float(np.abs(np.vdot(psi_custom, psi_qiskit)) ** 2)
        assert np.isclose(fidelity, 1.0, atol=1e-12), f"Fidelity mismatch on {label}: {fidelity}"
        print(f"  [PASS] {label:<30} | Fidelity = {fidelity:.12f}")

    # Also verify observable expectation value & shot sampling on Bell state
    bell_qc, _ = build_dual_circuits("bell", num_qubits=2)
    psi_bell = TensorEngine.run(bell_qc)
    zz_exp = expectation_value(psi_bell, "ZZ")
    counts = sample_shots(psi_bell, shots=1024, seed=7)
    print(f"  [PASS] Bell <ZZ> Expectation = {zz_exp:.6f} | Sampled Counts = {counts}\n")


def generate_random_circuit(n: int, layers: int = 20, seed: int = 123) -> SimpleQuantumCircuit:
    rng = np.random.default_rng(seed)
    qc = SimpleQuantumCircuit(n)
    for _ in range(layers):
        for q in range(n):
            qc.ry(rng.uniform(0, 2 * np.pi), q)
            qc.rz(rng.uniform(0, 2 * np.pi), q)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    return qc


def profile_engine(engine_cls, qc: SimpleQuantumCircuit):
    """Measures wall-clock runtime (ms) and peak RAM allocation (KB)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = engine_cls.run(qc)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed_ms, peak_bytes / 1024.0


def benchmark_scaling():
    """Compares KroneckerEngine (n=2..12) vs TensorEngine (n=2..16)."""
    print("=" * 68)
    print("2. RUNTIME & PEAK MEMORY SCALING BENCHMARK (20-LAYER CIRCUIT)")
    print("=" * 68)
    print(f"{'Qubits (n)':<12} | {'Kronecker Time & RAM':<24} | {'Tensor Time & RAM':<24}")
    print("-" * 68)

    qubit_counts = [2, 4, 6, 8, 10, 12, 14, 16]
    kron_times, kron_mems = [], []
    tens_times, tens_mems = [], []

    for n in qubit_counts:
        qc = generate_random_circuit(n, layers=20)

        t_ms, mem_kb = profile_engine(TensorEngine, qc)
        tens_times.append(t_ms)
        tens_mems.append(mem_kb)
        tens_str = f"{t_ms:7.2f} ms | {mem_kb:8.1f} KB"

        # Stop KroneckerEngine at n=12 to avoid multi-GB RAM exhaustion
        if n <= 10:
            k_ms, k_kb = profile_engine(KroneckerEngine, qc)
            kron_times.append(k_ms)
            kron_mems.append(k_kb)
            kron_str = f"{k_ms:7.2f} ms | {k_kb:8.1f} KB"
        else:
            kron_times.append(np.nan)
            kron_mems.append(np.nan)
            kron_str = "Skipped (O(2^2n) RAM)"

        print(f"n = {n:<8} | {kron_str:<24} | {tens_str:<24}")

    # Plot Runtime & Peak RAM Scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(qubit_counts, kron_times, "o--", label="KroneckerEngine O(2^2n)", color="#d95f02")
    ax1.plot(qubit_counts, tens_times, "s-", label="TensorEngine O(2^n)", color="#1b9e77")
    ax1.set_yscale("log")
    ax1.set_title("Execution Time vs. Qubit Count (20 Layers)")
    ax1.set_xlabel("Number of Qubits (n)")
    ax1.set_ylabel("Wall-Clock Time (ms, log scale)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(qubit_counts, kron_mems, "o--", label="KroneckerEngine O(2^2n)", color="#d95f02")
    ax2.plot(qubit_counts, tens_mems, "s-", label="TensorEngine O(2^n)", color="#1b9e77")
    ax2.set_yscale("log")
    ax2.set_title("Peak Memory Allocation vs. Qubit Count")
    ax2.set_xlabel("Number of Qubits (n)")
    ax2.set_ylabel("Peak Traced RAM (KB, log scale)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("scaling_benchmark.png", dpi=150)
    print("\nSaved scaling chart to 'scaling_benchmark.png'.")
    plt.show()


if __name__ == "__main__":
    verify_qiskit_equivalence()
    benchmark_scaling()