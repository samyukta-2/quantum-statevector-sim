from collections import deque
import numpy as np
from circuit_ir import SimpleQuantumCircuit
from sim_engines import TensorEngine
from noise_engine import DensityMatrixEngine, state_fidelity


class CouplingMap:
    def __init__(self, num_qubits: int, edges: list[tuple[int, int]]):
        self.num_qubits = num_qubits
        self.adj: dict[int, set[int]] = {q: set() for q in range(num_qubits)}
        for u, v in edges:
            self.adj[u].add(v)
            self.adj[v].add(u)

    @classmethod
    def from_line(cls, n: int) -> "CouplingMap":
        """1D Linear chain: 0 - 1 - 2 - ... - (n-1)."""
        return cls(n, [(i, i + 1) for i in range(n - 1)])

    @classmethod
    def from_grid(cls, rows: int, cols: int) -> "CouplingMap":
        """2D Grid topology."""
        edges = []
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if c + 1 < cols:
                    edges.append((idx, idx + 1))
                if r + 1 < rows:
                    edges.append((idx, idx + cols))
        return cls(rows * cols, edges)

    def are_connected(self, p1: int, p2: int) -> bool:
        return p2 in self.adj[p1]

    def shortest_path(self, start: int, goal: int) -> list[int]:
        """BFS shortest path of physical qubits from start to goal."""
        if start == goal:
            return [start]
        queue = deque([[start]])
        visited = {start}
        while queue:
            path = queue.popleft()
            node = path[-1]
            for neighbor in sorted(self.adj[node]):
                if neighbor == goal:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])
        raise ValueError(f"No path between physical qubits {start} and {goal}.")


class TopologyRouter:
    @staticmethod
    def _emit_decomposed_swap(qc: SimpleQuantumCircuit, p1: int, p2: int):
        """Decomposes SWAP(p1, p2) into 3 native CX gates so noise models count every CX."""
        qc.cx(p1, p2)
        qc.cx(p2, p1)
        qc.cx(p1, p2)

    @classmethod
    def route(
        cls,
        circuit: SimpleQuantumCircuit,
        coupling_map: CouplingMap,
        initial_layout: list[int] | None = None,
    ) -> tuple[SimpleQuantumCircuit, list[int], int]:
        """
        Routes an abstract circuit onto a hardware CouplingMap.
        Returns: (routed_circuit, final_v2p_layout, inserted_swaps)
        """
        n = circuit.num_qubits
        if n > coupling_map.num_qubits:
            raise ValueError("Circuit requires more qubits than hardware coupling map.")

        v2p = list(initial_layout) if initial_layout is not None else list(range(n))
        p2v = [0] * coupling_map.num_qubits
        for v, p in enumerate(v2p):
            p2v[p] = v

        routed_qc = SimpleQuantumCircuit(coupling_map.num_qubits)
        swaps_inserted = 0

        for name, qubits, param in circuit.instructions:
            if len(qubits) == 1:
                p_q = v2p[qubits[0]]
                routed_qc.instructions.append((name, [p_q], param))

            elif len(qubits) == 2:
                v_ctrl, v_targ = qubits
                p_ctrl, p_targ = v2p[v_ctrl], v2p[v_targ]

                if not coupling_map.are_connected(p_ctrl, p_targ):
                    path = coupling_map.shortest_path(p_ctrl, p_targ)
                    for i in range(len(path) - 2):
                        a, b = path[i], path[i + 1]
                        cls._emit_decomposed_swap(routed_qc, a, b)
                        swaps_inserted += 1

                        va, vb = p2v[a], p2v[b]
                        p2v[a], p2v[b] = vb, va
                        v2p[va], v2p[vb] = b, a

                    p_ctrl = v2p[v_ctrl]

                routed_qc.instructions.append((name, [p_ctrl, p_targ], param))

            else:
                raise NotImplementedError("Decompose 3-qubit gates before topology routing.")

        return routed_qc, v2p, swaps_inserted


def unpermute_statevector(psi_routed: np.ndarray, v2p: list[int]) -> np.ndarray:
    """Reorders routed physical qubit amplitudes back to virtual qubit order."""
    n = len(v2p)
    tensor = psi_routed.reshape((2,) * n)
    perm = [n - 1 - v2p[v] for v in range(n - 1, -1, -1)]
    return np.transpose(tensor, perm).reshape(2 ** n)


if __name__ == "__main__":
    star_ghz = SimpleQuantumCircuit(4)
    star_ghz.h(0)
    star_ghz.cx(0, 1)
    star_ghz.cx(0, 2)
    star_ghz.cx(0, 3)

    psi_ideal = TensorEngine.run(star_ghz)

    topologies = {
        "All-to-All (Unrouted)": CouplingMap(4, [(i, j) for i in range(4) for j in range(i + 1, 4)]),
        "2x2 Grid Topology": CouplingMap.from_grid(2, 2),
        "1D Linear Chain": CouplingMap.from_line(4),
    }

    print("=" * 78)
    print("HARDWARE TOPOLOGY ROUTING & NOISY FIDELITY BENCHMARK (4-QUBIT STAR GHZ)")
    print("=" * 78)
    print(f"{'Topology':<24} | {'SWAPs':<6} | {'Total CX':<9} | {'Ideal Fidelity':<15} | {'Noisy Fidelity (p2=2%)'}")
    print("-" * 78)

    for label, cmap in topologies.items():
        routed_qc, final_v2p, swaps = TopologyRouter.route(star_ghz, cmap)
        cx_count = sum(1 for name, _, _ in routed_qc.instructions if name == "CX")

        psi_routed = TensorEngine.run(routed_qc)
        psi_unpermuted = unpermute_statevector(psi_routed, final_v2p)
        ideal_fid = float(np.abs(np.vdot(psi_ideal, psi_unpermuted)) ** 2)
        assert np.isclose(ideal_fid, 1.0, atol=1e-12), f"Routing broke circuit on {label}!"

        phys_ideal_tensor = psi_ideal.reshape((2,) * 4)
        inv_perm = [0] * 4
        for v, p in enumerate(final_v2p):
            inv_perm[4 - 1 - p] = 4 - 1 - v
        psi_ideal_phys = np.transpose(phys_ideal_tensor, inv_perm).reshape(16)

        rho_noisy = DensityMatrixEngine.run(routed_qc, p1=0.002, p2=0.02, gamma_t1=0.002, lam_t2=0.003)
        noisy_fid = state_fidelity(rho_noisy, psi_ideal_phys)

        print(f"{label:<24} | {swaps:<6} | {cx_count:<9} | {ideal_fid:<15.6f} | {noisy_fid:.6f}")