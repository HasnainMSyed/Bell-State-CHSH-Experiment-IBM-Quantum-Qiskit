import math

from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_ibm_runtime import QiskitRuntimeService, Session, SamplerV2 as Sampler

def bell_state_circuit():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def measure_in_basis(qc, theta0, theta1):
    """
    Measure qubit 0 in basis defined by angle theta0 in X-Z plane,
    and qubit 1 with theta1.
    We implement this by rotating the measurement basis then measuring Z.
    """
    c = qc.copy()
    c.ry(-theta0, 0)
    c.ry(-theta1, 1)

    c.measure(0, 0)
    c.measure(1, 1)
    return c

def expectation_from_counts(counts):
    """
    For bits b0 b1, define outcome as (+1) if equal, (-1) if different.
    E = P(00)+P(11) - P(01)-P(10)
    """
    total = sum(counts.values())
    p00 = counts.get("00", 0) / total
    p01 = counts.get("01", 0) / total
    p10 = counts.get("10", 0) / total
    p11 = counts.get("11", 0) / total
    return (p00 + p11) - (p01 + p10)

def main(shots=4000):
    # 1) authenticate (set token once; after that, you can omit token)
    # QiskitRuntimeService.save_account(channel="ibm_quantum", token="YOUR_TOKEN", overwrite=True)
    service = QiskitRuntimeService(channel="ibm_quantum")

    # 2) pick a backend (simplest: least busy real device)
    backend = service.least_busy(simulator=False, operational=True)

    a  = 0.0
    ap = math.pi / 2
    b  = math.pi / 4
    bp = -math.pi / 4

    base = bell_state_circuit()
    circuits = [
        measure_in_basis(base, a,  b),
        measure_in_basis(base, a,  bp),
        measure_in_basis(base, ap, b),
        measure_in_basis(base, ap, bp),
    ]
    signs = [+1, +1, +1, -1]
    names = ["E(a,b)", "E(a,b')", "E(a',b)", "E(a',b')"]

    # 3) transpile for the backend
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    circuits_t = [pm.run(c) for c in circuits]

    # 4) run using a Runtime Session + Sampler
    with Session(service=service, backend=backend) as session:
        sampler = Sampler(mode=session)
        job = sampler.run(circuits_t, shots=shots//4)
        result = job.result()

    # SamplerV2 returns bitstrings; easiest is to convert to counts via quasi_dists
    # We'll reconstruct approximate counts from the quasi distribution.
    S = 0.0
    for i, name in enumerate(names):
        qd = result.quasi_dists[i]  # dict of int->prob
        # convert int keys to 2-bit strings
        counts = {}
        for k, prob in qd.items():
            bitstr = format(k, "02b")
            counts[bitstr] = prob  # store prob directly
        # expectation using probabilities
        E = (counts.get("00", 0) + counts.get("11", 0)) - (counts.get("01", 0) + counts.get("10", 0))
        S += signs[i] * E
        print(f"{name}: {E:.4f}")

    print(f"\nBackend: {backend.name}")
    print(f"CHSH S (hardware) ≈ {S:.4f}")
    print("Classical limit: S <= 2")

if __name__ == "__main__":
    main()
