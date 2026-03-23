import math

from qiskit import QuantumCircuit # This is the main class for building quantum circuits. We will use it to create the Bell state and perform measurements.
from qiskit_aer import AerSimulator # This is a simulator called AER that can run quantum circuits. We will use it to simulate the CHSH experiment.

# --- Helpers ---

def bell_state_circuit():
    qc = QuantumCircuit(2, 2) # Create a quantum circuit with 2 qubits and 2 classical bits
    qc.h(0) # Apply a Hadamard gate to the first qubit to create superposition
    qc.cx(0, 1) # Apply a CNOT gate with the first qubit as control and the second as target to create entanglement
    return qc

def measure_in_basis(qc, theta0, theta1):
    """
    Measure qubit 0 in basis defined by angle theta0 in X-Z plane,
    and qubit 1 with theta1.
    We implement this by rotating the measurement basis then measuring Z.
    """
    c = qc.copy()

    # Rotate basis: measuring along axis cos(theta) Z + sin(theta) X
    # Implement using Ry(-theta) then measure in Z.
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
    if total == 0:
        return 0.0
    p = {k: v / total for k, v in counts.items()}
    # Qiskit returns bitstrings like '00' where leftmost is c1 (most significant)
    # With 2 classical bits, key format is 'b1b0' (little endian mapping).
    # We'll interpret accordingly:
    p00 = p.get("00", 0.0)
    p01 = p.get("01", 0.0)
    p10 = p.get("10", 0.0)
    p11 = p.get("11", 0.0)
    return (p00 + p11) - (p01 + p10)

def run_counts_simulator(qc, shots=2000, seed=123):
    sim = AerSimulator(seed_simulator=seed)
    job = sim.run(qc, shots=shots)
    result = job.result()
    return result.get_counts()

def chsh_value(shots=4000):
    """
    Standard CHSH:
      S = E(a,b) + E(a,b') + E(a',b) - E(a',b')
    Choose angles that maximize violation for Bell state:
      a = 0
      a' = pi/2
      b = pi/4
      b' = -pi/4
    """
    a  = 0.0
    ap = math.pi / 2
    b  = math.pi / 4
    bp = -math.pi / 4

    base = bell_state_circuit()

    settings = [
        ("E(a,b)",   a,  b,  +1),
        ("E(a,b')",  a,  bp, +1),
        ("E(a',b)",  ap, b,  +1),
        ("E(a',b')", ap, bp, -1),
    ]

    S = 0.0
    details = []

    for name, t0, t1, sign in settings:
        qc = measure_in_basis(base, t0, t1)
        counts = run_counts_simulator(qc, shots=shots//4)
        E = expectation_from_counts(counts)
        S += sign * E
        details.append((name, E, counts))

    return S, details

if __name__ == "__main__":
    S, details = chsh_value(shots=4000)
    print(f"CHSH S (ideal simulator) ≈ {S:.4f}")
    print("Per-setting expectations:")
    for name, E, _ in details:
        print(f"  {name}: {E:.4f}")
    print("\nInterpretation:")
    print("  Classical limit: S <= 2")
    print("  Quantum ideal max: S = 2*sqrt(2) ≈ 2.828")

    '''
    Printed Results:
    CHSH S (ideal simulator) ≈ 2.8640
    Per-setting expectations:
    E(a,b): 0.7100
    E(a,b'): 0.7100
    E(a',b): 0.7100
    E(a',b'): -0.7340

    Interpretation:
    Classical limit: S <= 2
    Quantum ideal max: S = 2*sqrt(2) ≈ 2.828

    '''