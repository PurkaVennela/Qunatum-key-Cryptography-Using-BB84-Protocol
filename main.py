"""
BB84 QKD Simulator - Menu Interface (Option C)
Features:
 - Run BB84 with or without Eve (intercept-resend)
 - Compute sifted keys and QBER
 - Visualize sample bits and QBER vs Eve probability
 - Export results (CSV)
 - Menu-driven interactive tool for demos / viva

Compatible with: Python 3.10, qiskit (0.45.x), qiskit-aer (0.12.x), numpy, scipy, matplotlib
"""

import sys
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

# Qiskit imports (Aer simulator)
try:
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.aer import AerSimulator
except Exception as e:
    print("Error importing Qiskit/Aer. Make sure your .venv has qiskit and qiskit-aer installed.")
    print("Exception:", e)
    sys.exit(1)

# Create Aer simulator instance (local)
sim = AerSimulator()

# --- Core helper functions ---------------------------------------------------

def prepare_and_measure(a_bit: int, a_basis: int, meas_basis: int):
    """
    Prepare a single-qubit according to a_bit and a_basis (0=Z,1=X),
    measure in meas_basis (0=Z,1=X). Returns measured bit (0 or 1).
    """
    qc = QuantumCircuit(1, 1)
    # prepare
    if a_basis == 0:        # Z-basis
        if a_bit == 1:
            qc.x(0)
    else:                   # X-basis
        if a_bit == 0:
            qc.h(0)         # |+>
        else:
            qc.x(0)
            qc.h(0)         # |->
    # rotate for measurement in X basis
    if meas_basis == 1:
        qc.h(0)
    qc.measure(0, 0)
    qc = transpile(qc, sim)  # transpile for local simulator
    job = sim.run(qc, shots=1)
    res = job.result().get_counts()
    measured = int(list(res.keys())[0])
    return measured

def run_bb84(num_bits=100, eve=False, eve_prob=0.0, seed=None):
    """
    Run one BB84 experiment.
    Parameters:
      - num_bits: number of qubits to send
      - eve: whether to run intercept-resend Eve
      - eve_prob: probability that Eve intercepts each qubit (0..1)
    Returns a dict with detailed results.
    """
    if seed is not None:
        np.random.seed(seed)

    alice_bits = np.random.randint(2, size=num_bits)
    alice_bases = np.random.randint(2, size=num_bits)
    bob_bases = np.random.randint(2, size=num_bits)
    bob_results = np.zeros(num_bits, dtype=int)

    for i in range(num_bits):
        a_bit = int(alice_bits[i])
        a_basis = int(alice_bases[i])
        b_basis = int(bob_bases[i])

        if eve and (np.random.rand() < eve_prob):
            # Eve intercept-resend: picks a random basis, measures, resends measured bit
            eve_basis = np.random.randint(2)
            eve_meas = prepare_and_measure(a_bit, a_basis, eve_basis)
            # Eve resends a qubit prepared as (eve_meas, eve_basis) -> Bob measures in b_basis
            bob_meas = prepare_and_measure(eve_meas, eve_basis, b_basis)
            bob_results[i] = bob_meas
        else:
            # No Eve: direct prepare->measure
            bob_meas = prepare_and_measure(a_bit, a_basis, b_basis)
            bob_results[i] = bob_meas

    # Sifting: keep only positions where bases match
    matching_positions = [i for i in range(num_bits) if alice_bases[i] == bob_bases[i]]
    sifted_alice = [int(alice_bits[i]) for i in matching_positions]
    sifted_bob = [int(bob_results[i]) for i in matching_positions]

    # QBER: fraction of mismatches in sifted key
    if len(sifted_alice) == 0:
        qber = None
    else:
        mismatches = sum(1 for a, b in zip(sifted_alice, sifted_bob) if a != b)
        qber = mismatches / len(sifted_alice)

    return {
        'num_bits': num_bits,
        'alice_bits': alice_bits,
        'alice_bases': alice_bases,
        'bob_bases': bob_bases,
        'bob_results': bob_results,
        'matching_positions': matching_positions,
        'sifted_alice': sifted_alice,
        'sifted_bob': sifted_bob,
        'qber': qber,
        'eve': eve,
        'eve_prob': eve_prob
    }

# --- Utilities for repeated trials & visualizations -------------------------

def sweep_eve_and_compute_qber(num_bits=200, trials=20, probs=None, seed=None):
    """
    Sweep over Eve probabilities and compute average QBER for each p.
    Returns probs, mean_qbers, std_qbers.
    """
    if probs is None:
        probs = np.linspace(0.0, 1.0, 11)
    mean_qbers = []
    std_qbers = []
    rng = np.random.RandomState(seed)
    for p in probs:
        qbers = []
        for t in range(trials):
            s = rng.randint(0, 2**31 - 1)
            res = run_bb84(num_bits=num_bits, eve=True, eve_prob=p, seed=s)
            if res['qber'] is not None:
                qbers.append(res['qber'])
        if len(qbers) == 0:
            mean_qbers.append(np.nan)
            std_qbers.append(np.nan)
        else:
            mean_qbers.append(np.mean(qbers))
            std_qbers.append(np.std(qbers))
    return np.array(probs), np.array(mean_qbers), np.array(std_qbers)

def plot_sample_bits(alice_bits, bob_bits, matching_positions, title="Alice vs Bob (sample)"):
    maxplot = min(50, len(alice_bits))
    x = np.arange(maxplot)
    plt.figure(figsize=(10,3))
    plt.plot(x, alice_bits[:maxplot], marker='o', linestyle='-', label="Alice bits")
    plt.plot(x, bob_bits[:maxplot], marker='x', linestyle='--', label="Bob bits")
    # highlight matching positions
    matches = [i for i in x if i in matching_positions]
    plt.scatter(matches, [alice_bits[i] for i in matches], facecolors='none', edgecolors='green', s=100, label="Matching bases")
    plt.xlabel("Bit index")
    plt.ylabel("Bit value")
    plt.title(title)
    plt.ylim(-0.2, 1.2)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_qber_vs_eve(probs, means, stds, title="QBER vs Eve interception probability"):
    plt.figure(figsize=(7,5))
    plt.errorbar(probs, means, yerr=stds, marker='o', capsize=4)
    plt.xlabel("Eve interception probability")
    plt.ylabel("Average QBER")
    plt.title(title)
    plt.grid(True)
    plt.ylim(-0.01, 1.0)
    plt.tight_layout()
    plt.show()

# --- Export helpers ---------------------------------------------------------

def export_results_to_csv(results, filename="bb84_results.csv"):
    """
    results: dict returned from run_bb84
    This writes a CSV with (index, alice_bit, alice_basis, bob_basis, bob_measured, matched, sifted_alice, sifted_bob)
    """
    with open(filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['index','alice_bit','alice_basis','bob_basis','bob_measured','matched'])
        num_bits = results['num_bits']
        for i in range(num_bits):
            matched = (int(i in results['matching_positions']))
            writer.writerow([i, int(results['alice_bits'][i]), int(results['alice_bases'][i]),
                             int(results['bob_bases'][i]), int(results['bob_results'][i]), matched])
    print(f"Results exported to {filename}")

def export_sifted_key(results, filename="sifted_key.json"):
    data = {
        'sifted_alice': results['sifted_alice'],
        'sifted_bob': results['sifted_bob'],
        'matching_positions': results['matching_positions'],
        'qber': results['qber'],
        'num_bits': results['num_bits'],
        'eve': results['eve'],
        'eve_prob': results['eve_prob']
    }
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Sifted key & summary exported to {filename}")

# --- Menu / UI ----------------------------------------------------------------

def input_int(prompt, default=None, minval=None, maxval=None):
    while True:
        try:
            s = input(prompt).strip()
            if s == "" and default is not None:
                return default
            v = int(s)
            if minval is not None and v < minval:
                print(f"Value must be >= {minval}")
                continue
            if maxval is not None and v > maxval:
                print(f"Value must be <= {maxval}")
                continue
            return v
        except ValueError:
            print("Please enter an integer.")

def input_float(prompt, default=None, minval=0.0, maxval=1.0):
    while True:
        try:
            s = input(prompt).strip()
            if s == "" and default is not None:
                return default
            v = float(s)
            if v < minval or v > maxval:
                print(f"Value must be between {minval} and {maxval}")
                continue
            return v
        except ValueError:
            print("Please enter a number (e.g. 0.0 - 1.0).")

def input_yesno(prompt, default_yes=True):
    d = "Y/n" if default_yes else "y/N"
    while True:
        s = input(f"{prompt} ({d}): ").strip().lower()
        if s == "" and default_yes:
            return True
        if s == "" and not default_yes:
            return False
        if s in ['y','yes']:
            return True
        if s in ['n','no']:
            return False
        print("Please enter yes or no (y/n).")

def run_menu():
    last_results = None
    print("\n=== BB84 QKD SIMULATOR (Menu Mode) ===\n")
    while True:
        print("\nMenu:")
        print(" 1) Run BB84 (no Eve)")
        print(" 2) Run BB84 (Eve - intercept-resend)")
        print(" 3) Sweep Eve probability -> show avg QBER (many trials)")
        print(" 4) Visualize last run (sample bits)")
        print(" 5) Export last run (CSV or JSON)")
        print(" 6) Show last run summary")
        print(" 7) Exit")
        choice = input_int("Enter choice [1-7]: ", default=1, minval=1, maxval=7)

        if choice == 1 or choice == 2:
            num_bits = input_int("Number of qubits to send (e.g. 200): ", default=200, minval=4)
            eve = (choice == 2)
            eve_prob = 0.0
            if eve:
                eve_prob = input_float("Eve interception probability (0.0 - 1.0): ", default=0.5)
            seed_input = input("Optional random seed (press Enter to skip): ").strip()
            seed = int(seed_input) if seed_input != "" else None
            print("\nRunning BB84 ... (this may take a short while for larger num_bits)")
            res = run_bb84(num_bits=num_bits, eve=eve, eve_prob=eve_prob, seed=seed)
            last_results = res
            print("\n--- RUN SUMMARY ---")
            print(f"Num qubits sent: {res['num_bits']}")
            print(f"Eve enabled: {res['eve']} (p={res['eve_prob']})")
            print(f"Alice bits (first 32): {res['alice_bits'][:32]}")
            print(f"Alice bases (first 32): {res['alice_bases'][:32]}")
            print(f"Bob bases (first 32): {res['bob_bases'][:32]}")
            print(f"Bob measured (first 32): {res['bob_results'][:32].tolist()}")
            print(f"Matching positions (indices, first 50): {res['matching_positions'][:50]}")
            print(f"Sifted key length: {len(res['sifted_alice'])}")
            print(f"Sifted Alice key (first 64 bits): {res['sifted_alice'][:64]}")
            print(f"Sifted Bob key   (first 64 bits): {res['sifted_bob'][:64]}")
            print(f"QBER: {res['qber']}")
            # quick suggestion
            if res['qber'] is not None and res['qber'] > 0.15:
                print("Warning: QBER is high — likely eavesdropping or noise.")
            continue

        if choice == 3:
            num_bits = input_int("Number of qubits per trial (e.g. 200): ", default=200, minval=16)
            trials = input_int("Trials per Eve probability (e.g. 20): ", default=20, minval=1)
            probs = input("Eve probs as comma separated (or Enter for default 0.0,0.1..1.0): ").strip()
            if probs == "":
                probs_arr = np.linspace(0.0, 1.0, 11)
            else:
                try:
                    probs_arr = np.array([float(x.strip()) for x in probs.split(',')])
                except:
                    print("Invalid input, using default.")
                    probs_arr = np.linspace(0.0, 1.0, 11)
            print("\nSweeping Eve probabilities. This will run multiple trials - please wait ...")
            p, means, stds = sweep_eve_and_compute_qber(num_bits=num_bits, trials=trials, probs=probs_arr, seed=None)
            print("\nEve probability -> avg QBER")
            for pp, mm in zip(p, means):
                print(f"{pp:.3f} -> {mm:.4f}")
            plot_qber_vs_eve(p, means, stds)
            continue

        if choice == 4:
            if last_results is None:
                print("No previous run available. Run option 1 or 2 first.")
                continue
            plot_sample_bits(last_results['alice_bits'], last_results['bob_results'], last_results['matching_positions'])
            continue

        if choice == 5:
            if last_results is None:
                print("No previous run available to export.")
                continue
            print("Export options:")
            print(" 1) Export full per-qubit CSV (alice,bases,bob,measured,matched)")
            print(" 2) Export sifted key JSON (sifted keys + qber)")
            ex_choice = input_int("Enter choice [1-2]: ", default=1, minval=1, maxval=2)
            if ex_choice == 1:
                fname = input("CSV filename (default bb84_results.csv): ").strip() or "bb84_results.csv"
                export_results_to_csv(last_results, filename=fname)
            else:
                fname = input("JSON filename (default sifted_key.json): ").strip() or "sifted_key.json"
                export_sifted_key(last_results, filename=fname)
            continue

        if choice == 6:
            if last_results is None:
                print("No previous run available.")
                continue
            res = last_results
            print("\n=== LAST RUN SUMMARY ===")
            print(f"Num qubits: {res['num_bits']}")
            print(f"Eve enabled: {res['eve']} (p={res['eve_prob']})")
            print(f"Sifted key length: {len(res['sifted_alice'])}")
            print(f"QBER: {res['qber']}")
            print(f"Matching positions (count): {len(res['matching_positions'])}")
            print("Sifted Alice key (as string):", ''.join(str(b) for b in res['sifted_alice']))
            continue

        if choice == 7:
            print("Exiting. bye!")
            break

# --- Entry point ------------------------------------------------------------
if __name__ == "__main__":
    try:
        run_menu()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")
