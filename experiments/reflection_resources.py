"""Repeat the four-input resource example with factored reflections."""

import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Operator
from qru_registerization.interface import phase_index_to_signed_code
from qru_registerization.qru import random_qru_params
from qru_registerization.structural import affine_direct_interface, affine_estimator, affine_interface

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/contracts/reflection_resources"


def main():
    axis = (.3, -.4, np.sqrt(.75))
    params = random_qru_params(2, seed=200, scale=.6)
    args = (params, 2, -.73, 1.64/3, axis)
    rows = []
    for m in (2, 3, 4, 5):
        original = affine_estimator(*args, phase_bits=m, taper="sine")
        factored = affine_estimator(*args, phase_bits=m, taper="sine",
                                    query_implementation="reflections")
        residual = float(np.max(np.abs(Operator(original).data-Operator(factored).data)))
        assert residual < 1e-10
        signed_table = [phase_index_to_signed_code(y, m, 4)[2] for y in range(2**m)]
        for construction in ("controlled_preparation", "reflections"):
            options = dict(phase_bits=m, taper="sine", query_implementation=construction)
            circuits = {
                "direct": affine_direct_interface(*args, **options)[0],
                "signed4": affine_interface(*args, magnitude_bits=4, **options)[0],
                "multiplex4": affine_direct_interface(*args, control_scores=signed_table, **options)[0],
            }
            for encoding, circuit in circuits.items():
                compiled = transpile(circuit, basis_gates=["rz", "sx", "x", "cx"],
                                     optimization_level=0, seed_transpiler=17)
                rows.append(dict(seed=200, phase_bits=m, construction=construction,
                    encoding=encoding, qubits=circuit.num_qubits,
                    structural_calls=4*2**m-2, cx=compiled.count_ops().get("cx", 0),
                    compiled_depth=compiled.depth(), estimator_entry_residual=residual))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "resources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["phase_bits"] == 5:
            print(row)


if __name__ == "__main__":
    main()
