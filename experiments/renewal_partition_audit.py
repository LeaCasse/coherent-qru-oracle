"""Audit Choi regret over every original six-call instance and feasible budget."""

import csv
import json
from pathlib import Path

import numpy as np

from experiments.renewal_study import compose, protocol, segments
from qru_registerization.memory_contract import partitions, select_partition, shared_bound
from qru_registerization.qru import random_qru_params

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/contracts/renewal_partition_audit"
TOLERANCE = 1e-10


def audit():
    rows = []
    for depth, seeds in [(2, range(600, 606)), (4, range(700, 703))]:
        for seed in seeds:
            params = random_qru_params(depth, seed=seed, scale=.6)
            for m in (3, 4):
                pair_cost = 4 * 2**m - 2
                for family in ("repeated", "alternating", "input_mixed"):
                    results, contracts, costs = segments(params, m, family)
                    _, gates = protocol(family)
                    ideal = results[0, 6].ideal.ravel(order="F")
                    ideal_choi = np.outer(ideal, ideal.conj())
                    generic_bound = shared_bound(contracts[j, j+1] for j in range(6))
                    scores = {}
                    for ends in partitions(6):
                        cost = sum(costs[a, b] for a, b in zip((0, *ends[:-1]), ends))
                        delta = compose(ends, results, gates) - ideal_choi
                        scores[ends] = (cost, float(np.linalg.norm(delta, ord="nuc") / 4))
                    for pairs in range(1, 7):
                        budget = pairs * pair_cost
                        feasible = [value for cost, value in scores.values() if cost <= budget]
                        if not feasible:
                            continue
                        ends, bound, cost = select_partition(6, contracts, costs, budget)
                        witness = scores[ends][1]
                        oracle_best = min(feasible)
                        assert witness <= bound + TOLERANCE
                        rows.append(dict(depth=depth, seed=seed, phase_bits=m, protocol=family,
                            budget_pairs=pairs, feasible=len(feasible), selected_calls=cost,
                            reset_episodes=len(ends)-1, ends="-".join(map(str, ends)),
                            general_shared_bound=float(generic_bound), certificate=bound, selected_choi=witness,
                            best_choi=oracle_best, regret=witness-oracle_best,
                            certificate_over_choi=bound/witness if witness > TOLERANCE else "",
                            choi_optimal=bool(witness <= oracle_best + TOLERANCE)))
    assert len(rows) == 234
    return rows


def main():
    rows = audit()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "budgets.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    groups = {"all": rows}
    groups.update({name: [r for r in rows if r["protocol"] == name]
                   for name in ("repeated", "alternating", "input_mixed")})
    groups["nontrivial"] = [r for r in rows if r["feasible"] > 1]
    for name, group in groups.items():
        ratios = [r["certificate_over_choi"] for r in group if r["certificate_over_choi"] != ""]
        summary[name] = dict(budgets=len(group), optimal=sum(r["choi_optimal"] for r in group),
            selected_saturated=sum(r["certificate"] == 2 for r in group),
            general_saturated=sum(r["general_shared_bound"] == 2 for r in group),
            mean_choi_regret=float(np.mean([r["regret"] for r in group])),
            max_choi_regret=max(r["regret"] for r in group),
            median_certificate_over_choi=float(np.median(ratios)))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
