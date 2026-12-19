"""Build a deterministic synthetic borrower dataset for a learning demo."""
from __future__ import annotations

import csv
import random
from pathlib import Path


FIELDS = ["applicant_id", "annual_income", "debt_to_income", "credit_score", "late_payments", "loan_amount", "defaulted"]


def generate_rows(count: int = 1200) -> list[dict[str, object]]:
    rng = random.Random(91)
    rows = []
    for index in range(count):
        income = rng.randint(240_000, 2_400_000)
        dti = round(rng.uniform(0.02, 0.75), 3)
        score = rng.randint(500, 850)
        late = rng.randint(0, 6)
        loan = rng.randint(40_000, 1_000_000)
        risk = -4.5 + 4.3 * dti + 0.55 * late - 0.012 * (score - 650) + 0.0000015 * loan - 0.0000004 * income
        probability = 1 / (1 + pow(2.718281828, -risk))
        rows.append({"applicant_id": f"SYN-{index + 1:05d}", "annual_income": income,
                     "debt_to_income": dti, "credit_score": score, "late_payments": late,
                     "loan_amount": loan, "defaulted": int(rng.random() < probability)})
    return rows


def write_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_rows()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    output = Path(__file__).parent / "data" / "borrowers.csv"
    write_csv(output)
    print(f"Wrote {len(generate_rows())} synthetic records to {output}")
