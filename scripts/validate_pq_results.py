
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

EXPECTED_N = {1000, 2000, 5000, 10000}
EXPECTED_M = {4, 8, 16, 32}
EXPECTED_K = {16, 64, 256}


def validate_results():
    total_rows = 0
    all_valid = True

    for expected_k in sorted(EXPECTED_K):
        csv_path = RESULTS_DIR / f"k{expected_k}" / "pq_comparison.csv"

        print(f"\nChecking K={expected_k}: {csv_path}")

        if not csv_path.exists():
            print("ERROR: CSV file not found")
            all_valid = False
            continue

        with csv_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            required_columns = {
                "N",
                "m",
                "n_centroids",
                "recall_at_k"
            }

            if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
                print("ERROR: Required columns are missing")
                all_valid = False
                continue

            rows = list(reader)

        total_rows += len(rows)

        found_combinations = set()

        for row in rows:
            try:
                n = int(row["N"])
                m = int(row["m"])
                k = int(row["n_centroids"])
                recall = float(row["recall_at_k"])

                if not 0.0 <= recall <= 1.0:
                    raise ValueError(f"Recall outside [0, 1]: {recall}")

                if k != expected_k:
                    raise ValueError(
                        f"Expected K={expected_k}, found K={k}"
                    )

                combination = (n, m)

                if combination in found_combinations:
                    raise ValueError(
                        f"Duplicate configuration: N={n}, M={m}, K={k}"
                    )

                found_combinations.add(combination)

            except (ValueError, TypeError) as error:
                print(f"ERROR: Invalid row: {row}")
                print(f"Reason: {error}")
                all_valid = False

        expected_combinations = {
            (n, m)
            for n in EXPECTED_N
            for m in EXPECTED_M
        }

        missing = expected_combinations - found_combinations
        unexpected = found_combinations - expected_combinations

        if missing:
            print(f"Missing configurations: {sorted(missing)}")
            all_valid = False

        if unexpected:
            print(f"Unexpected configurations: {sorted(unexpected)}")
            all_valid = False

        if len(rows) != 16:
            print(f"ERROR: Expected 16 rows, found {len(rows)}")
            all_valid = False

        if all_valid:
            best_row = max(rows, key=lambda row: float(row["recall_at_k"]))

            print("All configurations present.")
            print(f"Best Recall@K: {float(best_row['recall_at_k']):.4f}")
            print(
                f"N={best_row['N']}, "
                f"M={best_row['m']}, "
                f"K={best_row['n_centroids']}"
            )

    print("\n------------------------------")
    print(f"Total experiment rows checked: {total_rows}")

    if all_valid and total_rows == 48:
        print("VALIDATION PASSED")
    else:
        print("VALIDATION FAILED - Check the errors above")


if __name__ == "__main__":
    validate_results()
