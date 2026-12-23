import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from software.reference.mac_reference import MacUnit

def main():
    # Each tuple represents one clock cycle:
    # rst_n, mac_init, mac_clear, mac_enable,
    # corrected_bias, activation, weight
    test_vectors = [
        # Reset
        (0, 0, 0, 0, 0, 0, 0),

        # Initialize accumulator with corrected bias = 100
        (1, 1, 0, 0, 100, 0, 0),

        # Accumulate: 100 + (5 * 4) = 120
        (1, 0, 0, 1, 0, 5, 4),

        # Accumulate: 120 + (3 * 2) = 126
        (1, 0, 0, 1, 0, 3, 2),

        # Idle: accumulator should hold
        (1, 0, 0, 0, 0, 0, 0),

        # Clear accumulator
        (1, 0, 1, 0, 0, 0, 0),

        # Initialize with a new bias
        (1, 1, 0, 0, 50, 0, 0),

        # Reset has priority over enable
        (0, 0, 0, 1, 0, 10, 5),

        # Initialize has priority over clear and enable
        (1, 1, 1, 1, -200, 10, 5),

        # Accumulate with a negative weight
        (1, 0, 0, 1, 0, 10, -5),

        # Clear has priority over enable
        (1, 0, 1, 1, 0, 10, 4),

        # Maximum positive product
        (1, 0, 0, 1, 0, 255, 127),

        # Minimum negative product
        (1, 0, 0, 1, 0, 255, -128),
    ]

    # Randomized Test Vector Generation
    rng = random.Random(20261223)

    RANDOM_TEST_COUNT = 1000

    for _ in range(RANDOM_TEST_COUNT):

        rst_n = 0 if rng.random() < 0.01 else 1

        mac_init = 1 if rng.random() < 0.06 else 0
        mac_clear = 1 if rng.random() < 0.10 else 0
        mac_enable = 1 if rng.random() < 0.75 else 0

        corrected_bias = rng.randint(-1_000_000, 1_000_000)
        activation = rng.randint(0, 255)
        weight = rng.randint(-128, 127)

        test_vectors.append(
            (
                rst_n,
                mac_init,
                mac_clear,
                mac_enable,
                corrected_bias,
                activation,
                weight,
            )
        )

    # Automated Control-Priority Coverage

    # Number of directed vectors already present in test_vectors.
    DIRECTED_TEST_COUNT = 13

    priority_coverage = {
        "Reset": 0,
        "Initialize": 0,
        "Clear": 0,
        "Accumulate": 0,
        "Hold": 0,
    }

    combination_coverage = {
        "Init + Clear": 0,
        "Init + Enable": 0,
        "Clear + Enable": 0,
        "Init + Clear + Enable": 0,
        "Reset + Other Controls": 0,
    }

    # Track only the 1000 randomized vectors.
    for vector in test_vectors[DIRECTED_TEST_COUNT:]:

        rst_n, mac_init, mac_clear, mac_enable = vector[:4]

        # Determine which operation actually gets priority.
        if not rst_n:
            priority_coverage["Reset"] += 1

            if mac_init or mac_clear or mac_enable:
                combination_coverage["Reset + Other Controls"] += 1

        elif mac_init:
            priority_coverage["Initialize"] += 1

        elif mac_clear:
            priority_coverage["Clear"] += 1

        elif mac_enable:
            priority_coverage["Accumulate"] += 1

        else:
            priority_coverage["Hold"] += 1

        # Track overlapping control signals.
        if mac_init and mac_clear:
            combination_coverage["Init + Clear"] += 1

        if mac_init and mac_enable:
            combination_coverage["Init + Enable"] += 1

        if mac_clear and mac_enable:
            combination_coverage["Clear + Enable"] += 1

        if mac_init and mac_clear and mac_enable:
            combination_coverage["Init + Clear + Enable"] += 1

    print("\nPriority Coverage:")
    for operation, count in priority_coverage.items():
        status = "COVERED" if count > 0 else "NOT COVERED"
        print(f"{operation:15}: {count:4}  [{status}]")

    print("\nCombination Coverage:")
    for combination, count in combination_coverage.items():
        status = "COVERED" if count > 0 else "NOT COVERED"
        print(f"{combination:25}: {count:4}  [{status}]")

    assert all(count > 0 for count in priority_coverage.values()), \
        "One or more priority operations were not covered!"

    assert all(count > 0 for count in combination_coverage.values()), \
        "One or more control-signal combinations were not covered!"

    unit = MacUnit()

    output_path = (
        Path(__file__).resolve().parents[1]
        / "vectors"
        / "mac_vectors.txt"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        for index, vector in enumerate(test_vectors):
            (
                rst_n,
                mac_init,
                mac_clear,
                mac_enable,
                corrected_bias,
                activation,
                weight,
            ) = vector

            # Apply one clock cycle to the Python golden model.
            unit.cycle(
                rst_n=rst_n,
                mac_init=mac_init,
                mac_clear=mac_clear,
                mac_enable=mac_enable,
                corrected_bias=corrected_bias,
                qx=activation,
                qw=weight,
            )

            expected = unit.acc

            # Write inputs followed by the expected accumulator.
            file.write(
                f"{rst_n} {mac_init} {mac_clear} {mac_enable} "
                f"{corrected_bias} {activation} {weight} {expected}\n"
            )
            # Print directed vectors and summarize random ones.
            if index < 13:
                print(
                    f"Directed vector {index + 1}: "
                    f"Expected accumulator = {expected}"
                )

    print("\nVector generation completed.")
    print(f"Directed vectors  : 13")
    print(f"Randomized vectors: {RANDOM_TEST_COUNT}")
    print(f"Total vectors     : {len(test_vectors)}")
    print(f"Output file       : {output_path}")

    print(f"\nGenerated {len(test_vectors)} vectors.")
    print(f"Output file: {output_path}")



if __name__ == "__main__":
    main()