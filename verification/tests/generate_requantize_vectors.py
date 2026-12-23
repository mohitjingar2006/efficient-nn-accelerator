from pathlib import Path
import sys

import random

# Add project directories to Python path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT / "software" / "reference"))
sys.path.insert(0, str(PROJECT_ROOT / "software" / "quantization"))

from requantize_reference import RequantizeUnit


# Output file
OUTPUT_FILE = PROJECT_ROOT / "verification" / "vectors" / "requantize_vectors.txt"

# Deterministic random seed
RANDOM_SEED = 20261223

def generate_vector(
    unit,
    rst_n,
    enable,
    accumulator,
    multiplier,
    shift,
    zero_point
):
    expected = unit.cycle(
        rst_n=rst_n,
        requantize_enable=enable,
        accumulator=accumulator,
        multiplier=multiplier,
        shift=shift,
        zero_point=zero_point
    )

    return (
        rst_n,
        enable,
        accumulator,
        multiplier,
        shift,
        zero_point,
        expected
    )

def generate_directed_vectors(unit):
    test_cases = [
        (0, 0, 0, 0, 1, 0),       # Reset
        (1, 1, 5, 1, 1, 10),      # RNE: 2.5 -> 2
        (1, 1, 7, 1, 1, 10),      # RNE: 3.5 -> 4
        (1, 1, 100, 200, 6, 0),  # Upper saturation
        (1, 1, -100, 1, 1, 10),  # Lower saturation
        (1, 1, 0, 100, 4, 25),   # Zero accumulator
        (1, 0, 100, 200, 6, 0),  # Hold
        (0, 1, 100, 200, 6, 0),  # Reset priority
    ]

    vectors = []

    for rst_n, enable, acc, mult, shift, zp in test_cases:
        vector = generate_vector(
            unit, rst_n, enable, acc, mult, shift, zp
        )
        vectors.append(vector)

    return vectors

def generate_random_vectors(unit, count, seed):
    rng = random.Random(seed)
    vectors = []

    for _ in range(count):
        rst_n = 0 if rng.random() < 0.05 else 1
        enable = 1 if rng.random() < 0.80 else 0

        accumulator = rng.randint(-(2**31), 2**31 - 1)
        multiplier = rng.randint(0, 2**32 - 1)
        shift = rng.randint(1, 62)
        zero_point = rng.randint(0, 255)

        vector = generate_vector(
            unit,
            rst_n,
            enable,
            accumulator,
            multiplier,
            shift,
            zero_point
        )

        vectors.append(vector)

    return vectors

def main():

    # generate directed vectors
    unit = RequantizeUnit()
    test_vectors = generate_directed_vectors(unit)

    # append random generated vectors
    RANDOM_TEST_COUNT = 1000
    test_vectors.extend(generate_random_vectors(unit, RANDOM_TEST_COUNT, RANDOM_SEED))

    # Automated Control-Priority Coverage

    # Number of directed vectors already present in test_vectors.
    DIRECTED_TEST_COUNT = 8

    priority_coverage = {
        "Reset": 0,
        "Enable": 0,
        "Hold": 0,
    }

    combination_coverage = {
        "Reset + Enable": 0,
    }

    # Track only the 1000 randomized vectors.
    for vector in test_vectors[DIRECTED_TEST_COUNT:]:

        rst_n, requantize_enable = vector[:2]

        # Determine which operation actually gets priority.
        if not rst_n:
            priority_coverage["Reset"] += 1

            if requantize_enable:
                combination_coverage["Reset + Enable"] += 1

        elif requantize_enable:
            priority_coverage["Enable"] += 1

        else:
            priority_coverage["Hold"] += 1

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

    output_path = OUTPUT_FILE

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        for vector in test_vectors:
            file.write(" ".join(str(value) for value in vector) + "\n")           

    print("\nVector generation completed.")
    print(f"Directed vectors  : {DIRECTED_TEST_COUNT}")
    print(f"Randomized vectors: {RANDOM_TEST_COUNT}")
    print(f"Total vectors     : {len(test_vectors)}")
    print(f"Output file       : {output_path}")

    print(f"\nGenerated {len(test_vectors)} vectors.")
    print(f"Output file: {output_path}")




if __name__ == "__main__":
    main()
