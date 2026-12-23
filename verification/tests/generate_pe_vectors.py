import random
import sys
from pathlib import Path

# Add project directories to Python path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT / "software" / "reference"))

from pe_reference import ProcessingElementUnit

# Output file
OUTPUT_FILE = PROJECT_ROOT / "verification" / "vectors" / "pe_vectors.txt"

# Deterministic random seed
RANDOM_SEED = 20261223

def generate_vector(
    unit,
    rst_n,
    mac_init,
    mac_clear,
    mac_enable,
    corrected_bias,
    activation,
    weight,
    requantize_enable,
    multiplier,
    shift,
    zero_point
):
    unit.cycle(
        rst_n=rst_n,
        mac_init=mac_init,
        mac_clear=mac_clear,
        mac_enable=mac_enable,
        corrected_bias=corrected_bias,
        activation=activation,
        weight=weight,
        requantize_enable=requantize_enable,
        multiplier=multiplier,
        shift=shift,
        zero_point=zero_point
    )

    return (
        rst_n,
        mac_init,
        mac_clear,
        mac_enable,
        corrected_bias,
        activation,
        weight,
        requantize_enable,
        multiplier,
        shift,
        zero_point,
        unit.accumulator,   # Expected accumulator state
        unit.result # Expected result
    )

def generate_directed_vectors(unit):
    test_cases = [
        # 1. Reset the processing element.
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0),

        # 2. Initialize accumulator with corrected bias = 100.
        (1, 1, 0, 0, 100, 0, 0, 0, 0, 32, 0),

        # 3. Accumulate 10 * 5.
        (1, 0, 0, 1, 0, 10, 5, 0, 0, 32, 0),

        # 4. Accumulate 4 * 5.
        (1, 0, 0, 1, 0, 4, 5, 0, 0, 32, 0),

        # 5. Requantize: RNE(170 * 0.5) + 10 = 95.
        (1, 0, 0, 0, 0, 0, 0, 1, 2**31, 32, 10),

        # 6. Hold both accumulator and requantized result.
        (1, 0, 0, 0, 0, 0, 0, 0, 2**31, 32, 10),

        # 7. Clear accumulator; requantized result remains unchanged.
        (1, 0, 1, 0, 0, 0, 0, 0, 2**31, 32, 10),

        # 8. Initialize accumulator with negative bias = -100.
        (1, 1, 0, 0, -100, 0, 0, 0, 2**31, 32, 20),

        # 9. Accumulate 10 * -5.
        (1, 0, 0, 1, 0, 10, -5, 0, 2**31, 32, 20),

        # 10. Requantize: negative output clamps to zero_point = 20.
        (1, 0, 0, 0, 0, 0, 0, 1, 2**31, 32, 20),

        # 11. Initialize accumulator with bias = 1000.
        (1, 1, 0, 0, 1000, 0, 0, 0, 2**31, 32, 10),

        # 12. Requantize: 1000 * 0.5 + 10 = 510, saturates to 255.
        (1, 0, 0, 0, 0, 0, 0, 1, 2**31, 32, 10),
    ]
    vectors = []

    for (
        rst_n, mac_init, mac_clear, mac_enable, corrected_bias,
        activation, weight, requantize_enable, multiplier, shift, zero_point 
        ) in test_cases:
        vector = generate_vector(
            unit, rst_n, mac_init, mac_clear, mac_enable, corrected_bias,
        activation, weight, requantize_enable, multiplier, shift, zero_point
        )
        vectors.append(vector)

    return vectors

def generate_random_vectors(unit, count, seed):
    rng = random.Random(seed)
    vectors = []

    for _ in range(count):
        rst_n = 0 if rng.random() < 0.05 else 1
        mac_init = 1 if rng.random() < 0.10 else 0
        mac_clear = 1 if rng.random() < 0.10 else 0
        
        # Select either MAC accumulation or requantization
        x = rng.random()
        if x < 0.60:
            mac_enable = 1
            requantize_enable = 0
        elif x < 0.85:
            mac_enable = 0
            requantize_enable = 1
        else:
            mac_enable = 0
            requantize_enable = 0

        corrected_bias = rng.randint(-(2**31), 2**31 - 1)
        activation = rng.randint(0, 255)
        weight = rng.randint(-128, 127)
        multiplier = rng.randint(0, 2**32 - 1)
        shift = rng.randint(1, 62)
        zero_point = rng.randint(0, 255)

        vector = generate_vector(
            unit, rst_n, mac_init, mac_clear, mac_enable, corrected_bias,
        activation, weight, requantize_enable, multiplier, shift, zero_point
        )

        vectors.append(vector)

    return vectors


def main():

    # generate directed vectors
    unit = ProcessingElementUnit()
    test_vectors = generate_directed_vectors(unit)

    # append random generated vectors
    RANDOM_TEST_COUNT = 1000
    test_vectors.extend(generate_random_vectors(unit, RANDOM_TEST_COUNT, RANDOM_SEED))

    # Automated Control-Priority Coverage

    # Number of directed vectors already present in test_vectors.
    DIRECTED_TEST_COUNT = 12

    priority_coverage = {
        "Reset": 0,
        "Mac_init": 0,
        "Mac_clear": 0,
        "Mac_enable": 0,
        "Hold": 0,
    }

    requantizer_coverage = {
        "Reset": 0,
        "Requantize_enable": 0,
        "Hold": 0,
    }

    combination_coverage = {
        "Reset + Other controls": 0,
        "Mac_init + Mac_clear": 0,
        "Mac_init + Mac_enable": 0,
        "Mac_init + Requantize_enable": 0,
        "Mac_clear + Mac_enable": 0,
        "Mac_clear + Requantize_enable": 0,
        "Mac_init + Mac_clear + Mac_enable": 0,
    }

    # Track only the 1000 randomized vectors.
    for vector in test_vectors[DIRECTED_TEST_COUNT:]:

        (
            rst_n, mac_init, mac_clear, mac_enable,
            _, _, _, requantize_enable, *_
        ) = vector

        # Determine which operation actually gets priority.
        if not rst_n:
            priority_coverage["Reset"] += 1

            if mac_clear or mac_init or mac_enable or requantize_enable:
                combination_coverage["Reset + Other controls"] += 1
        elif mac_init:
            priority_coverage["Mac_init"] += 1
        elif mac_clear:
            priority_coverage["Mac_clear"] +=  1
        elif mac_enable:
            priority_coverage["Mac_enable"] += 1
        else:
            priority_coverage["Hold"] += 1

        # Requantizer coverage
        if not rst_n:
            requantizer_coverage["Reset"] += 1
        elif requantize_enable:
            requantizer_coverage["Requantize_enable"] += 1
        else:
            requantizer_coverage["Hold"] += 1

        # Track overlapping control signals.
        if mac_init and mac_clear:
            combination_coverage["Mac_init + Mac_clear"] += 1

        if mac_init and mac_enable:
            combination_coverage["Mac_init + Mac_enable"] += 1

        if mac_clear and mac_enable:
            combination_coverage["Mac_clear + Mac_enable"] += 1

        if mac_init and mac_clear and mac_enable:
            combination_coverage["Mac_init + Mac_clear + Mac_enable"] += 1
        
        if mac_init and requantize_enable:
            combination_coverage["Mac_init + Requantize_enable"] += 1
        
        if mac_clear and requantize_enable:
            combination_coverage["Mac_clear + Requantize_enable"] += 1

        assert not (mac_enable and requantize_enable), \
        "MAC and requantization enabled simultaneously!"


    print("\nPriority Coverage:")
    for operation, count in priority_coverage.items():
        status = "COVERED" if count > 0 else "NOT COVERED"
        print(f"{operation:15}: {count:4}  [{status}]")

    print("\nRequantizer Coverage:")
    for operation, count in requantizer_coverage.items():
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
