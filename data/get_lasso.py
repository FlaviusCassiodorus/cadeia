"""Generate small raw binary arrays for examples/cli.sh."""

import argparse
from pathlib import Path

import numpy as np


def generate(output_dir: Path, precision: str = "f32") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    dtype = np.float32 if precision == "f32" else np.float64
    inputs = rng.uniform(-1.0, 1.0, size=(64, 3)).astype(dtype)
    weights = np.array([1.5, 0.0, -2.0], dtype=dtype)
    targets = 0.75 + inputs @ weights + 0.02 * np.prod(inputs, axis=1)
    targets = targets.astype(dtype).reshape(-1, 1)
    predict = np.array(
        [[0.5, -0.5, 0.25], [-1.0, 0.0, 1.0]],
        dtype=dtype,
    )
    predict_targets = (0.75 + predict @ weights + 0.02 * np.prod(predict, axis=1)).astype(dtype).reshape(-1, 1)

    inputs.tofile(output_dir / "input.bin")
    targets.tofile(output_dir / "target.bin")
    predict.tofile(output_dir / "predict.bin")
    predict_targets.tofile(output_dir / "predict_target.bin")
    print(f"Wrote lasso CLI example arrays to {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data/lasso",
        help="directory for the generated input, target, and prediction arrays",
    )
    parser.add_argument("--precision", choices=("f32", "f64"), default="f32")
    args = parser.parse_args()
    generate(args.output_dir, args.precision)


if __name__ == "__main__":
    main()
