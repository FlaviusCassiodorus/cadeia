#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# BUILD_MODE=debug
BUILD_MODE=release
CADEIA_BIN="$repo_root/target/$BUILD_MODE"
echo "Using CLI binary: $CADEIA_BIN"
export PATH="$CADEIA_BIN:$PATH"

# Generate the input data separately with data/get_lasso.py and data/get_mnist.py.
mnist_dir="data/data/mnist"
lasso_data_dir="data/data/lasso"
output_dir="data/data/cli"
mkdir -p "$output_dir"

# Just shows the help (same as cadeia --help)
echo ----------------------------------------------------------------
cadeia
echo ----------------------------------------------------------------

# Build and fit an MNIST classifier using only the first 1,000 rows.
cadeia graph mlp \
    --n-features 784 \
    --n-target 10 \
    --hidden 50,50 \
    --out "$output_dir/mnist_mlp.json"
echo ----------------------------------------------------------------

cadeia fit \
    --graph "$output_dir/mnist_mlp.json" \
    --learning-rate 0.01 \
    --epochs 10 \
    --batch 50 \
    --n-rows 1000 \
    --input "$mnist_dir/X_train.bin" \
    --target "$mnist_dir/y_train.bin" \
    --out "$output_dir/mnist_fit.json" \
    --seed 7
echo ----------------------------------------------------------------

cadeia predict \
    --model "$output_dir/mnist_fit.json" \
    --input "$mnist_dir/X_test.bin" \
    --out "$output_dir/mnist_predictions.bin"
echo ----------------------------------------------------------------

cadeia metrics \
    --prediction "$output_dir/mnist_predictions.bin" \
    --target "$mnist_dir/y_test.bin" \
    --kind classifier
echo ----------------------------------------------------------------

# Exercise scalar lasso on a small synthetic regression dataset.
cadeia graph lasso \
    --n-features 3 \
    --lambda 0.05 \
    --out "$output_dir/lasso.json"
echo ----------------------------------------------------------------

cadeia fit \
    --graph "$output_dir/lasso.json" \
    --learning-rate 0.05 \
    --epochs 10 \
    --batch 16 \
    --n-rows 32 \
    --input "$lasso_data_dir/input.bin" \
    --target "$lasso_data_dir/target.bin" \
    --out "$output_dir/lasso_fit.json" \
    --seed 7
echo ----------------------------------------------------------------

cadeia predict \
    --model "$output_dir/lasso_fit.json" \
    --input "$lasso_data_dir/predict.bin" \
    --n-rows 2 \
    --out "$output_dir/lasso_predictions.bin"
echo ----------------------------------------------------------------

cadeia metrics \
    --prediction "$output_dir/lasso_predictions.bin" \
    --target "$lasso_data_dir/predict_target.bin" \
    --kind regression
echo ----------------------------------------------------------------

printf 'path %s\n1.0,2.0,3.0\nexit\n' "$lasso_data_dir/predict.bin" |
    cadeia predict \
        --model "$output_dir/lasso_fit.json" \
        --interactive
echo ----------------------------------------------------------------
