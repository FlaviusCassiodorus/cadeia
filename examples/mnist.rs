use cadeia::engine::{Data, Engine, FitCfg};
use cadeia::factory::MlpCfg;
use cadeia::matrix::{MatrixOwned, MatrixViewRead, MatrixViewWrite};
use cadeia::raw::read_f32;

use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::HashMap;
use std::env;
use std::error::Error;
use std::io::{self, Write};
use std::time::Instant;
const IMAGE_PATH: &str = "data/data/mnist/X_train.bin";
const LABEL_PATH: &str = "data/data/mnist/y_train.bin";
const TEST_IMAGE_PATH: &str = "data/data/mnist/X_test.bin";
const TEST_LABEL_PATH: &str = "data/data/mnist/y_test.bin";

fn label_at(values: &[f32]) -> usize {
    (0..values.len())
        .max_by(|&a, &b| values[a].total_cmp(&values[b]))
        .unwrap()
}

fn argmax_row(values: &impl MatrixViewRead<K = f32>, row: usize) -> usize {
    (0..values.layout().cols())
        .max_by(|&lhs, &rhs| values.at(row, lhs).total_cmp(&values.at(row, rhs)))
        .unwrap()
}

fn softmax_probability(values: &impl MatrixViewRead<K = f32>, row: usize, class: usize) -> f32 {
    let max_logit = (0..values.layout().cols())
        .map(|col| values.at(row, col))
        .fold(f32::NEG_INFINITY, f32::max);
    let exp_sum: f32 = (0..values.layout().cols())
        .map(|col| (values.at(row, col) - max_logit).exp())
        .sum();
    (values.at(row, class) - max_logit).exp() / exp_sum
}

fn shade(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn render(image: &[f32]) {
    for row in 0..14 {
        for col in 0..28 {
            let top = shade(image[(row * 2) * 28 + col]);
            let bottom = if row * 2 + 1 < 28 {
                shade(image[(row * 2 + 1) * 28 + col])
            } else {
                0
            };
            print!("\x1b[38;2;{top};{top};{top}m\x1b[48;2;{bottom};{bottom};{bottom}m▀");
        }
        println!("\x1b[0m");
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    const BATCH_SIZE: u32 = 60;
    const DEFAULT_SAMPLE: usize = 60000;
    const N_INPUT: usize = 28 * 28;
    const N_OUTPUT: usize = 10;
    const FULL_TRAIN_COUNT: usize = 60_000;
    const FULL_TEST_COUNT: usize = 10_000;
    const N_EPOCHS: u32 = 10;
    let hidden_layers = vec![50, 50];

    let count = match env::args().nth(1) {
        Some(value) => {
            let parsed: usize = value
                .parse()
                .map_err(|_| "sample count must be a positive integer")?;
            if parsed < BATCH_SIZE as usize {
                return Err(
                    format!("sample count must be at least the batch size {BATCH_SIZE}").into(),
                );
            }
            parsed
        }
        None => DEFAULT_SAMPLE,
    };
    let images = read_f32(IMAGE_PATH, N_INPUT, Some(count))?;
    let labels = read_f32(LABEL_PATH, N_OUTPUT, Some(count))?;
    if images.rows != labels.rows {
        return Err("image and label datasets have different lengths".into());
    }
    if count > images.rows {
        return Err(format!(
            "requested {count} samples, but the training data contains only {}",
            images.rows
        )
        .into());
    }
    println!("Loaded {count} MNIST samples.");
    render(&images.values[..N_INPUT]);
    println!("Label: {}", label_at(&labels.values[..N_OUTPUT]));

    let model = MlpCfg {
        n_inputs: N_INPUT,
        n_output: N_OUTPUT,
        hidden_layers,
    }
    .build();
    let mut engine = Engine::new(model.graph, model.prediction, model.cost, 1);
    let mut rng = StdRng::seed_from_u64(7);

    let image_matrix = MatrixOwned::from_vec(images.values, count, N_INPUT);
    let labels_matrix = MatrixOwned::from_vec(labels.values, count, N_OUTPUT);
    let mut training_inputs = HashMap::new();
    training_inputs.insert(model.input, image_matrix.as_view());
    training_inputs.insert(model.target, labels_matrix.as_view());
    let training_data = Data::new(training_inputs);
    let tic = Instant::now();
    engine.fit(
        &training_data,
        FitCfg {
            n_epochs: N_EPOCHS,
            batch_size: BATCH_SIZE,
            params_initializer: Box::new(move |params| {
                // Good heurisitc
                let nrows = params.layout().rows();
                if nrows == 1 {
                    params.fill_zero();
                } else {
                    let aux = (6.0_f32 / nrows as f32).sqrt();
                    params.fill_with(|| rng.random_range(-aux..aux));
                }
            }),
            learning_rate: 0.01,
        },
    );
    let fit_time = Instant::now() - tic;
    drop(training_data);
    drop(image_matrix);
    drop(labels_matrix);

    let test_count = FULL_TEST_COUNT * count / FULL_TRAIN_COUNT;
    let test_images = read_f32(TEST_IMAGE_PATH, N_INPUT, Some(test_count))?;
    let test_labels = read_f32(TEST_LABEL_PATH, N_OUTPUT, Some(test_count))?;
    if test_images.rows != test_labels.rows {
        return Err("test image and label datasets have different lengths".into());
    }
    if test_count > test_images.rows {
        return Err(format!(
            "requested {test_count} samples, but the test data contains only {}",
            test_images.rows
        )
        .into());
    }
    let test_image_matrix = MatrixOwned::from_vec(test_images.values, test_count, N_INPUT);
    let test_label_matrix = MatrixOwned::from_vec(test_labels.values, test_count, N_OUTPUT);
    let test_images_view = test_image_matrix.as_view();
    let test_labels_view = test_label_matrix.as_view();

    let batch_size = BATCH_SIZE as usize;
    let mut correct = 0;
    let mut sample_predictions = Vec::new();
    for start in (0..test_count).step_by(batch_size) {
        let rows = (test_count - start).min(batch_size);
        let mut batch_images = MatrixOwned::zeros(batch_size, N_INPUT);
        {
            let mut batch_view = batch_images.as_view_mut();
            for row in 0..rows {
                for col in 0..N_INPUT {
                    *batch_view.get_mut(row, col) = test_images_view.at(start + row, col);
                }
            }
        }
        let test_batch = Data::from_input(model.input, batch_images.as_view());
        let predictions = engine.predict(&test_batch).unwrap();
        for row in 0..rows {
            let predicted = argmax_row(&predictions, row);
            let actual = argmax_row(&test_labels_view, start + row);
            correct += usize::from(predicted == actual);

            let sample = start + row;
            if sample < 3 {
                let probability = softmax_probability(&predictions, row, predicted);
                sample_predictions.push((sample, predicted, probability, actual));
            }
        }
        print!(
            "\r\x1b[2Kevaluating test set: {}/{}",
            start + rows,
            test_count
        );
        io::stdout().flush()?;
    }
    println!();
    for (sample, predicted, probability, actual) in sample_predictions {
        println!(
            "Test image {sample}: predicted {predicted} (probability {probability:.4}), actual {actual}"
        );
        let image: Vec<f32> = (0..N_INPUT)
            .map(|col| test_image_matrix.as_view().at(sample, col))
            .collect();
        render(&image);
    }
    println!("Fit time {:?}", fit_time);
    println!(
        "Test accuracy: {correct}/{test_count} ({:.2}%)",
        100.0 * correct as f64 / test_count as f64
    );

    Ok(())
}
