use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::engine::{Data, Engine, FitCfg, SavedParameter};
use crate::factory::{LassoCfg, MlpCfg};
use crate::matrix::{MatrixOwned, MatrixViewRead, MatrixViewWrite, ScalarElement};
use crate::raw::{RawMatrix, read_f32, read_f64};

/// Build computational graphs, fit and run them.
#[derive(Debug, Parser)]
#[command(
    name = "cadeia",
    version,
    about = "Build computational graphs, fit and run them.",
    long_about = "Create a computational graph, train it on raw float data, and evaluate saved predictions. Data files contain headerless, little-endian, row-major f32 or f64 values; shape is inferred from the graph and file size.",
    after_help = "Examples:\n  cadeia graph mlp --n-features 784 --n-target 10 --hidden 50,50 --out mnist.json\n  cadeia fit --graph mnist.json --input X_train.bin --target y_train.bin --learning-rate 0.01 --epochs 10 --batch 50 --out model.json\n  cadeia predict --model model.json --input X_test.bin --out predictions.bin\n  cadeia metrics --prediction predictions.bin --target y_test.bin --kind classification"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Create a computational graph (model) supported by the factory (lasso, mlp).
    Graph {
        #[command(subcommand)]
        graph: GraphCommand,
    },
    /// Fit a model to training data.
    Fit(FitArgs),
    /// Make predictions with a fitted model.
    Predict(PredictArgs),
    /// Produce classifier/regression metrics by comparing predictions with labeled data.
    Metrics(MetricsArgs),
}

#[derive(Debug, Args)]
struct MetricsArgs {
    /// Path of predictions.
    #[arg(long)]
    prediction: String,
    /// Path of targets (labeled data).
    #[arg(long)]
    target: String,
    /// Classification or regression metrics.
    #[arg(long, value_enum)]
    kind: MetricsKind,
}

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum MetricsKind {
    #[value(alias = "c", alias = "classifier")]
    Classification,
    #[value(alias = "r", alias = "regression")]
    Regression,
}

#[derive(Debug, Subcommand)]
enum GraphCommand {
    /// Create a multilayer perceptron graph.
    Mlp {
        /// Input size (per sample).
        #[arg(long)]
        n_features: usize,
        /// Output size (per sample).
        #[arg(long)]
        n_target: usize,
        /// Comma-separated hidden-layer widths, such as 50,50. Empty for no hidden layers.
        #[arg(
            long,
            value_delimiter = ',',
            value_parser = parse_hidden_width
        )]
        hidden: Vec<usize>,
        /// Output path; prediction files also get a JSON metadata sidecar.
        #[arg(short, long)]
        out: String,
    },
    /// Create a scalar-output lasso regression graph.
    Lasso {
        /// Input size (per sample).
        #[arg(long)]
        n_features: usize,
        /// L1 penalty coefficient.
        #[arg(long, default_value_t = 0.05)]
        lambda: f64,
        /// Turn off intercept fit.
        #[arg(long, action = clap::ArgAction::SetTrue)]
        no_fit_intercept: bool,
        /// Output path; prediction files also get a JSON metadata sidecar.
        #[arg(short, long)]
        out: String,
    },
}

#[derive(Debug, Args)]
struct FitArgs {
    /// Computational graph in JSON format.
    #[arg(long)]
    graph: String,
    /// Learning rate.
    #[arg(long)]
    learning_rate: f64,
    /// Number of epochs.
    #[arg(long)]
    epochs: usize,
    /// Batch size.
    #[arg(long)]
    batch: usize,
    /// Use only the first N rows (if not set, uses all rows).
    #[arg(long)]
    n_rows: Option<usize>,
    /// Training data file (raw binary).
    #[arg(short, long)]
    input: String,
    /// Target (labeled) data file (raw binary).
    #[arg(long)]
    target: String,
    /// Output path; prediction files also get a JSON metadata sidecar.
    #[arg(short, long)]
    out: String,
    /// Seed for parameter initialization.
    #[arg(short, long, default_value_t = 7)]
    seed: u64,
    /// Float precision for data and model parameters.
    #[arg(long, value_enum, default_value_t = Precision::F32)]
    precision: Precision,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Precision {
    F32,
    F64,
}

#[derive(Debug, Deserialize, Serialize)]
struct FittedModel<K> {
    model: crate::factory::ModelFactoryResult,
    precision: Precision,
    parameters: Vec<SavedParameter<K>>,
}

#[derive(Debug, Args)]
#[command(group(
    clap::ArgGroup::new("prediction_source")
        .required(true)
        .args(["input", "interactive"])
))]
struct PredictArgs {
    /// Fitted model in JSON format.
    #[arg(long)]
    model: String,
    /// Input data file (raw binary).
    #[arg(short, long)]
    input: Option<String>,
    /// Interactive mode will read either file paths or comma-separated rows from stdin.
    /// Prints the predictions in stdout.
    #[arg(long, conflicts_with = "input")]
    interactive: bool,
    /// Use only the first N rows (if not set, uses all rows).
    #[arg(long)]
    n_rows: Option<usize>,
    /// Output path; prediction files also get a JSON metadata sidecar.
    #[arg(short, long, conflicts_with = "interactive")]
    out: Option<String>,
}

fn parse_hidden_width(value: &str) -> Result<usize, String> {
    let width = value
        .parse::<usize>()
        .map_err(|_| format!("'{value}' is not a positive integer"))?;
    if width == 0 {
        return Err("hidden layer widths must be positive integers".to_owned());
    }
    Ok(width)
}

fn validate_positive_option(name: &str, value: usize) -> Result<(), std::io::Error> {
    if value == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{name} must be greater than zero"),
        ));
    }
    Ok(())
}

fn write_graph(
    path: &str,
    model: &crate::factory::ModelFactoryResult,
) -> Result<(), Box<dyn Error>> {
    let file = File::create(Path::new(path))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, model)?;
    writer.flush()?;
    println!("Wrote graph to {path}");
    Ok(())
}

fn fit_precision<K: ScalarElement + Serialize + rand::distr::uniform::SampleUniform>(
    model: &crate::factory::ModelFactoryResult,
    input: &RawMatrix<K>,
    target: &RawMatrix<K>,
    rows: usize,
    args: &FitArgs,
) -> Result<(), Box<dyn Error>> {
    let input_matrix =
        MatrixOwned::from_vec(input.values[..rows * input.cols].to_vec(), rows, input.cols);
    let target_matrix = MatrixOwned::from_vec(
        target.values[..rows * target.cols].to_vec(),
        rows,
        target.cols,
    );
    let mut inputs = HashMap::new();
    inputs.insert(model.input, input_matrix.as_view());
    inputs.insert(model.target, target_matrix.as_view());
    let data = Data::new(inputs);

    let mut rng = StdRng::seed_from_u64(args.seed);
    let initializer = Box::new(move |params: &mut crate::matrix::MatrixViewMut<'_, K>| {
        let rows = params.layout().rows();
        if rows == 1 {
            params.fill_zero();
        } else {
            let bound = (K::from_usize(6) / K::from_usize(rows)).sqrt();
            let lower = K::zero() - bound;
            params.fill_with(|| rng.random_range(lower..bound));
        }
    });

    let mut engine = Engine::new(model.graph.clone(), model.prediction, model.cost, 1);
    engine.fit(
        &data,
        FitCfg {
            n_epochs: u32::try_from(args.epochs)?,
            batch_size: u32::try_from(args.batch)?,
            params_initializer: initializer,
            learning_rate: K::from_f64(args.learning_rate),
        },
    );
    let parameters = engine
        .saved_parameters()
        .ok_or("engine did not retain fitted parameters")?;
    let fitted = FittedModel {
        model: model.clone(),
        precision: args.precision,
        parameters,
    };
    let mut writer = BufWriter::new(File::create(&args.out)?);
    serde_json::to_writer_pretty(&mut writer, &fitted)?;
    writer.flush()?;
    println!("Wrote fitted model to {}", args.out);
    Ok(())
}

fn fit(args: FitArgs) -> Result<(), Box<dyn Error>> {
    let tic = Instant::now();
    validate_positive_option("--epochs", args.epochs)?;
    validate_positive_option("--batch", args.batch)?;
    if !args.learning_rate.is_finite() || args.learning_rate <= 0.0 {
        return Err("--learning-rate must be a finite, positive number".into());
    }
    let _ = u32::try_from(args.epochs)?;
    let _ = u32::try_from(args.batch)?;

    let model: crate::factory::ModelFactoryResult =
        serde_json::from_reader(File::open(&args.graph)?)?;
    let expected_features = model.graph.shape_of(model.input).rows_cols(1).1;
    let expected_targets = model.graph.shape_of(model.target).rows_cols(1).1;
    match args.precision {
        Precision::F32 => {
            let input = read_f32(&args.input, expected_features, args.n_rows)?;
            let target = read_f32(&args.target, expected_targets, args.n_rows)?;
            let rows = selected_rows(input.rows, target.rows, &args)?;
            fit_precision::<f32>(&model, &input, &target, rows, &args)?;
        }
        Precision::F64 => {
            let input = read_f64(&args.input, expected_features, args.n_rows)?;
            let target = read_f64(&args.target, expected_targets, args.n_rows)?;
            let rows = selected_rows(input.rows, target.rows, &args)?;
            fit_precision::<f64>(&model, &input, &target, rows, &args)?;
        }
    }
    println!("Fit time {:?}", tic.elapsed());
    Ok(())
}

#[derive(Deserialize, Serialize)]
struct PredictionMetadata {
    format_version: u32,
    precision: Precision,
    rows: usize,
    output_width: usize,
}

#[derive(Debug, PartialEq)]
enum MetricValues {
    Classification {
        accuracy: f64,
        cross_entropy: f64,
    },
    Regression {
        mae: f64,
        rmse: f64,
        r2: Option<f64>,
    },
}

fn calculate_metrics<K: ScalarElement>(
    predictions: RawMatrix<K>,
    targets: RawMatrix<K>,
    kind: MetricsKind,
) -> Result<MetricValues, Box<dyn Error>> {
    let pred = predictions
        .values
        .iter()
        .map(|x| x.to_f64())
        .collect::<Vec<_>>();
    let target = targets
        .values
        .iter()
        .map(|x| x.to_f64())
        .collect::<Vec<_>>();
    if pred.iter().chain(&target).any(|x| !x.is_finite()) {
        return Err("prediction and target values must be finite".into());
    }
    let rows = predictions.rows;
    let width = predictions.cols;
    match kind {
        MetricsKind::Classification => {
            let mut correct = 0usize;
            let mut cross_entropy = 0.0;
            for row in 0..rows {
                let start = row * width;
                let end = start + width;
                let logits = &pred[start..end];
                let truth = &target[start..end];
                if truth.iter().any(|&value| !(0.0..=1.0).contains(&value))
                    || (truth.iter().sum::<f64>() - 1.0).abs() > 1e-5
                {
                    return Err(format!(
                        "target row {} must contain a probability distribution",
                        row + 1
                    )
                    .into());
                }
                let predicted_class = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let target_class = truth
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                correct += usize::from(predicted_class == target_class);
                let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let log_sum_exp = max_logit
                    + logits
                        .iter()
                        .map(|value| (value - max_logit).exp())
                        .sum::<f64>()
                        .ln();
                cross_entropy += truth
                    .iter()
                    .zip(logits)
                    .map(|(prob, logit)| prob * (log_sum_exp - logit))
                    .sum::<f64>();
            }
            Ok(MetricValues::Classification {
                accuracy: correct as f64 / rows as f64,
                cross_entropy: cross_entropy / rows as f64,
            })
        }
        MetricsKind::Regression => {
            let count = target.len() as f64;
            let mae = pred
                .iter()
                .zip(&target)
                .map(|(p, t)| (p - t).abs())
                .sum::<f64>()
                / count;
            let mse = pred
                .iter()
                .zip(&target)
                .map(|(p, t)| (p - t).powi(2))
                .sum::<f64>()
                / count;
            let mean = target.iter().sum::<f64>() / count;
            let total = target.iter().map(|t| (t - mean).powi(2)).sum::<f64>();
            let r2 = if total == 0.0 {
                None
            } else {
                let residual = pred
                    .iter()
                    .zip(&target)
                    .map(|(p, t)| (p - t).powi(2))
                    .sum::<f64>();
                Some(1.0 - residual / total)
            };
            Ok(MetricValues::Regression {
                mae,
                rmse: mse.sqrt(),
                r2,
            })
        }
    }
}

fn metrics_precision<K: ScalarElement>(
    predictions: RawMatrix<K>,
    targets: RawMatrix<K>,
    kind: MetricsKind,
) -> Result<(), Box<dyn Error>> {
    match calculate_metrics(predictions, targets, kind)? {
        MetricValues::Classification {
            accuracy,
            cross_entropy,
        } => {
            println!("Accuracy: {accuracy:.6}");
            println!("Cross-entropy: {cross_entropy:.6}");
        }
        MetricValues::Regression { mae, rmse, r2 } => {
            println!("MAE: {mae:.6}");
            println!("RMSE: {rmse:.6}");
            match r2 {
                Some(value) => println!("R²: {value:.6}"),
                None => println!("R²: undefined"),
            }
        }
    }
    Ok(())
}

fn metrics(args: MetricsArgs) -> Result<(), Box<dyn Error>> {
    let metadata: PredictionMetadata =
        serde_json::from_reader(File::open(format!("{}.json", args.prediction))?)?;
    if metadata.format_version != 1 {
        return Err(format!(
            "unsupported prediction metadata version {}",
            metadata.format_version
        )
        .into());
    }
    validate_positive_option("sidecar rows", metadata.rows)?;
    validate_positive_option("sidecar output width", metadata.output_width)?;
    match metadata.precision {
        Precision::F32 => {
            let prediction = read_f32(&args.prediction, metadata.output_width, None)?;
            let target = read_f32(&args.target, metadata.output_width, None)?;
            validate_metric_dimensions(
                &metadata,
                prediction.rows,
                prediction.cols,
                target.rows,
                target.cols,
            )?;
            metrics_precision(prediction, target, args.kind)?;
        }
        Precision::F64 => {
            let prediction = read_f64(&args.prediction, metadata.output_width, None)?;
            let target = read_f64(&args.target, metadata.output_width, None)?;
            validate_metric_dimensions(
                &metadata,
                prediction.rows,
                prediction.cols,
                target.rows,
                target.cols,
            )?;
            metrics_precision(prediction, target, args.kind)?;
        }
    }
    Ok(())
}

fn validate_metric_dimensions(
    metadata: &PredictionMetadata,
    prediction_rows: usize,
    prediction_width: usize,
    target_rows: usize,
    target_width: usize,
) -> Result<(), Box<dyn Error>> {
    if prediction_rows != metadata.rows || target_rows != metadata.rows {
        return Err(format!("prediction and target files must contain {} rows (found {prediction_rows} and {target_rows})", metadata.rows).into());
    }
    if prediction_width != metadata.output_width || target_width != metadata.output_width {
        return Err(format!(
            "prediction and target files must have width {}",
            metadata.output_width
        )
        .into());
    }
    Ok(())
}

fn predict_precision<K: ScalarElement>(
    model: &crate::factory::ModelFactoryResult,
    parameters: &[SavedParameter<K>],
    input: &RawMatrix<K>,
    rows: usize,
) -> Result<MatrixOwned<K>, Box<dyn Error>> {
    let input_matrix =
        MatrixOwned::from_vec(input.values[..rows * input.cols].to_vec(), rows, input.cols);
    let data = Data::from_input(model.input, input_matrix.as_view());
    let mut engine = Engine::new(model.graph.clone(), model.prediction, model.cost, 0);
    engine
        .restore_parameters(parameters, rows)
        .map_err(io::Error::other)?;
    let prediction = engine
        .predict(&data)
        .ok_or("engine failed to restore prediction parameters")?;
    let (out_rows, out_cols) = prediction.layout().shape();
    let mut values = Vec::with_capacity(out_rows * out_cols);
    for row in 0..out_rows {
        for col in 0..out_cols {
            values.push(prediction.at(row, col));
        }
    }
    Ok(MatrixOwned::from_vec(values, out_rows, out_cols))
}

trait WriteLittleEndian: ScalarElement {
    fn write_le<W: Write>(self, writer: &mut W) -> io::Result<()>;
}

impl WriteLittleEndian for f32 {
    fn write_le<W: Write>(self, writer: &mut W) -> io::Result<()> {
        writer.write_all(&self.to_le_bytes())
    }
}

impl WriteLittleEndian for f64 {
    fn write_le<W: Write>(self, writer: &mut W) -> io::Result<()> {
        writer.write_all(&self.to_le_bytes())
    }
}

fn write_predictions<K: WriteLittleEndian>(
    path: &str,
    values: &MatrixOwned<K>,
    metadata: &PredictionMetadata,
) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for row in 0..values.as_view().layout().rows() {
        for col in 0..values.as_view().layout().cols() {
            values.as_view().at(row, col).write_le(&mut writer)?;
        }
    }
    writer.flush()?;
    let mut sidecar = BufWriter::new(File::create(format!("{path}.json"))?);
    serde_json::to_writer_pretty(&mut sidecar, metadata)?;
    sidecar.flush()
}

fn predict_file(args: PredictArgs) -> Result<(), Box<dyn Error>> {
    let tic = Instant::now();
    let output = args
        .out
        .as_deref()
        .ok_or("file-based prediction requires --out")?;
    let fitted: serde_json::Value = serde_json::from_reader(File::open(&args.model)?)?;
    let precision: Precision = serde_json::from_value(fitted["precision"].clone())?;
    let model: crate::factory::ModelFactoryResult =
        serde_json::from_value(fitted["model"].clone())?;
    let expected_features = model.graph.shape_of(model.input).rows_cols(1).1;
    let rows = args.n_rows;
    if let Some(rows) = rows {
        validate_positive_option("--n-rows", rows)?;
    }
    let metadata_base = |rows, output_width| PredictionMetadata {
        format_version: 1,
        precision,
        rows,
        output_width,
    };
    match precision {
        Precision::F32 => {
            let saved: FittedModel<f32> = serde_json::from_value(fitted)?;
            let input = read_f32(
                args.input.as_deref().expect("file mode has input"),
                expected_features,
                rows,
            )?;
            let selected = rows.unwrap_or(input.rows);
            if selected > input.rows {
                return Err(format!(
                    "requested {selected} rows, but the input file contains only {}",
                    input.rows
                )
                .into());
            }
            let predictions = predict_precision(&saved.model, &saved.parameters, &input, selected)?;
            let width = predictions.as_view().layout().cols();
            write_predictions(output, &predictions, &metadata_base(selected, width))?;
        }
        Precision::F64 => {
            let saved: FittedModel<f64> = serde_json::from_value(fitted)?;
            let input = read_f64(
                args.input.as_deref().expect("file mode has input"),
                expected_features,
                rows,
            )?;
            let selected = rows.unwrap_or(input.rows);
            if selected > input.rows {
                return Err(format!(
                    "requested {selected} rows, but the input file contains only {}",
                    input.rows
                )
                .into());
            }
            let predictions = predict_precision(&saved.model, &saved.parameters, &input, selected)?;
            let width = predictions.as_view().layout().cols();
            write_predictions(output, &predictions, &metadata_base(selected, width))?;
        }
    }
    println!("Wrote predictions to {output} and {output}.json");
    println!("Predict time {:?}", tic.elapsed());
    Ok(())
}

fn print_matrix<K: ScalarElement>(matrix: &MatrixOwned<K>) {
    let view = matrix.as_view();
    for row in 0..view.layout().rows() {
        let values = (0..view.layout().cols())
            .map(|col| view.at(row, col).to_string())
            .collect::<Vec<_>>();
        println!("{}", values.join(","));
    }
}

fn predict_interactive(args: PredictArgs) -> Result<(), Box<dyn Error>> {
    let fitted: serde_json::Value = serde_json::from_reader(File::open(&args.model)?)?;
    let precision: Precision = serde_json::from_value(fitted["precision"].clone())?;
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let command = line.trim();
        if command == "exit" {
            break;
        }
        if let Some(path) = command.strip_prefix("path ") {
            let model: crate::factory::ModelFactoryResult =
                serde_json::from_value(fitted["model"].clone())?;
            let features = model.graph.shape_of(model.input).rows_cols(1).1;
            match precision {
                Precision::F32 => {
                    let saved: FittedModel<f32> = serde_json::from_value(fitted.clone())?;
                    let input = read_f32(path.trim(), features, None)?;
                    let predictions =
                        predict_precision(&model, &saved.parameters, &input, input.rows)?;
                    print_matrix(&predictions);
                }
                Precision::F64 => {
                    let saved: FittedModel<f64> = serde_json::from_value(fitted.clone())?;
                    let input = read_f64(path.trim(), features, None)?;
                    let predictions =
                        predict_precision(&model, &saved.parameters, &input, input.rows)?;
                    print_matrix(&predictions);
                }
            }
            continue;
        }
        match precision {
            Precision::F32 => {
                let saved: FittedModel<f32> = serde_json::from_value(fitted.clone())?;
                let features = saved.model.graph.shape_of(saved.model.input).rows_cols(1).1;
                let values = parse_interactive_values::<f32>(command, features)?;
                let input = RawMatrix {
                    rows: 1,
                    cols: features,
                    values,
                };
                let predictions = predict_precision(&saved.model, &saved.parameters, &input, 1)?;
                print_matrix(&predictions);
            }
            Precision::F64 => {
                let saved: FittedModel<f64> = serde_json::from_value(fitted.clone())?;
                let features = saved.model.graph.shape_of(saved.model.input).rows_cols(1).1;
                let values = parse_interactive_values::<f64>(command, features)?;
                let input = RawMatrix {
                    rows: 1,
                    cols: features,
                    values,
                };
                let predictions = predict_precision(&saved.model, &saved.parameters, &input, 1)?;
                print_matrix(&predictions);
            }
        }
    }
    Ok(())
}

trait ParseFloat: ScalarElement + std::str::FromStr {}
impl ParseFloat for f32 {}
impl ParseFloat for f64 {}

fn parse_interactive_values<K: ParseFloat>(
    line: &str,
    expected: usize,
) -> Result<Vec<K>, Box<dyn Error>>
where
    <K as std::str::FromStr>::Err: Error + 'static,
{
    let values = line
        .split(',')
        .map(str::trim)
        .map(str::parse)
        .collect::<Result<Vec<K>, _>>()?;
    if values.len() != expected {
        return Err(format!(
            "expected {expected} input features, received {}",
            values.len()
        )
        .into());
    }
    Ok(values)
}

fn selected_rows(
    input_rows: usize,
    target_rows: usize,
    args: &FitArgs,
) -> Result<usize, Box<dyn Error>> {
    if input_rows != target_rows {
        return Err(format!(
            "input and target files have different row counts ({input_rows} and {target_rows})"
        )
        .into());
    }
    let rows = args.n_rows.unwrap_or(input_rows);
    validate_positive_option("--n-rows", rows)?;
    if rows > input_rows {
        return Err(format!(
            "requested {rows} rows, but the input files contain only {input_rows}"
        )
        .into());
    }
    let remainder = rows % args.batch;
    if rows / args.batch == 0 {
        return Err(format!("selected {rows} rows, fewer than batch size {}", args.batch).into());
    }
    if remainder != 0 {
        eprintln!("dropping {remainder} trailing rows because they do not fill a batch");
    }
    Ok(rows)
}

pub fn run() {
    let cli = Cli::parse();
    match cli.command {
        None => {
            let mut command = Cli::command();
            command
                .print_long_help()
                .expect("failed to print command help");
            println!();
        }
        Some(Command::Graph { graph }) => {
            let result = match graph {
                GraphCommand::Mlp {
                    n_features,
                    n_target,
                    hidden,
                    out,
                } => (|| {
                    validate_positive_option("--n-features", n_features)?;
                    validate_positive_option("--n-target", n_target)?;
                    write_graph(
                        &out,
                        &MlpCfg {
                            n_inputs: n_features,
                            n_output: n_target,
                            hidden_layers: hidden,
                        }
                        .build(),
                    )
                })(),
                GraphCommand::Lasso {
                    n_features,
                    lambda,
                    no_fit_intercept,
                    out,
                } => (|| {
                    validate_positive_option("--n-features", n_features)?;
                    if !lambda.is_finite() || lambda < 0.0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "--lambda must be a finite, non-negative number",
                        )
                        .into());
                    }
                    write_graph(
                        &out,
                        &LassoCfg {
                            n_features,
                            lambda,
                            has_intercept: !no_fit_intercept,
                        }
                        .build(),
                    )
                })(),
            };
            if let Err(error) = result {
                eprintln!("failed to create graph: {error}");
                std::process::exit(1);
            }
        }
        Some(Command::Fit(args)) => {
            if let Err(error) = fit(args) {
                eprintln!("failed to fit model: {error}");
                std::process::exit(1);
            }
        }
        Some(Command::Predict(args)) if args.interactive => {
            if let Err(error) = predict_interactive(args) {
                eprintln!("failed to predict: {error}");
                std::process::exit(1);
            }
        }
        Some(Command::Predict(args)) => {
            if let Err(error) = predict_file(args) {
                eprintln!("failed to predict: {error}");
                std::process::exit(1);
            }
        }
        Some(Command::Metrics(args)) => {
            if let Err(error) = metrics(args) {
                eprintln!("failed to compute metrics: {error}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_raw_f32(path: &Path, values: &[f32]) {
        let mut file = File::create(path).unwrap();
        for value in values {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
    }

    fn write_raw_f64(path: &Path, values: &[f64]) {
        let mut file = File::create(path).unwrap();
        for value in values {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
    }

    fn raw_f32(rows: usize, cols: usize, values: &[f32]) -> RawMatrix<f32> {
        RawMatrix {
            rows,
            cols,
            values: values.to_vec(),
        }
    }

    fn raw_f64(rows: usize, cols: usize, values: &[f64]) -> RawMatrix<f64> {
        RawMatrix {
            rows,
            cols,
            values: values.to_vec(),
        }
    }

    #[test]
    fn metrics_match_known_classifier_and_regression_values_for_both_precisions() {
        for result in [
            calculate_metrics(
                raw_f32(1, 2, &[3.0_f32.ln(), 0.0]),
                raw_f32(1, 2, &[1.0, 0.0]),
                MetricsKind::Classification,
            )
            .unwrap(),
            calculate_metrics(
                raw_f64(1, 2, &[3.0_f64.ln(), 0.0]),
                raw_f64(1, 2, &[1.0, 0.0]),
                MetricsKind::Classification,
            )
            .unwrap(),
        ] {
            match result {
                MetricValues::Classification {
                    accuracy,
                    cross_entropy,
                } => {
                    assert_eq!(accuracy, 1.0);
                    assert!((cross_entropy - (4.0_f64 / 3.0).ln()).abs() < 1e-6);
                }
                _ => panic!("expected classification metrics"),
            }
        }
        for result in [
            calculate_metrics(
                raw_f32(2, 1, &[2.0, 2.0]),
                raw_f32(2, 1, &[1.0, 3.0]),
                MetricsKind::Regression,
            )
            .unwrap(),
            calculate_metrics(
                raw_f64(2, 1, &[2.0, 2.0]),
                raw_f64(2, 1, &[1.0, 3.0]),
                MetricsKind::Regression,
            )
            .unwrap(),
        ] {
            assert_eq!(
                result,
                MetricValues::Regression {
                    mae: 1.0,
                    rmse: 1.0,
                    r2: Some(0.0)
                }
            );
        }
        assert_eq!(
            calculate_metrics(
                raw_f64(2, 1, &[4.0, 4.0]),
                raw_f64(2, 1, &[3.0, 3.0]),
                MetricsKind::Regression
            )
            .unwrap(),
            MetricValues::Regression {
                mae: 1.0,
                rmse: 1.0,
                r2: None
            }
        );
    }

    #[test]
    fn metrics_accept_kind_aliases_and_legacy_sidecars_and_reject_mismatches() {
        for alias in ["c", "classifier", "classification"] {
            let parsed = Cli::try_parse_from([
                "cadeia",
                "metrics",
                "--prediction",
                "p",
                "--target",
                "t",
                "--kind",
                alias,
            ])
            .unwrap();
            assert!(matches!(
                parsed.command,
                Some(Command::Metrics(MetricsArgs {
                    kind: MetricsKind::Classification,
                    ..
                }))
            ));
        }
        for alias in ["r", "regression"] {
            let parsed = Cli::try_parse_from([
                "cadeia",
                "metrics",
                "--prediction",
                "p",
                "--target",
                "t",
                "--kind",
                alias,
            ])
            .unwrap();
            assert!(matches!(
                parsed.command,
                Some(Command::Metrics(MetricsArgs {
                    kind: MetricsKind::Regression,
                    ..
                }))
            ));
        }
        assert!(
            Cli::try_parse_from(["cadeia", "metrics", "--prediction", "p", "--target", "t"])
                .is_err()
        );

        let dir = std::env::temp_dir().join(format!("cadeia-cli-metrics-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let prediction = dir.join("prediction.bin");
        let target = dir.join("target.bin");
        write_raw_f32(&prediction, &[1.0, 2.0]);
        write_raw_f32(&target, &[1.0, 3.0]);
        std::fs::write(format!("{}.json", prediction.display()), r#"{"format_version":1,"precision":"f32","rows":2,"output_width":1,"output_kind":"regression"}"#).unwrap();
        metrics(MetricsArgs {
            prediction: prediction.to_string_lossy().into_owned(),
            target: target.to_string_lossy().into_owned(),
            kind: MetricsKind::Regression,
        })
        .unwrap();
        write_raw_f32(&target, &[1.0]);
        assert!(
            metrics(MetricsArgs {
                prediction: prediction.to_string_lossy().into_owned(),
                target: target.to_string_lossy().into_owned(),
                kind: MetricsKind::Regression
            })
            .unwrap_err()
            .to_string()
            .contains("must contain 2 rows")
        );
        std::fs::remove_file(format!("{}.json", prediction.display())).unwrap();
        assert!(
            metrics(MetricsArgs {
                prediction: prediction.to_string_lossy().into_owned(),
                target: target.to_string_lossy().into_owned(),
                kind: MetricsKind::Regression
            })
            .is_err()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fit_saves_graph_precision_and_parameters_for_f32_and_f64() {
        let dir = std::env::temp_dir().join(format!("cadeia-cli-fit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let graph_path = dir.join("graph.json");
        let input_path = dir.join("input.bin");
        let target_path = dir.join("target.bin");
        let output_path = dir.join("model.json");
        let graph = LassoCfg {
            lambda: 0.05,
            has_intercept: true,
            n_features: 2,
        }
        .build();
        write_graph(graph_path.to_str().unwrap(), &graph).unwrap();
        for precision in [Precision::F32, Precision::F64] {
            match precision {
                Precision::F32 => {
                    write_raw_f32(&input_path, &[0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0]);
                    write_raw_f32(&target_path, &[0.0, 2.0, 4.0, 6.0]);
                }
                Precision::F64 => {
                    write_raw_f64(&input_path, &[0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0]);
                    write_raw_f64(&target_path, &[0.0, 2.0, 4.0, 6.0]);
                }
            }
            fit(FitArgs {
                graph: graph_path.to_string_lossy().into_owned(),
                learning_rate: 0.01,
                epochs: 1,
                batch: 2,
                n_rows: None,
                input: input_path.to_string_lossy().into_owned(),
                target: target_path.to_string_lossy().into_owned(),
                out: output_path.to_string_lossy().into_owned(),
                seed: 7,
                precision,
            })
            .unwrap();

            match precision {
                Precision::F32 => {
                    let saved: FittedModel<f32> =
                        serde_json::from_reader(File::open(&output_path).unwrap()).unwrap();
                    assert_eq!(saved.precision, precision);
                    assert_eq!(saved.parameters.len(), 2);
                    assert!(
                        saved
                            .parameters
                            .iter()
                            .all(|param| !param.values.is_empty())
                    );
                }
                Precision::F64 => {
                    let saved: FittedModel<f64> =
                        serde_json::from_reader(File::open(&output_path).unwrap()).unwrap();
                    assert_eq!(saved.precision, precision);
                    assert_eq!(saved.parameters.len(), 2);
                    assert!(
                        saved
                            .parameters
                            .iter()
                            .all(|param| !param.values.is_empty())
                    );
                }
            }

            let predictions_path = dir.join("predictions.bin");
            predict_file(PredictArgs {
                model: output_path.to_string_lossy().into_owned(),
                input: Some(input_path.to_string_lossy().into_owned()),
                interactive: false,
                n_rows: Some(2),
                out: Some(predictions_path.to_string_lossy().into_owned()),
            })
            .unwrap();
            let sidecar: serde_json::Value = serde_json::from_reader(
                File::open(format!("{}.json", predictions_path.display())).unwrap(),
            )
            .unwrap();
            assert_eq!(sidecar["format_version"], 1);
            assert_eq!(sidecar["rows"], 2);
            assert_eq!(sidecar["output_width"], 1);
            assert!(sidecar.get("output_kind").is_none());
            assert_eq!(
                sidecar["precision"],
                match precision {
                    Precision::F32 => "f32",
                    Precision::F64 => "f64",
                }
            );
            assert_eq!(
                std::fs::metadata(&predictions_path).unwrap().len(),
                match precision {
                    Precision::F32 => 8,
                    Precision::F64 => 16,
                }
            );

            let invalid_features = dir.join("invalid-features.bin");
            match precision {
                Precision::F32 => write_raw_f32(&invalid_features, &[1.0, 2.0, 3.0]),
                Precision::F64 => write_raw_f64(&invalid_features, &[1.0, 2.0, 3.0]),
            }
            let error = predict_file(PredictArgs {
                model: output_path.to_string_lossy().into_owned(),
                input: Some(invalid_features.to_string_lossy().into_owned()),
                interactive: false,
                n_rows: None,
                out: Some(predictions_path.to_string_lossy().into_owned()),
            })
            .unwrap_err();
            assert!(error.to_string().contains("whole number"));

            let error = predict_file(PredictArgs {
                model: output_path.to_string_lossy().into_owned(),
                input: Some(input_path.to_string_lossy().into_owned()),
                interactive: false,
                n_rows: Some(5),
                out: Some(predictions_path.to_string_lossy().into_owned()),
            })
            .unwrap_err();
            assert!(error.to_string().contains("contains only 4"));
        }

        std::fs::remove_dir_all(dir).unwrap();
    }
}
