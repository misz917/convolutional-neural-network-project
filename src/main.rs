use clap::Parser;

use crate::{cli::Cli, data_loader::DataLoader};

mod cli;
mod cnn;
mod data_loader;
mod layers;
pub mod tensor;

pub const SEED: u64 = 10;

fn main() {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_max_level(cli.log_level)
        .init();

    // let data_loader = DataLoader::new("cifar-10-png/train".into());
}
