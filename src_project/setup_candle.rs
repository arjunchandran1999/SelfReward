use std::process::Command;
use std::path::Path;
use std::fs;
use std::io::{self, Write};

fn main() -> io::Result<()> {
    println!("Setting up environment for self-rewarding-lm-pytorch using Candle...");

    // Check if Rust is installed
    if !check_command_exists("rustc") {
        println!("Rust not found. Please install Rust first.");
        println!("Visit: https://www.rust-lang.org/tools/install");
        return Ok(());
    }

    // Create a new Cargo project
    let project_name = "self-rewarding-lm";
    let project_dir = Path::new(project_name);
    
    if !project_dir.exists() {
        println!("Creating new Cargo project: {}", project_name);
        run_command("cargo", &["new", project_name])?;
    } else {
        println!("Project directory already exists: {}", project_name);
    }

    // Change to project directory
    std::env::set_current_dir(project_dir)?;

    // Create or update Cargo.toml
    let cargo_toml = r#"[package]
name = "self-rewarding-lm"
version = "0.1.0"
edition = "2021"

[dependencies]
candle-core = "0.3.1"
candle-nn = "0.3.1"
candle-transformers = "0.3.1"
tokenizers = "0.15.0"
anyhow = "1.0"
clap = { version = "4.4", features = ["derive"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
tqdm = "0.6"
"#;

    fs::write("Cargo.toml", cargo_toml)?;
    println!("Created Cargo.toml with Candle dependencies");

    // Create a simple verification script
    let main_rs = r#"use candle_core::{Device, Result, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::bert::{BertModel, Config};
use anyhow::Error;

fn main() -> Result<()> {
    println!("Verifying Candle installation...");
    
    // Check if CUDA is available
    let device = Device::cuda_if_available(0)?;
    println!("Using device: {:?}", device);
    
    // Create a simple tensor
    let a = Tensor::randn(0f32, 1f32, (2, 3), &device)?;
    println!("Created tensor: {:?}", a);
    
    println!("Candle environment setup complete!");
    Ok(())
}
"#;

    fs::write("src/main.rs", main_rs)?;
    println!("Created verification script");

    // Build the project to verify dependencies
    println!("Building project to verify dependencies...");
    run_command("cargo", &["build"])?;

    println!("\nEnvironment setup complete!");
    println!("To run the verification script:");
    println!("1. cd {}", project_name);
    println!("2. cargo run");
    println!("\nNote: If you encounter any issues with CUDA, make sure your NVIDIA drivers are up to date.");

    Ok(())
}

fn check_command_exists(command: &str) -> bool {
    Command::new("which")
        .arg(command)
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

fn run_command(cmd: &str, args: &[&str]) -> io::Result<()> {
    let status = Command::new(cmd)
        .args(args)
        .status()?;
    
    if !status.success() {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("Command '{}' failed with status: {}", cmd, status),
        ));
    }
    
    Ok(())
} 