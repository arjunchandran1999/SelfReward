use anyhow::{Context, Result};
use clap::Parser;
use hf_hub::{api::sync::Api, Repo, RepoType};
use image::{ImageBuffer, Rgb};
use rand::Rng;
use std::path::Path;
use std::time::Instant;
use tch::{Device, Kind, Tensor};
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Text prompt for image generation
    #[arg(short, long)]
    prompt: String,

    /// Output image path
    #[arg(short, long, default_value = "output.png")]
    output: String,

    /// Number of inference steps
    #[arg(short, long, default_value = "25")]
    steps: i64,

    /// Random seed for reproducible generation
    #[arg(short, long)]
    seed: Option<u64>,

    /// Image height
    #[arg(long, default_value = "512")]
    height: i64,

    /// Image width
    #[arg(long, default_value = "512")]
    width: i64,

    /// Classifier-free guidance scale
    #[arg(long, default_value = "7.5")]
    guidance_scale: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start_time = Instant::now();

    // Set random seed if provided
    if let Some(seed) = args.seed {
        tch::manual_seed(seed);
    }

    // Initialize Hugging Face Hub API
    let api = Api::new().context("Failed to initialize Hugging Face Hub API")?;
    let repo = Repo::with_revision(
        "Envvi/Inkpunk-Diffusion".to_string(),
        RepoType::Model,
        "main".to_string(),
    );

    // Download model files
    let model_path = api
        .snapshot_download(&repo)
        .context("Failed to download model files")?;

    // Load tokenizer
    let tokenizer_path = model_path.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .context("Failed to load tokenizer")?;

    // Construct full prompt
    let full_prompt = format!(
        "masterpiece, best quality, 1girl, {}",
        args.prompt
    );

    // Tokenize prompt
    let encoding = tokenizer
        .encode(full_prompt, true)
        .context("Failed to tokenize prompt")?;
    let input_ids = encoding.get_ids();

    // Convert to tensor
    let input_ids = Tensor::of_slice(input_ids);
    let attention_mask = Tensor::ones([input_ids.size()[0]], (Kind::Int64, Device::Cpu));

    // Load PyTorch model
    let model_path = model_path.join("model.pt");
    let model = tch::CModule::load(model_path)
        .context("Failed to load PyTorch model")?;

    // Generate image
    let latent = Tensor::randn(
        [1, 4, args.height / 8, args.width / 8],
        (Kind::Float, Device::Cpu),
    );

    let mut latents = latent;
    for step in 0..args.steps {
        let timestep = Tensor::of_slice(&[step]);
        
        // Get model prediction
        let noise_pred = model.forward_ts(&[
            &latents,
            &timestep,
            &input_ids,
            &attention_mask,
        ])?;

        // Apply guidance
        let noise_pred = noise_pred * args.guidance_scale;

        // Update latents
        latents = latents - noise_pred;
    }

    // Decode latents to image
    let image = decode_latents(&latents, args.height, args.width)?;
    
    // Save image
    image.save(&args.output)
        .context("Failed to save output image")?;

    println!(
        "Image generated successfully in {:.2} seconds",
        start_time.elapsed().as_secs_f64()
    );
    println!("Output saved to: {}", args.output);

    Ok(())
}

fn decode_latents(latents: &Tensor, height: i64, width: i64) -> Result<ImageBuffer<Rgb<u8>, Vec<u8>>> {
    // Convert latents to image space
    let latents = latents * (1.0 / 0.18215);
    
    // Create VAE decoder (simplified version)
    let vae = tch::CModule::load("vae_decoder.pt")
        .context("Failed to load VAE decoder")?;
    
    let image = vae.forward_ts(&[latents])?;
    
    // Convert to image
    let image = image.squeeze();
    let image = ((image + 1.0) * 127.5).clamp(0.0, 255.0);
    
    // Convert to u8 and create image buffer
    let image_data = image.try_into().context("Failed to convert tensor to image")?;
    let image_buffer = ImageBuffer::from_raw(width as u32, height as u32, image_data)
        .context("Failed to create image buffer")?;
    
    Ok(image_buffer)
} 