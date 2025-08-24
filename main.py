#!/usr/bin/env python3
"""
Qwen Image Edit - Command Line Interface

A simple command-line script to demonstrate the Qwen Image Edit model.
This script loads an image, applies an edit based on a text prompt, and saves the result.

Usage:
    python main.py [input_image] [prompt] [output_image]

Example:
    python main.py input.png "make him wear cool gaming headphones" output.png
"""

import os
import sys
from typing import Optional
from PIL import Image
import torch

try:
    from diffusers import QwenImageEditPipeline
except ImportError:
    print("❌ Error: diffusers library not installed. Please run: pip install diffusers")
    sys.exit(1)


def get_device() -> str:
    """
    Detect and return the best available device for inference.
    
    Returns:
        str: Device name ('mps', 'cuda', or 'cpu')
    """
    if torch.backends.mps.is_available():
        print("✅ Using MPS (Apple Silicon GPU)")
        return "mps"
    elif torch.cuda.is_available():
        print("✅ Using CUDA (NVIDIA GPU)")
        return "cuda"
    else:
        print("⚠️  Using CPU (slower performance)")
        return "cpu"


def load_pipeline() -> QwenImageEditPipeline:
    """
    Load and configure the Qwen Image Edit pipeline.
    
    Returns:
        QwenImageEditPipeline: Loaded and configured pipeline
        
    Raises:
        Exception: If pipeline fails to load
    """
    try:
        print("📥 Loading Qwen Image Edit Pipeline...")
        pipeline = QwenImageEditPipeline.from_pretrained("Qwen/Qwen-Image-Edit")
        
        device = get_device()
        pipeline.to(torch.bfloat16)
        pipeline.to(device)
        pipeline.set_progress_bar_config(disable=None)
        
        print("✅ Pipeline loaded successfully!")
        return pipeline
        
    except Exception as e:
        print(f"❌ Error loading pipeline: {e}")
        raise


def edit_image(
    pipeline: QwenImageEditPipeline,
    input_path: str,
    prompt: str,
    output_path: str,
    cfg_scale: float = 4.0,
    num_inference_steps: int = 5,
    seed: int = 0,
    negative_prompt: str = ""
) -> None:
    """
    Edit an image using the Qwen Image Edit pipeline.
    
    Args:
        pipeline: Loaded QwenImageEditPipeline
        input_path: Path to input image
        prompt: Text prompt describing the edit
        output_path: Path to save the edited image
        cfg_scale: CFG scale for guidance (default: 4.0)
        num_inference_steps: Number of inference steps (default: 5)
        seed: Random seed for reproducibility (default: 0)
        negative_prompt: Negative prompt (default: "")
    """
    try:
        # Load and validate input image
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input image not found: {input_path}")
            
        print(f"📖 Loading image: {input_path}")
        image = Image.open(input_path).convert("RGB")
        
        # Prepare inputs
        inputs = {
            "image": image,
            "prompt": prompt,
            "generator": torch.manual_seed(seed),
            "true_cfg_scale": cfg_scale,
            "negative_prompt": negative_prompt or " ",
            "num_inference_steps": num_inference_steps,
        }
        
        print(f"🎨 Editing image with prompt: '{prompt}'")
        print(f"⚙️  Settings: CFG={cfg_scale}, Steps={num_inference_steps}, Seed={seed}")
        
        # Generate edited image
        with torch.inference_mode():
            output = pipeline(**inputs)
            output_image = output.images[0]
        
        # Save result
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        output_image.save(output_path)
        
        print(f"✅ Image saved to: {os.path.abspath(output_path)}")
        
    except Exception as e:
        print(f"❌ Error editing image: {e}")
        raise


def main() -> None:
    """Main function to run the image editing script."""
    print("🖼️  Qwen Image Editor - Command Line Interface")
    print("=" * 50)
    
    # Parse command line arguments
    if len(sys.argv) == 1:
        # Default mode with hardcoded values
        input_path = "input.png"
        prompt = "make him wear cool gaming headphones."
        output_path = "output_image_edit.png"
    elif len(sys.argv) == 4:
        input_path = sys.argv[1]
        prompt = sys.argv[2]
        output_path = sys.argv[3]
    else:
        print("Usage: python main.py [input_image] [prompt] [output_image]")
        print("\nExample:")
        print('  python main.py input.png "make him wear cool gaming headphones" output.png')
        print("\nOr run without arguments to use default values:")
        print("  python main.py")
        sys.exit(1)
    
    try:
        # Load pipeline
        pipeline = load_pipeline()
        
        # Edit image
        edit_image(pipeline, input_path, prompt, output_path)
        
        print("🎉 Image editing completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⚠️  Operation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
