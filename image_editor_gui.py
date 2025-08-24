#!/usr/bin/env python3
"""
Qwen Image Editor - Graphical User Interface

A user-friendly GUI application for the Qwen Image Edit model that allows users to:
- Load images through a file browser
- Enter text prompts for image editing
- Adjust advanced parameters (CFG scale, inference steps, etc.)
- Preview and save edited images

Author: Qwen Image Edit Team
License: MIT
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Optional, Union
from PIL import Image, ImageTk
import torch
import threading
import io
import base64
import traceback

try:
    from diffusers import QwenImageEditPipeline
except ImportError:
    print("❌ Error: diffusers library not installed. Please run: pip install diffusers")
    exit(1)


class ImageEditorGUI:
    """
    Main GUI application class for Qwen Image Editor.
    
    Provides a complete graphical interface for image editing using the Qwen model.
    """
    
    def __init__(self, root: tk.Tk) -> None:
        """
        Initialize the GUI application.
        
        Args:
            root: The main tkinter window
        """
        self.root = root
        self.root.title("Qwen Image Editor v1.0")
        self.root.geometry("1200x600")
        self.root.minsize(800, 500)
        
        # Application state variables
        self.pipeline: Optional[QwenImageEditPipeline] = None
        self.input_image: Optional[Image.Image] = None
        self.output_image: Optional[Image.Image] = None
        self.input_image_path: str = ""
        self.output_image_path: str = ""
        self.device: str = "cpu"
        self.is_processing: bool = False
        
        # Create GUI elements
        self.create_widgets()
        self.setup_layout()
        
        # Initialize pipeline in background
        self.init_pipeline()
        
        # Handle window close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def create_widgets(self) -> None:
        """Create all GUI widgets and configure their properties."""
        # Main frame
        self.main_frame = ttk.Frame(self.root, padding="10")
        
        # Title
        self.title_label = ttk.Label(
            self.main_frame,
            text="🖼️ Qwen Image Editor v1.0",
            font=("Arial", 16, "bold")
        )
        
        # Input section
        self.input_frame = ttk.LabelFrame(self.main_frame, text="📥 Input Image", padding="5")
        self.input_canvas = tk.Canvas(self.input_frame, width=300, height=300, bg="#f0f0f0")
        self.input_label = ttk.Label(self.input_frame, text="No image selected")
        self.browse_btn = ttk.Button(
            self.input_frame,
            text="📂 Browse Image",
            command=self.browse_image
        )
        
        # Controls section
        self.controls_frame = ttk.LabelFrame(self.main_frame, text="⚙️ Edit Controls", padding="5")
        
        # Prompt input
        prompt_label = ttk.Label(self.controls_frame, text="Edit Prompt:")
        self.prompt_text = tk.Text(
            self.controls_frame,
            width=40,
            height=3,
            wrap=tk.WORD,
            font=("Arial", 10)
        )
        self.prompt_text.insert("1.0", "make him wear cool gaming headphones.")
        
        # Advanced settings
        self.advanced_frame = ttk.LabelFrame(
            self.controls_frame,
            text="🔧 Advanced Settings",
            padding="3"
        )
        
        # Inference steps
        ttk.Label(self.advanced_frame, text="Inference Steps:").grid(row=0, column=0, sticky="w")
        self.steps_var = tk.IntVar(value=50)
        self.steps_spinbox = ttk.Spinbox(
            self.advanced_frame,
            from_=1, to=100,
            textvariable=self.steps_var,
            width=10
        )
        
        # CFG Scale
        ttk.Label(self.advanced_frame, text="CFG Scale:").grid(row=1, column=0, sticky="w")
        self.cfg_var = tk.DoubleVar(value=4.0)
        self.cfg_spinbox = ttk.Spinbox(
            self.advanced_frame,
            from_=1.0, to=20.0,
            increment=0.5,
            textvariable=self.cfg_var,
            width=10
        )
        
        # Negative prompt
        ttk.Label(self.advanced_frame, text="Negative Prompt:").grid(row=2, column=0, sticky="w")
        self.neg_prompt_var = tk.StringVar(value="")
        self.neg_prompt_entry = ttk.Entry(
            self.advanced_frame,
            textvariable=self.neg_prompt_var,
            width=30
        )
        
        # Seed
        ttk.Label(self.advanced_frame, text="Seed:").grid(row=3, column=0, sticky="w")
        self.seed_var = tk.IntVar(value=0)
        self.seed_spinbox = ttk.Spinbox(
            self.advanced_frame,
            from_=0, to=999999999,
            textvariable=self.seed_var,
            width=15
        )
        
        # Edit button
        self.edit_btn = ttk.Button(
            self.controls_frame,
            text="🎨 Edit Image",
            command=self.edit_image,
            state="disabled"
        )
        
        # Progress bar and status
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.controls_frame, mode='indeterminate')
        self.status_label = ttk.Label(
            self.controls_frame,
            text="🔄 Loading pipeline...",
            font=("Arial", 9)
        )
        
        # Output section
        self.output_frame = ttk.LabelFrame(self.main_frame, text="📤 Output Image", padding="5")
        self.output_canvas = tk.Canvas(self.output_frame, width=300, height=300, bg="#f0f0f0")
        self.output_label = ttk.Label(self.output_frame, text="No output yet")
        self.save_btn = ttk.Button(
            self.output_frame,
            text="💾 Save Image",
            command=self.save_image,
            state="disabled"
        )
    
    def setup_layout(self) -> None:
        """Arrange all GUI widgets in the window using appropriate layout managers."""
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        self.title_label.pack(pady=(0, 15))
        
        # Create horizontal layout for main content
        content_frame = ttk.Frame(self.main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Input image section (left)
        self.input_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        self.input_canvas.pack(pady=5)
        self.input_label.pack(pady=2)
        self.browse_btn.pack(pady=5)
        
        # Controls in the middle
        self.controls_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        # Prompt section
        ttk.Label(self.controls_frame, text="✏️ Edit Prompt:").pack(pady=(0, 5))
        self.prompt_text.pack(pady=(0, 10))
        
        # Advanced settings
        self.advanced_frame.pack(pady=5, fill=tk.X)
        self.steps_spinbox.grid(row=0, column=1, padx=5, pady=2, sticky="w")
        self.cfg_spinbox.grid(row=1, column=1, padx=5, pady=2, sticky="w")
        self.neg_prompt_entry.grid(row=2, column=1, padx=5, pady=2, sticky="w")
        self.seed_spinbox.grid(row=3, column=1, padx=5, pady=2, sticky="w")
        
        # Edit button and progress
        self.edit_btn.pack(pady=15)
        self.progress_bar.pack(pady=5, fill=tk.X)
        self.status_label.pack(pady=2)
        
        # Output image section (right)
        self.output_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))
        self.output_canvas.pack(pady=5)
        self.output_label.pack(pady=2)
        self.save_btn.pack(pady=5)
    
    def init_pipeline(self) -> None:
        """Initialize the Qwen Image Edit pipeline in a background thread."""
        def load_pipeline():
            try:
                self.status_label.config(text="🔄 Loading Qwen Image Edit Pipeline...")
                self.progress_bar.start()
                
                # Load pipeline
                print("📥 Loading Qwen Image Edit Pipeline...")
                self.pipeline = QwenImageEditPipeline.from_pretrained("Qwen/Qwen-Image-Edit")
                
                # Detect and set device
                if torch.backends.mps.is_available():
                    self.device = "mps"
                    status_text = "✅ Pipeline loaded (Apple Silicon GPU)"
                    print("✅ Using MPS (Apple Silicon GPU)")
                elif torch.cuda.is_available():
                    self.device = "cuda"
                    status_text = "✅ Pipeline loaded (NVIDIA GPU)"
                    print("✅ Using CUDA (NVIDIA GPU)")
                else:
                    self.device = "cpu"
                    status_text = "✅ Pipeline loaded (CPU)"
                    print("⚠️ Using CPU (slower performance)")
                
                # Configure pipeline
                self.pipeline.to(torch.bfloat16)
                self.pipeline.to(self.device)
                self.pipeline.set_progress_bar_config(disable=None)
                
                # Update UI
                self.progress_bar.stop()
                self.status_label.config(text=status_text)
                self.edit_btn.config(state="normal")
                
                print("✅ Pipeline initialization completed!")
                
            except Exception as e:
                error_msg = f"Failed to load pipeline: {str(e)}"
                print(f"❌ {error_msg}")
                print(f"📋 Traceback: {traceback.format_exc()}")
                
                self.progress_bar.stop()
                self.status_label.config(text="❌ Pipeline loading failed")
                messagebox.showerror("Pipeline Error", error_msg)
        
        # Run in separate thread to avoid blocking GUI
        thread = threading.Thread(target=load_pipeline, daemon=True)
        thread.start()
        
    def on_closing(self) -> None:
        """Handle application close event."""
        if self.is_processing:
            if messagebox.askokcancel("Quit", "Image processing is in progress. Do you want to quit anyway?"):
                self.root.destroy()
        else:
            self.root.destroy()
    
    def browse_image(self) -> None:
        """Open file dialog to browse and select an image file."""
        filetypes = (
            ('Image files', '*.png *.jpg *.jpeg *.bmp *.tiff *.webp *.gif'),
            ('PNG files', '*.png'),
            ('JPEG files', '*.jpg *.jpeg'),
            ('All files', '*.*')
        )
        
        filename = filedialog.askopenfilename(
            title='Select an image to edit',
            initialdir=os.getcwd(),
            filetypes=filetypes
        )
        
        if filename:
            self.load_image(filename)
    
    def load_image(self, filepath: str) -> None:
        """
        Load and display an image in the input canvas.
        
        Args:
            filepath: Path to the image file to load
        """
        try:
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Image file not found: {filepath}")
            
            print(f"📖 Loading image: {filepath}")
            
            # Load and validate image
            self.input_image = Image.open(filepath).convert("RGB")
            self.input_image_path = filepath
            
            # Resize for display while maintaining aspect ratio
            display_image = self.resize_image_for_display(self.input_image, 300, 300)
            
            # Convert to tkinter-compatible format
            buffer = io.BytesIO()
            display_image.save(buffer, format='PNG')
            buffer.seek(0)
            
            # Create PhotoImage from the buffer
            photo = tk.PhotoImage(data=base64.b64encode(buffer.getvalue()))
            
            # Clear canvas and display image
            self.input_canvas.delete("all")
            self.input_canvas.create_image(150, 150, image=photo)
            self.input_canvas.image = photo  # Keep a reference to prevent garbage collection
            
            # Update info label
            filename = os.path.basename(filepath)
            size = self.input_image.size
            self.input_label.config(text=f"📄 {filename}\n📐 {size[0]}×{size[1]} pixels")
            
            print(f"✅ Image loaded successfully: {size[0]}×{size[1]} pixels")
            
        except Exception as e:
            error_msg = f"Failed to load image: {str(e)}"
            print(f"❌ {error_msg}")
            print(f"📋 Traceback: {traceback.format_exc()}")
            
            self.input_image = None
            self.input_image_path = ""
            self.input_label.config(text="❌ Failed to load image")
            messagebox.showerror("Image Loading Error", error_msg)
    
    def resize_image_for_display(self, image: Image.Image, max_width: int, max_height: int) -> Image.Image:
        """
        Resize image for display while maintaining aspect ratio.
        
        Args:
            image: PIL Image object to resize
            max_width: Maximum width for display
            max_height: Maximum height for display
            
        Returns:
            PIL Image object resized for display
        """
        width, height = image.size
        
        # Calculate scaling factor to fit within bounds
        scale = min(max_width / width, max_height / height)
        
        if scale < 1:
            new_width = int(width * scale)
            new_height = int(height * scale)
            try:
                # Try modern PIL first
                return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            except AttributeError:
                # Fallback for older PIL versions
                return image.resize((new_width, new_height), Image.LANCZOS)
        
        return image
    
    def edit_image(self) -> None:
        """Start the image editing process with current settings."""
        # Validation checks
        if not self.input_image:
            messagebox.showwarning("No Input Image", "Please select an input image first.")
            return
        
        if not self.pipeline:
            messagebox.showwarning("Pipeline Not Ready", "Pipeline is not loaded yet. Please wait for it to finish loading.")
            return
        
        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning("No Prompt", "Please enter an edit prompt describing the changes you want to make.")
            return
        
        if self.is_processing:
            messagebox.showwarning("Processing", "An image is already being processed. Please wait for it to complete.")
            return
        
        # Start processing
        self.is_processing = True
        self.edit_btn.config(state="disabled")
        self.browse_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.progress_bar.start()
        self.status_label.config(text="🎨 Processing image...")
        
        print(f"🎨 Starting image edit with prompt: '{prompt}'")
        
        def process_image():
            try:
                # Prepare input parameters
                inputs = {
                    "image": self.input_image,
                    "prompt": prompt,
                    "generator": torch.manual_seed(self.seed_var.get()),
                    "true_cfg_scale": self.cfg_var.get(),
                    "negative_prompt": self.neg_prompt_var.get() or " ",
                    "num_inference_steps": self.steps_var.get(),
                }
                
                print(f"⚙️ Parameters: CFG={self.cfg_var.get()}, Steps={self.steps_var.get()}, Seed={self.seed_var.get()}")
                
                # Run inference
                with torch.inference_mode():
                    output = self.pipeline(**inputs)
                    self.output_image = output.images[0]
                
                print("✅ Image editing completed successfully!")
                
                # Display output image
                self.display_output_image()
                
                # Schedule UI update on main thread
                self.root.after(0, self.processing_complete)
                
            except Exception as e:
                error_msg = str(e)
                print(f"❌ Error during image processing: {error_msg}")
                print(f"📋 Traceback: {traceback.format_exc()}")
                
                # Schedule error handling on main thread
                self.root.after(0, lambda: self.processing_error(error_msg))
        
        # Run processing in separate thread to avoid blocking GUI
        thread = threading.Thread(target=process_image, daemon=True)
        thread.start()
    
    def display_output_image(self) -> None:
        """Display the generated output image in the output canvas."""
        try:
            if not self.output_image:
                return
            
            # Resize for display while maintaining aspect ratio
            display_image = self.resize_image_for_display(self.output_image, 300, 300)
            
            # Convert to tkinter-compatible format
            buffer = io.BytesIO()
            display_image.save(buffer, format='PNG')
            buffer.seek(0)
            
            # Create PhotoImage from the buffer
            photo = tk.PhotoImage(data=base64.b64encode(buffer.getvalue()))
            
            # Clear canvas and display image
            self.output_canvas.delete("all")
            self.output_canvas.create_image(150, 150, image=photo)
            self.output_canvas.image = photo  # Keep a reference to prevent garbage collection
            
            # Update info label
            size = self.output_image.size
            self.output_label.config(text=f"✨ Edited Image\n📐 {size[0]}×{size[1]} pixels")
            self.save_btn.config(state="normal")
            
            print(f"🖼️ Output image displayed: {size[0]}×{size[1]} pixels")
            
        except Exception as e:
            error_msg = f"Failed to display output image: {str(e)}"
            print(f"❌ {error_msg}")
            print(f"📋 Traceback: {traceback.format_exc()}")
            self.output_label.config(text="❌ Display error")
    
    def processing_complete(self) -> None:
        """Handle successful completion of image processing."""
        self.is_processing = False
        self.progress_bar.stop()
        self.status_label.config(text="✅ Image editing completed successfully!")
        self.edit_btn.config(state="normal")
        self.browse_btn.config(state="normal")
    
    def processing_error(self, error_msg: str) -> None:
        """
        Handle errors that occur during image processing.
        
        Args:
            error_msg: Error message to display
        """
        self.is_processing = False
        self.progress_bar.stop()
        self.status_label.config(text="❌ Processing failed")
        self.edit_btn.config(state="normal")
        self.browse_btn.config(state="normal")
        
        messagebox.showerror(
            "Processing Error",
            f"Failed to process image:\n\n{error_msg}\n\nPlease check your inputs and try again."
        )
    
    def save_image(self) -> None:
        """Save the edited output image to a file."""
        if not self.output_image:
            messagebox.showwarning("No Output", "No edited image to save. Please process an image first.")
            return
        
        # Suggest filename based on input image
        if self.input_image_path:
            base_name = os.path.splitext(os.path.basename(self.input_image_path))[0]
            default_filename = f"{base_name}_edited.png"
        else:
            default_filename = "edited_image.png"
        
        filetypes = (
            ('PNG files', '*.png'),
            ('JPEG files', '*.jpg *.jpeg'),
            ('BMP files', '*.bmp'),
            ('TIFF files', '*.tiff *.tif'),
            ('All files', '*.*')
        )
        
        filename = filedialog.asksaveasfilename(
            title='Save edited image',
            initialfilename=default_filename,
            defaultextension='.png',
            filetypes=filetypes
        )
        
        if filename:
            try:
                # Create directory if it doesn't exist
                output_dir = os.path.dirname(filename)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                
                # Save the image
                self.output_image.save(filename)
                self.output_image_path = filename
                
                print(f"💾 Image saved to: {filename}")
                messagebox.showinfo(
                    "Save Successful",
                    f"✅ Image saved successfully!\n\nLocation:\n{os.path.abspath(filename)}"
                )
                
            except Exception as e:
                error_msg = f"Failed to save image: {str(e)}"
                print(f"❌ {error_msg}")
                messagebox.showerror("Save Error", error_msg)


def main() -> None:
    """Main function to launch the GUI application."""
    try:
        print("🚀 Starting Qwen Image Editor GUI...")
        
        # Create and configure main window
        root = tk.Tk()
        root.resizable(True, True)
        
        # Create application instance
        app = ImageEditorGUI(root)
        
        # Center the window on screen
        root.update_idletasks()
        width = root.winfo_width()
        height = root.winfo_height()
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f"{width}x{height}+{x}+{y}")
        
        print("✅ GUI application started successfully!")
        
        # Start the GUI event loop
        root.mainloop()
        
    except KeyboardInterrupt:
        print("\n⚠️  Application interrupted by user")
    except Exception as e:
        print(f"💥 Fatal error starting GUI: {e}")
        print(f"📋 Traceback: {traceback.format_exc()}")
        messagebox.showerror("Startup Error", f"Failed to start application:\n{str(e)}")


if __name__ == "__main__":
    main()