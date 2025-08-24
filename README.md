# 🖼️ Qwen Image Editor

An easy to setup and use application for editing images using the state-of-the-art **Qwen Image Edit** model. This project provides both a command-line interface and a graphical user interface for seamless image editing through natural language prompts.

## ✨ Features

- **AI-Powered Image Editing**: Use natural language prompts to edit images
- **Dual Interface**: Choose between GUI and command-line interfaces
- **Advanced Controls**: Fine-tune CFG scale, inference steps, and seeds
- **Hardware Acceleration**: Automatic detection of GPU (CUDA/MPS) or CPU fallback
- **Multiple Formats**: Support for PNG, JPEG, BMP, TIFF, and more
- **Real-time Preview**: See your edits before saving
- **User-Friendly**: Intuitive interface suitable for all skill levels

## Model Information

This application uses the [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) model from Hugging Face, which is a state-of-the-art image editing model that can understand and apply complex editing instructions through natural language prompts.

## Installation

### Method 1: Quick Setup (Recommended)

1. **Clone the repository**:

   ```bash
   git clone https://github.com/shubham-web/qwen-image-edit-ui.git
   cd qwen-image-edit-ui
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the GUI launcher**:
   ```bash
   python run_gui.py
   ```

### Method 2: Manual Installation

1. **Clone the repository**:

   ```bash
   git clone https://github.com/shubham-web/qwen-image-edit-ui.git
   cd qwen-image-edit-ui
   ```

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv venv

   # On Windows:
   venv\Scripts\activate

   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install required packages**:

   ```bash
   pip install torch torchvision diffusers pillow

   # For GUI support:
   # tkinter is usually included with Python
   # If not available, install python-tk (Linux) or reinstall Python with tkinter
   ```

4. **Launch the application**:

   ```bash
   # GUI version
   python image_editor_gui.py

   # Command line version
   python main.py
   ```

## 📖 Usage Guide

### 🖥️ Graphical User Interface (GUI)

#### Getting Started

1. **Launch the GUI**:

   ```bash
   python image_editor_gui.py
   # or
   python run_gui.py
   ```

2. **Wait for pipeline loading**: The application will automatically download and load the Qwen model on first run (this may take a few minutes).

3. **Load an image**: Click "📂 Browse Image" and select your input image.

4. **Enter your prompt**: Describe the changes you want to make in the text box.

5. **Adjust settings** (optional):

   - **Inference Steps** (1-n): More steps = higher quality but slower (default: 50)
   - **CFG Scale** (1.0-20.0): Higher values = stronger adherence to prompt (default: 4.0)
   - **Negative Prompt**: Describe what you DON'T want in the image
   - **Seed**: Set a specific seed for reproducible results (default: 0)

6. **Edit the image**: Click "🎨 Edit Image" and wait for processing.

7. **Save your result**: Click "💾 Save Image" to save the edited image.

#### Example Prompts

- `"make him wear cool gaming headphones"`
- `"add sunglasses and a hat"`
- `"change the background to a beach scene"`
- `"make the person smile"`
- `"add colorful flowers in the foreground"`

### 💻 Command Line Interface (CLI)

#### Basic Usage

```bash
python main.py [input_image] [prompt] [output_image]
```

#### Examples

```bash
# Basic usage with default settings
python main.py input.png "make him wear cool gaming headphones" output.png

# Use without arguments (uses default files)
python main.py
```

#### Advanced Usage

The CLI version uses predefined settings optimized for quality and speed. For more control, use the GUI version.

## ⚙️ Configuration Options

### Model Parameters

| Parameter           | Description                                       | Range         | Default |
| ------------------- | ------------------------------------------------- | ------------- | ------- |
| **CFG Scale**       | Controls how closely the model follows the prompt | 1.0 - 20.0    | 4.0     |
| **Inference Steps** | Number of denoising steps (quality vs speed)      | 1 - 50        | 5       |
| **Seed**            | Random seed for reproducible results              | 0 - 999999999 | 0       |
| **Negative Prompt** | Things to avoid in the generated image            | Text          | ""      |

### Device Selection

The application automatically detects and uses the best available device:

- 🔥 **Apple Silicon (MPS)**: M1/M2 Mac GPUs
- ⚡ **CUDA**: NVIDIA GPUs
- 🐌 **CPU**: Fallback option (slower)

## 🔧 Troubleshooting

### Common Issues

#### 1. **"Pipeline loading failed" error**

```bash
# Solution: Ensure you have internet connection for initial model download
# The model (~2GB) is downloaded to your Hugging Face cache
```

#### 2. **Out of memory errors**

```bash
# Solutions:
# - Use fewer inference steps (try 3-5 instead of 10+)
# - Use smaller input images (resize to 512x512 or 768x768)
# - Close other applications to free up RAM/VRAM
```

#### 3. **Tkinter not found (Linux)**

```bash
# Ubuntu/Debian:
sudo apt-get install python3-tk

# Fedora:
sudo dnf install tkinter
```

#### 4. **Slow processing on CPU**

```bash
# This is normal - the model is optimized for GPU
# Consider using fewer inference steps or smaller images
# GPU acceleration will significantly improve speed
```

### Performance Tips

- 🎯 **Use clear, specific prompts** for better results
- 📏 **Optimal image size**: 512x512 to 1024x1024 pixels
- ⚡ **GPU recommended**: 6GB+ VRAM for smooth operation
- 🔄 **Batch processing**: Use the GUI to edit multiple images efficiently

## 📁 Project Structure

```
qwen-image-edit/
├── main.py                 # Command-line interface
├── image_editor_gui.py     # Graphical user interface
├── run_gui.py             # GUI launcher with dependency checking
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── .gitignore            # Git ignore rules
└── examples/             # Example images and outputs (optional)
```

## 🙏 Acknowledgments

- **Qwen Team**: For the amazing Qwen Image Edit model
- **Hugging Face**: For the diffusers library and model hosting
- **Community**: For testing, feedback, and contributions

## 🆘 Support

If you encounter issues or have questions:

1. 📚 Check this README for solutions
2. 🐛 Search existing issues on GitHub
3. 💬 Create a new issue with:
   - Your operating system
   - Python version
   - Error messages (if any)
   - Steps to reproduce the problem

---
