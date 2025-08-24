#!/usr/bin/env python3
"""
Simple launcher script for the Qwen Image Editor GUI.
This script ensures all dependencies are available and launches the GUI.
"""

import sys
import subprocess
import importlib

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'PIL',
        'torch', 
        'diffusers',
        'tkinter'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                importlib.import_module('PIL')
            elif package == 'tkinter':
                importlib.import_module('tkinter')
            else:
                importlib.import_module(package)
        except ImportError:
            missing_packages.append(package)
    
    return missing_packages

def main():
    print("🖼️  Qwen Image Editor GUI Launcher")
    print("=" * 40)
    
    # Check dependencies
    print("Checking dependencies...")
    missing = check_dependencies()
    
    if missing:
        print(f"❌ Missing dependencies: {', '.join(missing)}")
        print("\nPlease install missing packages using:")
        if 'torch' in missing:
            print("  pip install torch torchvision")
        if 'diffusers' in missing:
            print("  pip install diffusers")
        if 'PIL' in missing:
            print("  pip install Pillow")
        return 1
    
    print("✅ All dependencies found!")
    
    # Launch GUI
    print("\nLaunching Qwen Image Editor GUI...")
    try:
        from image_editor_gui import main as gui_main
        gui_main()
    except Exception as e:
        print(f"❌ Failed to launch GUI: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())