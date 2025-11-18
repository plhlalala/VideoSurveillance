#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple Video/Image Search Demo
A minimal Gradio interface for browsing and displaying images
"""

import gradio as gr
import os
from PIL import Image
import glob

def print_hello_world():
    """Print hello world"""
    print("hello world")
    return "hello world"

def load_image_from_directory(image_path):
    """Load and display image from the same directory"""
    if image_path is None:
        return None, "No image selected"
    
    try:
        # If it's already a PIL Image, return it
        if isinstance(image_path, Image.Image):
            print("hello world")
            return image_path, f"Image loaded successfully"
        
        # If it's a file path, open it
        if os.path.exists(image_path):
            img = Image.open(image_path)
            print("hello world")
            return img, f"Image loaded: {os.path.basename(image_path)}"
        else:
            return None, f"Image not found: {image_path}"
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, f"Error: {str(e)}"

def get_image_files():
    """Get all image files from stanford_40_actions directory"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    stanford_dir = os.path.join(current_dir, "stanford_40_actions")
    
    if not os.path.exists(stanford_dir):
        print(f"Warning: Directory {stanford_dir} not found")
        return []
    
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(stanford_dir, ext)))
        image_files.extend(glob.glob(os.path.join(stanford_dir, ext.upper())))
    return sorted(image_files)

def create_interface():
    """Create Gradio interface"""
    
    # Get available images from stanford_40_actions directory
    image_files = get_image_files()
    
    # Automatically load the first image
    default_image = None
    default_status = "No images found"
    if image_files:
        first_image_path = image_files[0]
        try:
            default_image = Image.open(first_image_path)
            default_status = f"Auto-loaded: {os.path.basename(first_image_path)}"
            print("hello world")
        except Exception as e:
            default_status = f"Error loading image: {str(e)}"
    
    with gr.Blocks(
        title="Simple Image Browser",
        theme=gr.themes.Soft()
    ) as interface:
        
        gr.Markdown(
            """
            # Simple Image Browser
            
            Automatically displays images from stanford_40_actions directory.
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                # Image selector dropdown
                if image_files:
                    image_dropdown = gr.Dropdown(
                        choices=[os.path.basename(f) for f in image_files],
                        label="Select Image",
                        value=os.path.basename(image_files[0]) if image_files else None
                    )
                else:
                    image_dropdown = gr.Dropdown(
                        choices=[],
                        label="Select Image",
                        value=None
                    )
                    gr.Markdown("⚠️ No image files found in stanford_40_actions directory")
                
                # Status output
                status_text = gr.Textbox(
                    label="Status",
                    interactive=False,
                    value=default_status
                )
            
            with gr.Column(scale=2):
                # Image display
                image_display = gr.Image(
                    label="Image Preview",
                    type="pil",
                    height=600,
                    value=default_image
                )
        
        # Event bindings
        def on_dropdown_select(filename):
            if filename and image_files:
                # Find the full path
                full_path = next((f for f in image_files if os.path.basename(f) == filename), None)
                if full_path:
                    print("hello world")
                    img, status = load_image_from_directory(full_path)
                    return img, status
            return None, "No image selected"
        
        image_dropdown.change(
            fn=on_dropdown_select,
            inputs=[image_dropdown],
            outputs=[image_display, status_text]
        )
    
    return interface

def main():
    """Main function"""
    print("Starting simple image browser...")
    print("hello world")
    
    interface = create_interface()
    
    # Launch with share=True to create a shareable link
    interface.launch(
        server_name="137.189.88.116",
        share=True,
        show_error=True,
        quiet=False,
        inbrowser=True,
        favicon_path=None
    )

if __name__ == "__main__":
    main()

