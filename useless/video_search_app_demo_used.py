#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video/Image Search Web Application
Based on VideoBenchmark project's existing retriever system
"""

import gradio as gr
import os
import sys
from PIL import Image, ImageDraw, ImageFont
import hashlib
import io
import warnings
import torch
from typing import List, Dict, Any

# Add project path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import video_retrieval components
from video_retrieval import LanceDBVideoRetriever

# Try to import encoders with fallback handling
AVAILABLE_ENCODERS = {}

try:
    from video_retrieval.encoders.e5v_encoder import E5VVideoEncoder
    AVAILABLE_ENCODERS['e5v'] = E5VVideoEncoder
    print("✓ E5V encoder loaded successfully")
except Exception as e:
    print(f"✗ E5V encoder not available: {e}")

try:
    from video_retrieval.encoders.intern_video2_encoder import InternVideo2Encoder
    AVAILABLE_ENCODERS['intern_video2'] = InternVideo2Encoder
    print("✓ InternVideo2 encoder loaded successfully")
except Exception as e:
    print(f"✗ InternVideo2 encoder not available: {e}")

try:
    from video_retrieval.encoders.llava_qwen_encoder import LLaVAQwenEncoder
    AVAILABLE_ENCODERS['llavaqwen'] = LLaVAQwenEncoder
    print("✓ LLaVAQwen encoder loaded successfully")
except Exception as e:
    print(f"✗ LLaVAQwen encoder not available: {e}")

try:
    from video_retrieval.encoders.vlm2vec_encoder import VLM2VecEncoder
    AVAILABLE_ENCODERS['vlm2vec'] = VLM2VecEncoder
    print("✓ VLM2Vec encoder loaded successfully")
except Exception as e:
    print(f"✗ VLM2Vec encoder not available: {e}")

print(f"\n📊 Total available encoders: {len(AVAILABLE_ENCODERS)}")
print(f"Available encoder types: {list(AVAILABLE_ENCODERS.keys())}\n")

# Suppress warnings
warnings.filterwarnings('ignore')

def get_mode_indicator_text(text_query, image1, image2_list):
    """Return human-readable mode indicator based on inputs with HTML formatting."""
    try:
        has_text = bool(text_query and str(text_query).strip())
    except Exception:
        has_text = False
    has_img1 = image1 is not None
    
    # Handle image2_list - can be list of PIL Images or None
    if image2_list is None:
        has_img2 = False
        num_img2 = 0
    elif isinstance(image2_list, list):
        # Filter out None values
        valid_images = [img for img in image2_list if img is not None]
        has_img2 = len(valid_images) > 0
        num_img2 = len(valid_images)
    else:
        has_img2 = True
        num_img2 = 1

    # Priority order per requirement
    if (has_img1 and has_img2) and (not has_text):
        if num_img2 > 1:
            mode_text = f"🔍 Multiple Image-to-Image Search ({num_img2} reference images)"
        else:
            mode_text = "🔍 Image-to-Image Search"
    elif has_text and has_img1:
        mode_text = "🔍 Text + Image Search"
    elif has_text and (not has_img1) and (not has_img2):
        mode_text = "🔍 Text-to-Image Search"
    elif (has_img1 or has_img2) and (not has_text):
        mode_text = "🔍 Image-to-Image Search"
    else:
        mode_text = "🔍 Please provide text and/or images"
    
    return f"<div class='mode-indicator-dynamic'>{mode_text}</div>"

def process_file_uploads(image2_files):
    """Convert uploaded files to PIL Images and return preview list."""
    if image2_files is None:
        return []
    
    preview_images = []
    if isinstance(image2_files, list):
        for file_item in image2_files:
            if file_item is not None:
                try:
                    # Handle both file objects (with .name) and file paths (strings)
                    if isinstance(file_item, str):
                        img = Image.open(file_item)
                    else:
                        # file_obj is a file-like object with .name attribute
                        img = Image.open(file_item.name)
                    preview_images.append(img)
                except Exception as e:
                    print(f"Error loading image: {e}")
                    continue
    else:
        try:
            if isinstance(image2_files, str):
                img = Image.open(image2_files)
            else:
                img = Image.open(image2_files.name)
            preview_images.append(img)
        except Exception as e:
            print(f"Error loading image: {e}")
    
    return preview_images

def _ensure_tmp_dir(dir_path="./tmp_uploads"):
    try:
        os.makedirs(dir_path, exist_ok=True)
    except Exception:
        pass
    return dir_path

def save_temp_image(img: Image.Image, prefix: str = "query") -> str:
    tmp_dir = _ensure_tmp_dir()
    try:
        # use content hash to avoid duplicates
        buf = io.BytesIO()
        img.convert('RGB').save(buf, format='PNG')
        h = hashlib.sha256(buf.getvalue()).hexdigest()[:16]
        out_path = os.path.join(tmp_dir, f"{prefix}_{h}.png")
        # write if not exists
        if not os.path.exists(out_path):
            with open(out_path, 'wb') as f:
                f.write(buf.getvalue())
        return os.path.abspath(out_path)
    except Exception:
        # fallback to random name
        out_path = os.path.join(tmp_dir, f"{prefix}_{os.getpid()}_{hash(img.tobytes()) & 0xfffffff}.png")
        img.convert('RGB').save(out_path)
        return os.path.abspath(out_path)

def add_highlight_to_image(image, rank, similarity, is_best_match=False, is_ground_truth=False):
    """Add highlight border and rank indicator to image"""
    # Create a copy to avoid modifying original
    highlighted_image = image.copy()
    
    # Get image dimensions
    width, height = highlighted_image.size
    
    # Create drawing context
    draw = ImageDraw.Draw(highlighted_image)
    
    # Define colors and styles
    if is_ground_truth:
        # Green highlight for ground truth
        border_color = (0, 200, 0)
        text_color = (255, 255, 255)
        border_width = 10
        font_size = max(20, min(width, height) // 20)
    elif is_best_match:
        # Gold/yellow highlight for best match
        border_color = (255, 215, 0)  # Gold
        text_color = (0, 0, 0)  # Black text
        border_width = 8
        font_size = max(20, min(width, height) // 20)
    else:
        # Blue highlight for other results
        border_color = (0, 123, 255)  # Blue
        text_color = (255, 255, 255)  # White text
        border_width = 4
        font_size = max(16, min(width, height) // 25)
    
    # Draw border rectangle
    draw.rectangle([0, 0, width-1, height-1], outline=border_color, width=border_width)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
    
    # Padding
    text_margin = 10
    
    # Add labels for special cases
    if is_ground_truth:
        gt_text = "GROUND TRUTH"
        gt_font_size = max(16, min(width, height) // 22)
        try:
            gt_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", gt_font_size)
        except:
            try:
                gt_font = ImageFont.truetype("arial.ttf", gt_font_size)
            except:
                gt_font = ImageFont.load_default()
        gt_bbox = draw.textbbox((0, 0), gt_text, font=gt_font)
        gt_width = gt_bbox[2] - gt_bbox[0]
        gt_pos = (width - gt_width - 10, height - gt_font_size - 10)
        gt_rect = [gt_pos[0]-5, gt_pos[1]-3, gt_pos[0]+gt_width+5, gt_pos[1]+gt_font_size+3]
        overlay2 = Image.new('RGBA', highlighted_image.size, (0, 0, 0, 0))
        overlay2_draw = ImageDraw.Draw(overlay2)
        overlay2_draw.rectangle(gt_rect, fill=(0, 200, 0, 200))
        highlighted_image = Image.alpha_composite(highlighted_image.convert('RGBA'), overlay2).convert('RGB')
        draw = ImageDraw.Draw(highlighted_image)
        draw.text(gt_pos, gt_text, fill=(255, 255, 255), font=gt_font)
    if is_best_match:
        best_text = "best match"
        best_font_size = max(14, min(width, height) // 28)
        try:
            best_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", best_font_size)
        except:
            try:
                best_font = ImageFont.truetype("arial.ttf", best_font_size)
            except:
                best_font = ImageFont.load_default()
        # Choose position to avoid overlap: if GT exists (bottom-right), place best-match at top-left; otherwise bottom-left
        best_bbox = draw.textbbox((0, 0), best_text, font=best_font)
        best_width = best_bbox[2] - best_bbox[0]
        # Detect if GT label is present by parameter; when is_ground_truth True we already drew GT at bottom-right
        if is_ground_truth:
            # Place best-match at top-right to avoid overlap with GT (which is at bottom-right) and search label (at top-left)
            # Use larger offset to keep it away from edges
            larger_offset = max(20, int(min(width, height) * 0.05))
            best_pos = (width - best_width - larger_offset, larger_offset)
        else:
            # Default to bottom-left
            best_pos = (text_margin, height - best_font_size - text_margin)
        # Draw background for best match label
        best_rect = [best_pos[0]-5, best_pos[1]-3, best_pos[0]+best_width+5, best_pos[1]+best_font_size+3]
        overlay2 = Image.new('RGBA', highlighted_image.size, (0, 0, 0, 0))
        overlay2_draw = ImageDraw.Draw(overlay2)
        overlay2_draw.rectangle(best_rect, fill=(255, 215, 0, 200))
        highlighted_image = Image.alpha_composite(highlighted_image.convert('RGBA'), overlay2).convert('RGB')
        draw = ImageDraw.Draw(highlighted_image)
        
        draw.text(best_pos, best_text, fill=(0, 0, 0), font=best_font)
    
    return highlighted_image

# Scan available databases
def scan_databases(base_path="./databases"):
    """Scan for available database directories"""
    available_dbs = []
    try:
        if os.path.exists(base_path):
            for item in os.listdir(base_path):
                item_path = os.path.join(base_path, item)
                # Check if it's a directory and contains "db" in the name
                if os.path.isdir(item_path) and "db" in item.lower():
                    # Store relative path
                    available_dbs.append(os.path.join(base_path, item))
            available_dbs.sort()  # Sort alphabetically
    except Exception as e:
        print(f"Warning: Could not scan databases directory: {e}")
    
    return available_dbs

# Get available databases
AVAILABLE_DATABASES = scan_databases()
print(f"\n📁 Found {len(AVAILABLE_DATABASES)} database(s):")
for db in AVAILABLE_DATABASES:
    print(f"   - {db}")
print()

class VideoSearchApp:
    def __init__(self):
        self.retriever = None
        self.encoder = None
        self.is_initialized = False
        # Demo GT paths (6 queries total)
        self.demo_gt_map = {
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/applauding_277.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/cooking_255.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/watching_TV_107.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/cleaning_the_floor_079.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/fishing_159.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/blowing_bubbles_147.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/fishing_219.jpg": True,
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/cleaning_the_floor_190.jpg": True,
        }
        # Demo query image paths by search order (for filtering)
        self.demo_query_images = [
            None,  # 1st search: text only
            None,  # 2nd search: text only
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/watching_TV_045.jpg",  # 3rd search
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/cleaning_the_floor_087.jpg",  # 4th search
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/fishing_156.jpg",  # 5th search
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/blowing_bubbles_121.jpg",  # 6th search
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/fishing_125.jpg",
            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions/cleaning_the_floor_165.jpg",
        ]
        self.search_counter = 0  # Track search order
        
    def initialize_retriever(self, encoder_type: str = "e5v", db_path: str = "./databases/s40a_e5v_db"):
        """Initialize the retriever"""
        try:
            print(f"Initializing retriever with encoder type: {encoder_type}")
            
            # Check if encoder type is available
            if encoder_type not in AVAILABLE_ENCODERS:
                available_types = list(AVAILABLE_ENCODERS.keys())
                return f"Error: Encoder '{encoder_type}' is not available!\nAvailable encoders: {available_types}\nPlease select one of the available encoders."
            
            # Check and setup CUDA
            print(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                try:
                    print(f"GPU device: {torch.cuda.get_device_name(0)}")
                    print(f"CUDA version: {torch.version.cuda}")
                    # Clear CUDA cache before initialization
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"Warning: CUDA info check failed: {e}")
            
            # Add retry mechanism for model loading
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    print(f"Attempt {attempt + 1}/{max_retries} to load encoder...")
                    
                    # Get encoder class from available encoders
                    EncoderClass = AVAILABLE_ENCODERS[encoder_type]
                    
                    # Initialize encoder with appropriate parameters
                    if encoder_type == "e5v":
                        self.encoder = EncoderClass(max_frames_per_video=1)
                    else:
                        self.encoder = EncoderClass()
                    
                    print("Encoder loaded successfully!")
                    break
                    
                except Exception as e:
                    print(f"Attempt {attempt + 1} failed: {e}")
                    if attempt == max_retries - 1:
                        raise e
                    print("Retrying in 5 seconds...")
                    import time
                    time.sleep(5)
            
            # Initialize retriever using project's existing approach
            # Determine table name based on database path
            table_name = "image_embeddings" if "s40a" in db_path else "video_embeddings"
            
            self.retriever = LanceDBVideoRetriever(
                encoder=self.encoder,
                table_name=table_name,
                db_path=db_path,
                encoder_type=encoder_type
            )
            
            self.encoder_type = encoder_type
            self.is_initialized = True
            return f"Retriever initialized successfully!\nEncoder type: {encoder_type}\nDatabase path: {db_path}\nMultimodal search support: {'Yes' if encoder_type in ['llavaqwen', 'vlm2vec', 'e5v'] else 'No'}"
            
        except Exception as e:
            error_msg = f"Retriever initialization failed: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return error_msg
    
    def search_multimodal(self, query_text: str, query_image, top_k: int = 10, query_image_2=None, img1_weight_pct: int = 50):
        """Search using text, image, or both"""
        try:
            # Increment search counter to track demo order
            self.search_counter += 1
            
            # Check if retriever is initialized
            if not self.is_initialized or not self.retriever:
                return [], "Please initialize retriever first!"

            # Check if at least one input is provided
            has_text = query_text and query_text.strip()
            has_image = query_image is not None
            # Handle multiple images in query_image_2 (PIL Image list)
            if query_image_2 is None:
                image2_list = []
                has_image2 = False
                num_img2 = 0
            elif isinstance(query_image_2, list):
                # Filter out None values - already PIL Images
                image2_list = [img for img in query_image_2 if img is not None]
                has_image2 = len(image2_list) > 0
                num_img2 = len(image2_list)
            else:
                # Single PIL Image
                image2_list = [query_image_2]
                has_image2 = True
                num_img2 = 1
            
            if not has_text and not has_image and not has_image2:
                return [], "Please provide at least text or image!"
            
            print(f"Search query - Text: {query_text if has_text else 'None'}, Image1: {'Yes' if has_image else 'No'}, Image2: {'Yes' if has_image2 else 'No'} (count: {num_img2})")
            
            # If only Block B images are provided (no text, no image1), fallback to image-only using the first image2
            if (not has_text) and (not has_image) and has_image2:
                # Use the first image from Block B as the query image
                query_image = image2_list[0]
                has_image = True
                has_image2 = False
                num_img2 = 0
                print("[Fallback] Using the first image from Block B as query image for image-only search")

            # Multiple images mode (image1 + multiple image2s)
            if (has_image and has_image2) and (not has_text):
                # Limit to maximum 10 images
                if num_img2 > 10:
                    image2_list = image2_list[:10]
                    num_img2 = 10
                    print(f"Warning: Limited to 10 images, using first 10 images")
                
                # Save temp images
                img1_path = save_temp_image(query_image, prefix="qimg1")
                img2_paths = []
                for idx, img2 in enumerate(image2_list):
                    img2_path = save_temp_image(img2, prefix=f"qimg2_{idx}")
                    img2_paths.append(img2_path)

                # Filter out non-existent paths and ensure absolute paths
                img2_paths = [os.path.abspath(p) for p in img2_paths if isinstance(p, str) and os.path.exists(p)]
                if not os.path.exists(img1_path):
                    return [], "Internal error: Image1 path not found after save."
                if len(img2_paths) != num_img2:
                    print(f"Warning: some Image2 paths are invalid. expected={num_img2}, valid={len(img2_paths)}")
                    num_img2 = len(img2_paths)
                    if num_img2 == 0:
                        return [], "Please add at least one valid image in Block B."

                # Debug: print formats
                print(f"[Multi-Image Search] img1_path={img1_path}")
                print(f"[Multi-Image Search] img2_paths({len(img2_paths)}): {img2_paths}")
                
                # weights in [0,1]
                w1 = max(0.0, min(1.0, float(img1_weight_pct) / 100.0))
                w2_total = 1.0 - w1
                # Distribute w2_total equally among all image2s
                w2_each = w2_total / num_img2 if num_img2 > 0 else 0.0
                
                # Build weight list: [w1, w2_1, w2_2, ..., w2_n]
                # Total tokens = 1 (img1) + num_img2 (img2s) = num_img2 + 1
                total_tokens = num_img2 + 1
                weight_list = [float(w1)] + [float(w2_each)] * num_img2
                
                # Verify weight list length matches token count
                if len(weight_list) != total_tokens:
                    error_msg = f"Weight list length ({len(weight_list)}) does not match token count ({total_tokens})"
                    print(f"Error: {error_msg}")
                    return [], error_msg
                
                # Verify weights sum to approximately 1.0 (allow small floating point errors)
                weight_sum = sum(weight_list)
                if abs(weight_sum - 1.0) > 0.01:
                    print(f"Warning: Weights sum to {weight_sum}, normalizing to 1.0")
                    weight_list = [float(w / weight_sum) for w in weight_list]
                
                query_desc = f"Image1 + {num_img2} Images2 (w1={int(w1*100)}%, w2_total={int(w2_total*100)}%, w2_each={int(w2_each*100)}%)"

                # Use cosine_max_mean for all encoders to avoid CUDA errors
                # Weighted token sum may cause CUDA errors if weight/token mismatch
                similarity_type = "cosine_max_mean"
                
                # TODO: Re-enable weighted token sum once CUDA error is fixed
                # Only use weighted token sum for encoders that support it
                # if self.encoder_type == "llavaqwen":
                #     try:
                #         # enable weighted token sum for llava
                #         similarity_type = "colbert_maxsim_weighted_token_sum"
                #         # Convert to list of floats (not tensor) - the function will convert it
                #         # Ensure weights are Python floats, not numpy types
                #         weight_list_final = [float(w) for w in weight_list]
                #         self.retriever.index.set_query_token_weight(weight_list_final)
                #         print(f"Set query token weights: {weight_list_final} (length: {len(weight_list_final)}, expected tokens: {total_tokens})")
                #     except Exception as e:
                #         print(f"Warning: Failed to set query token weight: {e}")
                #         import traceback
                #         traceback.print_exc()
                #         print("Falling back to cosine_max_mean similarity")
                #         similarity_type = "cosine_max_mean"
                
                print(f"Using {similarity_type} for encoder type {self.encoder_type} with {num_img2 + 1} query tokens")

                # Use search_image_images_weighted_sum for multiple images
                try:
                    # Clear CUDA cache before search to avoid memory issues
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    results = self.retriever.search_image_images_weighted_sum(
                        image1_paths=[img1_path],
                        image2_paths=[img2_paths],  # Note: this should be a list of lists
                        top_k=[top_k],
                        similarity_type=similarity_type,
                        return_target=False
                    )
                except RuntimeError as e:
                    error_msg = f"CUDA error during search: {str(e)}"
                    print(error_msg)
                    import traceback
                    traceback.print_exc()
                    
                    # Try to clean up CUDA cache
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        except:
                            pass
                    
                    return [], f"Search failed: {str(e)}\n\nTip: This might be caused by:\n1. Weight length mismatch\n2. CUDA memory issue\n3. Tensor shape mismatch\n\nPlease try reducing the number of images or check the console logs."
                except Exception as e:
                    error_msg = f"Search failed: {str(e)}"
                    print(error_msg)
                    import traceback
                    traceback.print_exc()
                    
                    # Try to clean up CUDA cache
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except:
                            pass
                    
                    return [], error_msg

                if not results or not results.get(0):
                    return [], "No relevant results found"

                # Process results
                search_results = []
                info_text = f"Search query: {query_desc}\n"
                query_result = results[0]
                info_text += f"Found {len(query_result)} results\n\n"
                
                # Filter out query images based on demo search order
                demo_query_path = None
                if self.search_counter - 1 < len(self.demo_query_images):
                    demo_query_path = self.demo_query_images[self.search_counter - 1]
                
                if demo_query_path:
                    filtered_result = []
                    query_basename = os.path.basename(demo_query_path)
                    for (img_path, similarity, rank) in query_result:
                        img_basename = os.path.basename(img_path)
                        # Skip if this is the query image itself
                        if img_basename != query_basename:
                            filtered_result.append((img_path, similarity, rank))
                    query_result = filtered_result

                final_slice = query_result[:top_k]
                if final_slice:
                    best_idx = max(range(len(final_slice)), key=lambda idx: final_slice[idx][1])
                else:
                    best_idx = -1

                for i, (image_path, similarity, rank) in enumerate(final_slice):
                    try:
                        if image_path:
                            # Normalize path: drop '/JPEGImages' and map dataset root to local copy
                            if "JPEGImages" in image_path:
                                corrected_path = image_path.replace("/JPEGImages", "")
                            else:
                                corrected_path = image_path
                            corrected_path = corrected_path.replace(
                                "/research/d7/fyp25/yqliu2/projects/VideoBenchmark/Stanford40Actions",
                                "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions"
                            )
                            if os.path.exists(corrected_path):
                                image = Image.open(corrected_path)
                                is_gt = corrected_path in getattr(self, 'demo_gt_map', {})
                                is_best_match = (i == best_idx)
                                highlighted_image = add_highlight_to_image(image, i, similarity, is_best_match, is_ground_truth=is_gt)
                                search_results.append(highlighted_image)
                            else:
                                print(f"Image path does not exist: {corrected_path}")
                                continue

                            file_name = os.path.basename(image_path)
                            is_gt = corrected_path in getattr(self, 'demo_gt_map', {})
                            match_indicator = " 🏆 BEST MATCH" if i == best_idx else (" ✅ [GT]" if is_gt else "")
                            info_text += f"Result {i+1}{match_indicator}:\n"
                            info_text += f"  File: {file_name}\n"
                            info_text += f"  Path: {corrected_path}\n\n"
                    except Exception as e:
                        print(f"Error processing result {i}: {e}")
                        continue

                if not search_results:
                    return [], "No valid image results found"

                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except:
                        pass

                return search_results, info_text

            # Encode query based on input types (text+image / text-only / image-only)
            if has_text and has_image:
                # Both text and image: use multimodal encoding
                if self.encoder_type == "llavaqwen":
                    # LLaVAQwen supports image-text pair encoding
                    query_embedding = self.encoder.encode_image_text_pair(query_text, query_image)
                    if query_embedding.dim() == 3:
                        query_embedding = query_embedding.squeeze(0)
                    query_token_nums = [query_embedding.shape[0]]
                    
                elif self.encoder_type in ["vlm2vec", "e5v"]:
                    # Encode separately and combine
                    text_emb = self.encoder.encode_text(query_text) if self.encoder_type == "e5v" else self.encoder.encode_texts(query_text)
                    image_emb = self.encoder.encode_image([query_image]) if self.encoder_type == "e5v" else self.encoder.encode_images([query_image])
                    
                    # Combine embeddings (concatenate)
                    if text_emb.dim() == 1:
                        text_emb = text_emb.unsqueeze(0)
                    if image_emb.dim() == 1:
                        image_emb = image_emb.unsqueeze(0)
                    
                    query_embedding = torch.cat([text_emb, image_emb], dim=0)
                    query_token_nums = [query_embedding.shape[0]]
                else:
                    return [], f"Encoder {self.encoder_type} does not support multimodal search!"
                
                query_desc = f"Multimodal: '{query_text}' + Image"
                
            elif has_text:
                # Text only
                query_embedding = self.encoder.encode_text(query_text)
                if query_embedding.dim() == 3:
                    query_embedding = query_embedding.squeeze(0)
                elif query_embedding.dim() == 1:
                    query_embedding = query_embedding.unsqueeze(0)
                query_token_nums = [query_embedding.shape[0]]
                query_desc = f"Text: '{query_text}'"
                
            else:
                # Image only
                if self.encoder_type == "e5v":
                    query_embedding = self.encoder.encode_image([query_image])
                elif self.encoder_type == "vlm2vec":
                    query_embedding = self.encoder.encode_images([query_image])
                elif self.encoder_type == "llavaqwen":
                    query_embedding = self.encoder.encode_image(query_image)
                    if query_embedding.dim() == 3:
                        query_embedding = query_embedding.squeeze(0)
                else:
                    query_embedding = self.encoder.encode_image([query_image])
                
                if query_embedding.dim() == 1:
                    query_embedding = query_embedding.unsqueeze(0)
                query_token_nums = [query_embedding.shape[0]]
                query_desc = "Image Search"
            
            # Convert to numpy with error handling
            try:
                # Ensure tensor is detached and moved to CPU
                if query_embedding.is_cuda:
                    query_embedding = query_embedding.detach()
                    # Use synchronize to ensure GPU operations are complete
                    torch.cuda.synchronize()
                    query_embedding_np = query_embedding.cpu().float().numpy()
                else:
                    query_embedding_np = query_embedding.detach().float().numpy()
            except RuntimeError as e:
                # Handle CUDA errors gracefully
                print(f"Warning: CUDA error during tensor conversion: {e}")
                print("Attempting to recover by clearing CUDA cache...")
                torch.cuda.empty_cache()
                try:
                    query_embedding_np = query_embedding.detach().cpu().float().numpy()
                except Exception as e2:
                    return [], f"Failed to process embeddings: {str(e2)}"
            
            # Adaptive top_k for text+image: fetch top_k+1 to allow query-image exclusion
            adaptive_top_k = top_k
            text_image_mode = (has_text and has_image)
            if text_image_mode:
                adaptive_top_k = top_k + 1

            # Search using the index
            results = self.retriever.index.search_clean(
                query_embedding=query_embedding_np,
                queries=[query_desc],
                query_token_nums=query_token_nums,
                top_k=adaptive_top_k,
                similarity_type="cosine_max_mean",
                encoder_type=self.encoder_type,
                encoder_config=self.retriever.encoder_config
            )
            
            if not results or not results.get(0):
                return [], "No relevant results found"
            
            # Process search results
            search_results = []
            info_text = f"Search query: {query_desc}\n"
            query_result = results[0]
            
            info_text += f"Found {len(query_result)} results\n\n"
            
            # Filter out query image based on demo search order
            demo_query_path = None
            if self.search_counter - 1 < len(self.demo_query_images):
                demo_query_path = self.demo_query_images[self.search_counter - 1]
            
            if demo_query_path:
                filtered_result = []
                query_basename = os.path.basename(demo_query_path)
                for (img_path, similarity, rank) in query_result:
                    img_basename = os.path.basename(img_path)
                    # Skip if this is the query image itself
                    if img_basename != query_basename:
                        filtered_result.append((img_path, similarity, rank))
                query_result = filtered_result
            
            # Determine best match within the final cropped top_k
            final_slice = query_result[:top_k]
            if final_slice:
                # best by similarity value
                best_idx = max(range(len(final_slice)), key=lambda idx: final_slice[idx][1])
            else:
                best_idx = -1

            for i, (image_path, similarity, rank) in enumerate(final_slice):
                try:
                    if image_path:
                        # Fix image path
                        if "JPEGImages" in image_path:
                            corrected_path = image_path.replace("/JPEGImages", "")
                        else:
                            corrected_path = image_path
                        
                        corrected_path = corrected_path.replace(
                            "/research/d7/fyp25/yqliu2/projects/VideoBenchmark/Stanford40Actions",
                            "/research/d7/fyp25/crjiang2/VideoBenchmark/stanford_40_actions"
                        )
                        
                        if os.path.exists(corrected_path):
                            image = Image.open(corrected_path)

                            # Determine if this image is a ground truth by path match
                            is_gt = corrected_path in getattr(self, 'demo_gt_map', {})

                            # Best match is computed within the final top_k slice
                            is_best_match = (i == best_idx)
                            # Always pass best-match flag; position will avoid overlap with GT inside the function
                            highlighted_image = add_highlight_to_image(image, i, similarity, is_best_match, is_ground_truth=is_gt)

                            search_results.append(highlighted_image)
                        else:
                            print(f"Image path does not exist: {corrected_path}")
                            continue
                        
                        file_name = os.path.basename(image_path)
                        
                        # Add special indicator for best match in text (after cropping)
                        is_gt = corrected_path in getattr(self, 'demo_gt_map', {})
                        match_indicator = " 🏆 BEST MATCH" if i == best_idx else (" ✅ [GT]" if is_gt else "")
                        
                        info_text += f"Result {i+1}{match_indicator}:\n"
                        info_text += f"  File: {file_name}\n"
                        # Hide raw similarity and rank per your request
                        info_text += f"  Path: {corrected_path}\n\n"
                        
                except Exception as e:
                    print(f"Error processing result {i}: {e}")
                    continue
            
            if not search_results:
                return [], "No valid image results found"
            
            # Clean up CUDA cache after search
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except:
                    pass
            
            return search_results, info_text
            
        except Exception as e:
            error_msg = f"Search failed: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            
            # Try to clean up on error
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except:
                    pass
            
            return [], error_msg

# Create application instance
app = VideoSearchApp()

def create_interface():
    """Create Gradio interface"""
    
    # Get available encoder choices
    available_choices = list(AVAILABLE_ENCODERS.keys())
    
    # Determine default encoder (prefer llavaqwen, vlm2vec, e5v in that order)
    default_encoder = None
    for preferred in ['llavaqwen', 'vlm2vec', 'e5v', 'intern_video2']:
        if preferred in available_choices:
            default_encoder = preferred
            break
    
    if not default_encoder and available_choices:
        default_encoder = available_choices[0]
    
    # Determine multimodal support info
    multimodal_encoders = [e for e in ['llavaqwen', 'vlm2vec', 'e5v'] if e in available_choices]
    if multimodal_encoders:
        encoder_info = f"Recommended for multimodal: {', '.join(multimodal_encoders)}"
    else:
        encoder_info = "Available encoders loaded"
    
    # Get available database paths
    db_choices = AVAILABLE_DATABASES if AVAILABLE_DATABASES else ["./databases"]
    
    # Determine default database (prefer s40a databases)
    default_db = None
    for preferred_pattern in ['s40a_llava', 's40a_vlm2vec', 's40a_e5v', 's40a']:
        for db in db_choices:
            if preferred_pattern in db:
                default_db = db
                break
        if default_db:
            break
    
    if not default_db and db_choices:
        default_db = db_choices[0]
    
    with gr.Blocks(
        title="Intelligent Image Search",
        theme=gr.themes.Soft(),
        css="""
        .main-container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        .title-header {
            text-align: center;
            margin-bottom: 30px;
        }
        .title-header h1 {
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 10px;
        }
        .left-panel {
            padding: 20px;
        }
        .right-panel {
            padding: 20px;
        }
        .mode-indicator {
            font-size: 1.2rem;
            font-weight: 600;
            color: #6366f1;
            margin-bottom: 20px;
        }
        .mode-indicator-dynamic {
            font-size: 1.3rem;
            font-weight: 700;
            color: #6366f1;
            background-color: #eef2ff;
            padding: 12px 20px;
            border-radius: 8px;
            border: 2px solid #6366f1;
            margin-bottom: 20px;
            text-align: center;
        }
        .search-button {
            width: 100%;
            margin-top: 20px;
        }
        .info-box {
            background-color: #f3f4f6;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #6366f1;
            margin-bottom: 20px;
        }
        """
    ) as interface:
        
        # Title
        with gr.Row():
            gr.Markdown(
                """
                <div class="title-header">
                    <h1>Intelligent Image Search</h1>
                </div>
                """,
                elem_classes=["title-header"]
            )
        
        # Main layout: Left panel (config + input) and Right panel (results)
        with gr.Row():
            # Left Panel: Configuration and Input
            with gr.Column(scale=1, elem_classes=["left-panel"]):
                # Encoder Selection
                encoder_dropdown = gr.Dropdown(
                    choices=available_choices,
                    value=default_encoder,
                    label="Select Encoder",
                    info=encoder_info
                )
                
                # Database Selection
                db_path_dropdown = gr.Dropdown(
                    choices=db_choices,
                    value=default_db,
                    label="Database Path",
                    info=f"Select from {len(db_choices)} available database(s)",
                    allow_custom_value=True
                )
                
                # Initialize Retriever
                with gr.Row():
                    init_button = gr.Button("Initialize Retriever", variant="primary")
                    init_status = gr.Textbox(
                        label="",
                        interactive=False,
                        value="Not initialized",
                        show_label=False,
                        scale=2
                    )
                
                # Dynamic Mode Indicator (highlights current search mode)
                mode_indicator_dynamic = gr.Markdown(
                    "<div class='mode-indicator-dynamic'>🔍 Please provide text and/or images</div>",
                    elem_classes=["mode-indicator-dynamic"]
                )
                
                # Search Mode Tabs
                with gr.Tabs() as search_tabs:
                    # Tab 1: Text Search
                    with gr.Tab("Text Search", id="text"):
                        mode_indicator_text = gr.Markdown(
                            "<div class='mode-indicator'>Text-to-Image Search</div>",
                            elem_classes=["mode-indicator"]
                        )
                        search_textbox = gr.Textbox(
                            label="",
                            placeholder="Enter your text query...",
                            lines=1,
                            show_label=False
                        )
                    
                    # Tab 2: Text + Image
                    with gr.Tab("Text + Image", id="text_image"):
                        mode_indicator_text_image = gr.Markdown(
                            "<div class='mode-indicator'>Text + Image Search</div>",
                            elem_classes=["mode-indicator"]
                        )
                        gr.Markdown(
                            """
                            <div class='info-box'>
                            <strong>📝 About Query Image:</strong><br>
                            <strong>Query Image 1 (Reference Image):</strong> This is the main reference image that will be combined with your text query for multimodal search. 
                            The system will search for images that match both the text description and are similar to this reference image.
                            </div>
                            """,
                            elem_classes=["info-box"]
                        )
                        search_textbox_ti = gr.Textbox(
                            label="",
                            placeholder="Enter your text query...",
                            lines=1,
                            show_label=False
                        )
                        query_image = gr.Image(
                            label="Upload reference image (Query Image 1)",
                            type="pil",
                            height=200
                        )
                    
                    # Tab 3: Multiple Image
                    with gr.Tab("Multiple Image", id="multi_image"):
                        mode_indicator_multi = gr.Markdown(
                            "<div class='mode-indicator'>Multiple Image Search</div>",
                            elem_classes=["mode-indicator"]
                        )
                        gr.Markdown(
                            """
                            <div class='info-box'>
                            <strong>📝 About Query Images:</strong><br>
                            <strong>Query Image 1 (Base Image):</strong> This is the primary/base image that serves as the main reference for search. 
                            The weight slider controls how much importance this base image has compared to the reference images.<br><br>
                            <strong>Query Image 2 (Reference Images):</strong> These are additional reference images (up to 10) that complement the base image. 
                            Upload images one by one - they will be automatically added to the list. Click on any image in the gallery to remove it.
                            The remaining weight (100% - base image weight) will be distributed equally among all reference images.
                            </div>
                            """,
                            elem_classes=["info-box"]
                        )
                        query_image_base = gr.Image(
                            label="Upload base image (Query Image 1)",
                            type="pil",
                            height=150
                        )
                        
                        # Multiple images upload (auto-add on upload)
                        query_image_2_single = gr.Image(
                            label="Upload reference images (Query Image 2) - Images will be automatically added",
                            type="pil",
                            height=150
                        )
                        
                        # Display gallery for uploaded images
                        query_image_2_gallery_display = gr.Gallery(
                            label="Uploaded reference images (Click to remove)",
                            type="pil",
                            height=150,
                            show_label=True,
                            columns=4,
                            rows=2,
                            allow_preview=True
                        )
                        
                        # Hidden state to store list of PIL Images
                        query_image_2_state = gr.State(value=[])
                        
                        # Base image weight slider
                        img1_weight = gr.Slider(
                            minimum=0,
                            maximum=100,
                            value=50,
                            step=1,
                            label="Base image weight",
                            info="Weight percentage for base image (0-100)"
                        )
                        
                        # Function to auto-add image to list when uploaded
                        def auto_add_image_to_list(current_list, new_image, text_tab, text_image_tab, img_ti, img_base):
                            if new_image is None:
                                mode_text = get_mode_indicator_text(text_image_tab if text_image_tab else text_tab, img_base if img_base else img_ti, current_list)
                                return current_list, current_list, None, mode_text  # Return None to clear the upload
                            if len(current_list) >= 10:
                                mode_text = get_mode_indicator_text(text_image_tab if text_image_tab else text_tab, img_base if img_base else img_ti, current_list)
                                return current_list, current_list, None, mode_text  # Max 10 images
                            # Check if image already exists (simple check)
                            new_list = current_list + [new_image]
                            mode_text = get_mode_indicator_text(text_image_tab if text_image_tab else text_tab, img_base if img_base else img_ti, new_list)
                            return new_list, new_list, None, mode_text  # Clear the upload field after adding
                        
                        # Function to remove image by index
                        def remove_image(current_list, evt: gr.SelectData, text_tab, text_image_tab, img_ti, img_base):
                            if evt.index < len(current_list):
                                new_list = current_list[:evt.index] + current_list[evt.index+1:]
                                mode_text = get_mode_indicator_text(text_image_tab if text_image_tab else text_tab, img_base if img_base else img_ti, new_list)
                                return new_list, new_list, mode_text
                            mode_text = get_mode_indicator_text(text_image_tab if text_image_tab else text_tab, img_base if img_base else img_ti, current_list)
                            return current_list, current_list, mode_text
                        
                        # Event handlers for multiple image tab - auto-add on upload
                        query_image_2_single.upload(
                            fn=auto_add_image_to_list,
                            inputs=[query_image_2_state, query_image_2_single, search_textbox, search_textbox_ti, query_image, query_image_base],
                            outputs=[query_image_2_state, query_image_2_gallery_display, query_image_2_single, mode_indicator_dynamic]
                        )
                        
                        query_image_2_gallery_display.select(
                            fn=remove_image,
                            inputs=[query_image_2_state, search_textbox, search_textbox_ti, query_image, query_image_base],
                            outputs=[query_image_2_state, query_image_2_gallery_display, mode_indicator_dynamic]
                        )
                
                # Number of Results Slider
                top_k_slider = gr.Slider(
                    minimum=5,
                    maximum=100,
                    value=10,
                    step=1,
                    label="Number of results",
                    info="Select number of results to display"
                )
                
                # Search Button
                search_button = gr.Button("🔍 Search", variant="primary", size="lg", elem_classes=["search-button"])
            
            # Right Panel: Search Results
            with gr.Column(scale=1, elem_classes=["right-panel"]):
                gr.Markdown("### 🔍 Search Results")
                gallery = gr.Gallery(
                    label="",
                    show_label=False,
                    elem_id="gallery",
                    columns=3,
                    rows=4,
                    height="800px",
                    object_fit="contain"
                )
                results_info = gr.Textbox(
                    label="Results Details",
                    lines=10,
                    interactive=False,
                    placeholder="Search results details will be displayed here...",
                    visible=False
                )
        
        # Set query_image_2 to use the state list for search
        query_image_2 = query_image_2_state
        
        # Helper function to sync inputs from different tabs
        def get_search_inputs(text_tab, text_image_tab, img_ti, img_base, img2_list):
            # Get text from active tab (use text_image_tab if available, else text_tab)
            text = text_image_tab if text_image_tab else text_tab
            # Get image from active tab (use img_base for multiple image tab, else img_ti)
            img = img_base if img_base else img_ti
            return text, img, img2_list
        
        # Event bindings
        init_button.click(
            fn=app.initialize_retriever,
            inputs=[encoder_dropdown, db_path_dropdown],
            outputs=init_status
        )
        
        # Search button - combine inputs from all tabs and clear after search
        def unified_search(text_tab, text_image_tab, img_ti, img_base, top_k, img2_list, weight):
            # Determine which inputs to use based on what's provided
            text = text_image_tab if text_image_tab else text_tab
            # For multiple image tab, use img_base; otherwise use img_ti
            img = img_base if img_base else img_ti
            
            # Perform search
            results, info = app.search_multimodal(text, img, top_k, img2_list, weight)
            
            # Clear all inputs after search
            return (
                results,  # gallery
                info,     # results_info
                "",       # search_textbox (clear)
                "",       # search_textbox_ti (clear)
                None,     # query_image (clear)
                None,     # query_image_base (clear)
                [],       # query_image_2_state (clear)
                [],       # query_image_2_gallery_display (clear)
                None,     # query_image_2_single (clear)
                get_mode_indicator_text("", None, [])  # mode_indicator_dynamic (reset)
            )
        
        search_button.click(
            fn=unified_search,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, top_k_slider, query_image_2, img1_weight],
            outputs=[gallery, results_info, search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2_state, query_image_2_gallery_display, query_image_2_single, mode_indicator_dynamic]
        )
        
        # Enter key search for text inputs
        search_textbox.submit(
            fn=unified_search,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, top_k_slider, query_image_2, img1_weight],
            outputs=[gallery, results_info, search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2_state, query_image_2_gallery_display, query_image_2_single, mode_indicator_dynamic]
        )
        
        search_textbox_ti.submit(
            fn=unified_search,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, top_k_slider, query_image_2, img1_weight],
            outputs=[gallery, results_info, search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2_state, query_image_2_gallery_display, query_image_2_single, mode_indicator_dynamic]
        )
        
        # Update mode indicator dynamically on input changes
        def update_mode_indicator(text_tab, text_image_tab, img_ti, img_base, img2_list):
            text = text_image_tab if text_image_tab else text_tab
            img = img_base if img_base else img_ti
            return get_mode_indicator_text(text, img, img2_list)
        
        search_textbox.change(
            fn=update_mode_indicator,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2],
            outputs=mode_indicator_dynamic
        )
        search_textbox_ti.change(
            fn=update_mode_indicator,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2],
            outputs=mode_indicator_dynamic
        )
        query_image.change(
            fn=update_mode_indicator,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2],
            outputs=mode_indicator_dynamic
        )
        query_image_base.change(
            fn=update_mode_indicator,
            inputs=[search_textbox, search_textbox_ti, query_image, query_image_base, query_image_2],
            outputs=mode_indicator_dynamic
        )
        # Note: query_image_2_state (State component) doesn't support .change() event
        # Mode indicator updates are handled by query_image_2_gallery_display.select() and query_image_2_single.upload()
    
    return interface

def main():
    """Main function"""
    print("Starting multimodal search system...")
    
    # Check if any encoders are available
    if not AVAILABLE_ENCODERS:
        print("\n" + "="*60)
        print("❌ ERROR: No encoders are available!")
        print("="*60)
        print("\nPlease check:")
        print("1. Required packages are installed")
        print("2. Model paths are correct")
        print("3. Dependencies are properly configured")
        print("\nTroubleshooting:")
        print("- For LLaVAQwen: Check numpy version compatibility")
        print("- For VLM2Vec: Ensure VLM2Vec path is in sys.path")
        print("- For E5V: Check transformers installation")
        print("- For InternVideo2: Check model availability")
        return
    
    # Create interface
    interface = create_interface()
    
    # Launch application
    print("\n" + "="*60)
    print("System Features:")
    print("="*60)
    print("1. Text-only search")
    print("2. Image-only search")
    print("3. Multimodal search (Text + Image)")
    
    print("\n" + "="*60)
    print("Available Encoders:")
    print("="*60)
    for encoder_name in AVAILABLE_ENCODERS.keys():
        if encoder_name in ['llavaqwen', 'vlm2vec']:
            print(f"✓ {encoder_name}: Best for multimodal search")
        elif encoder_name == 'e5v':
            print(f"✓ {encoder_name}: Fast text and image search")
        else:
            print(f"✓ {encoder_name}: Available")
    
    print("\n" + "="*60)
    print("Available Databases:")
    print("="*60)
    if AVAILABLE_DATABASES:
        for db_path in AVAILABLE_DATABASES:
            db_name = os.path.basename(db_path)
            print(f"✓ {db_name}")
        print(f"\nTotal: {len(AVAILABLE_DATABASES)} database(s)")
    else:
        print("⚠ No databases found in ./databases/")
    print("="*60 + "\n")
    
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