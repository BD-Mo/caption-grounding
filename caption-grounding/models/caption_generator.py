"""
Image Caption Generation Module
Uses BLIP-2 model to generate detailed image descriptions

Features:
- Load pre-trained BLIP-2 model
- Generate detailed text descriptions of images
- GPU acceleration support
"""

import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import os


class CaptionGenerator:
    """
    Image Caption Generator
    
    Uses BLIP-2 model (Salesforce/blip2-opt-2.7b) to generate image captions
    """
    
    def __init__(self, model_name="Salesforce/blip2-opt-2.7b", device=None, cache_dir="./cache"):
        """
        Initialize caption generator
        
        Args:
            model_name (str): BLIP-2 model name
                Options:
                - "Salesforce/blip2-opt-2.7b" (default, 6GB VRAM)
                - "Salesforce/blip2-flan-t5-xl" (15GB VRAM, better quality)
            device (str): Device type ('cuda' or 'cpu'), None for auto-detection
            cache_dir (str): Model cache directory
        """
        print(f"[Caption Generator] Initializing...")
        print(f"  Model: {model_name}")
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"  Device: {self.device}")
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Load processor
        print(f"  [1/2] Loading Processor...")
        self.processor = Blip2Processor.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        
        # Load model
        print(f"  [2/2] Loading Model...")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            cache_dir=cache_dir
        ).to(self.device)
        
        self.model.eval()  # Set to evaluation mode
        
        print(f"[Caption Generator] ✓ Initialization complete\n")
    
    def generate_caption(self, image_input, max_new_tokens=50, num_beams=5):
        """
        Generate image caption
        
        Args:
            image_input: Image input
                - str: Image file path
                - PIL.Image: PIL Image object
            max_new_tokens (int): Maximum number of new tokens to generate
            num_beams (int): Number of beams for beam search
            
        Returns:
            str: Generated image caption
        """
        # Load image
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            image = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            image = image_input.convert("RGB")
        else:
            raise TypeError("image_input must be a file path (str) or PIL.Image object")
        
        # Prepare inputs (unconditional generation)
        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device, torch.float16 if self.device == "cuda" else torch.float32)
        
        # Generate caption
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                length_penalty=1.0,
                repetition_penalty=1.5
            )
        
        # Decode output
        caption = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0].strip()
        
        return caption
    
    def batch_generate_captions(self, image_inputs, **kwargs):
        """
        Generate captions for multiple images
        
        Args:
            image_inputs: List of image inputs (paths or PIL Images)
            **kwargs: Additional arguments for generate_caption
            
        Returns:
            list: List of generated captions
        """
        captions = []
        for image_input in image_inputs:
            caption = self.generate_caption(image_input, **kwargs)
            captions.append(caption)
        return captions


# ============================================================================
# Test Code
# ============================================================================

def create_test_images():
    """Create diverse test images for thorough testing"""
    from PIL import Image, ImageDraw
    
    os.makedirs("data", exist_ok=True)
    test_images = []
    
    # Test Image 1: Simple scene with shapes
    print("  Creating test image 1: Simple scene...")
    img1 = Image.new('RGB', (400, 300), color=(135, 206, 235))
    draw = ImageDraw.Draw(img1)
    
    # Sun
    draw.ellipse([50, 50, 100, 100], fill=(255, 255, 0))
    
    # Tree
    draw.rectangle([200, 150, 220, 250], fill=(139, 69, 19))
    draw.ellipse([170, 100, 250, 180], fill=(34, 139, 34))
    
    # House
    draw.rectangle([270, 180, 350, 250], fill=(255, 0, 0))
    draw.polygon([(270, 180), (310, 140), (350, 180)], fill=(139, 69, 19))
    
    path1 = "data/test_scene.jpg"
    img1.save(path1)
    test_images.append(path1)
    
    # Test Image 2: Abstract pattern
    print("  Creating test image 2: Abstract pattern...")
    img2 = Image.new('RGB', (300, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img2)
    
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for i in range(4):
        x = (i % 2) * 150
        y = (i // 2) * 150
        draw.rectangle([x, y, x+150, y+150], fill=colors[i])
    
    path2 = "data/test_abstract.jpg"
    img2.save(path2)
    test_images.append(path2)
    
    # Test Image 3: Gradient
    print("  Creating test image 3: Gradient...")
    img3 = Image.new('RGB', (300, 300))
    pixels = img3.load()
    for i in range(300):
        for j in range(300):
            pixels[i, j] = (int(i * 255 / 300), int(j * 255 / 300), 128)
    
    path3 = "data/test_gradient.jpg"
    img3.save(path3)
    test_images.append(path3)
    
    return test_images


def test_caption_generator():
    """Test Caption Generator functionality"""
    print("="*70)
    print("Testing Caption Generator")
    print("="*70)
    
    # Create test images
    print("\n[1] Creating test images...")
    try:
        test_images = create_test_images()
        print(f"✓ Created {len(test_images)} test images")
    except Exception as e:
        print(f"✗ Failed to create test images: {e}")
        return False
    
    # Initialize generator
    print("\n[2] Initializing Caption Generator...")
    try:
        generator = CaptionGenerator()
    except Exception as e:
        print(f"✗ Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test single caption generation
    print("\n[3] Testing single image caption generation...")
    try:
        caption = generator.generate_caption(test_images[0])
        print(f"\nImage: {test_images[0]}")
        print(f"Caption: {caption}")
    except Exception as e:
        print(f"✗ Single caption generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test batch caption generation
    print("\n[4] Testing batch caption generation...")
    try:
        captions = generator.batch_generate_captions(test_images)
        for img_path, caption in zip(test_images, captions):
            print(f"\n  Image: {os.path.basename(img_path)}")
            print(f"  Caption: {caption}")
    except Exception as e:
        print(f"✗ Batch caption generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test with different parameters
    print("\n[5] Testing with different generation parameters...")
    try:
        # Shorter caption
        short_caption = generator.generate_caption(
            test_images[0], 
            max_new_tokens=10, 
            num_beams=3
        )
        print(f"\n  Short caption (max_new_tokens=10):")
        print(f"    {short_caption}")
        
        # Longer, more detailed caption
        long_caption = generator.generate_caption(
            test_images[0], 
            max_new_tokens=100, 
            num_beams=8
        )
        print(f"\n  Detailed caption (max_new_tokens=100, num_beams=8):")
        print(f"    {long_caption}")
    except Exception as e:
        print(f"✗ Parameter testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test with real photos if available
    print("\n[6] Testing with real photos (if available)...")
    real_photos = [
        f for f in os.listdir("data") 
        if f.endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('test_')
    ]
    
    if real_photos:
        real_photo_path = os.path.join("data", real_photos[0])
        print(f"  Found real photo: {real_photos[0]}")
        try:
            real_caption = generator.generate_caption(real_photo_path)
            print(f"  Caption: {real_caption}")
        except Exception as e:
            print(f"  ⚠ Could not process real photo: {e}")
    else:
        print(f"  ℹ No real photos found (this is fine for testing)")
    
    print("\n" + "="*70)
    print("✓ All tests passed! Caption Generator working correctly")
    print("="*70)
    
    return True


if __name__ == "__main__":
    """
    Run this file directly to test
    
    Command: python models/caption_generator.py
    """
    success = test_caption_generator()
    
    if success:
        print("\n" + "="*70)
        print("✨ Caption Generator Module is Ready!")
        print("="*70)
        print("\nKey Features:")
        print("  ✓ Unconditional caption generation")
        print("  ✓ Batch processing support")
        print("  ✓ Configurable generation parameters")
        print("  ✓ GPU acceleration")
        print("\nNext Step:")
        print("  → Implement phrase_segmenter.py (extract noun phrases)")
        print("="*70)
    else:
        print("\n⚠️  Please check the error messages above")