"""
Visual Grounding Module (Fixed for Dashboard Integration)
ä¿®å¤äº†ä¸Žå‰ç«¯ app_enhanced.py çš„æŽ¥å£åŒ¹é…é—®é¢˜
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import open_clip
from typing import List, Dict, Tuple, Optional

class VisualGroundingModule:
    
    def __init__(self, caption_generator=None, clip_model_name="ViT-B-32", device=None, heatmap_size=(24, 24)):
        print(f"[Visual Grounding] Initializing...")
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.heatmap_size = heatmap_size
        
        try:
            print(f"Loading CLIP model: {clip_model_name}...")
            self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                clip_model_name, pretrained="laion2b_s34b_b79k", device=self.device
            )
            self.clip_tokenizer = open_clip.get_tokenizer(clip_model_name)
            print("CLIP model loaded successfully.")
        except Exception as e:
            print(f"Warning: Failed to load CLIP model ({e}). using dummy mode.")
            self.clip_model = None

    def ground_phrases_batch(self, image, phrases: List[str], caption: str) -> List[Dict]:
        """
        å‰ç«¯ app_enhanced.py è°ƒç”¨çš„æ ¸å¿ƒå…¥å£å‡½æ•°
        """
        results = []
        for phrase in phrases:
            # è°ƒç”¨æ ¸å¿ƒå¤„ç†é€»è¾‘
            res = self.ground_phrase(image, caption, phrase, method='adaptive')
            # ç¡®ä¿ phrase å­—æ®µå­˜åœ¨ï¼Œæ–¹ä¾¿å‰ç«¯å¯¹åº”
            res['phrase'] = phrase
            results.append(res)
        return results

    def ground_phrase_clip(self, image_input, phrase: str) -> np.ndarray:
        if self.clip_model is None: return np.zeros(self.heatmap_size)
        
        image = image_input if isinstance(image_input, Image.Image) else Image.open(image_input)
        image = image.convert("RGB")
        original_size = image.size
        
        try:
            with torch.no_grad():
                text_feat = F.normalize(self.clip_model.encode_text(self.clip_tokenizer([phrase]).to(self.device)))
            
            # Sliding window mechanism
            patch_size, stride = 64, 32
            h, w = original_size[1], original_size[0]
            n_h, n_w = max(1, (h-patch_size)//stride+1), max(1, (w-patch_size)//stride+1)
            similarity_map = np.zeros((n_h, n_w))
            
            with torch.no_grad():
                for i in range(n_h):
                    for j in range(n_w):
                        y1, x1 = min(i*stride, h-patch_size), min(j*stride, w-patch_size)
                        patch = image.crop((x1, y1, x1+patch_size, y1+patch_size))
                        patch_tensor = self.clip_preprocess(patch).unsqueeze(0).to(self.device)
                        patch_feat = F.normalize(self.clip_model.encode_image(patch_tensor))
                        similarity_map[i, j] = (patch_feat @ text_feat.T).item()
            
            # Normalize
            min_v, max_v = similarity_map.min(), similarity_map.max()
            if max_v - min_v > 1e-8: 
                similarity_map = (similarity_map - min_v) / (max_v - min_v)
            
            return cv2.resize(similarity_map, self.heatmap_size, interpolation=cv2.INTER_CUBIC)
        except Exception as e:
            print(f"Error in CLIP grounding: {e}")
            return np.zeros(self.heatmap_size)

    def apply_spatial_heuristics(self, heatmap: np.ndarray, phrase: str) -> np.ndarray:
        phrase = phrase.lower()
        h, w = heatmap.shape
        mask = np.ones_like(heatmap)
        if 'left' in phrase: mask[:, int(w*0.6):] = 0.0
        if 'right' in phrase: mask[:, :int(w*0.4)] = 0.0
        if 'top' in phrase: mask[int(h*0.6):, :] = 0.0
        if 'bottom' in phrase: mask[:int(h*0.4), :] = 0.0
        return heatmap * mask

    def extract_region_smart(self, heatmap: np.ndarray, use_refined_threshold: bool = True) -> Tuple[np.ndarray, float]:
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        otsu_val, _ = cv2.threshold(heatmap_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        if use_refined_threshold:
            final_thresh = max(otsu_val, heatmap_uint8.max() * 0.35)
        else:
            final_thresh = otsu_val * 0.8 
            
        _, binary_mask = cv2.threshold(heatmap_uint8, final_thresh, 255, cv2.THRESH_BINARY)
        # è¿”å›ž mask å’Œ è®¡ç®—å‡ºçš„é˜ˆå€¼ï¼ˆå½’ä¸€åŒ–åˆ°0-1ï¼Œä¾›å‰ç«¯æ˜¾ç¤ºï¼‰
        return binary_mask, final_thresh / 255.0

    def get_bounding_box(self, binary_mask, image_size):
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        W, H = image_size
        if not contours: 
            return {'x':0, 'y':0, 'width':0, 'height':0} # ä¿®æ­£ key: w->width, h->height
        
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        sx, sy = W/binary_mask.shape[1], H/binary_mask.shape[0]
        
        # ä¿®æ­£ï¼šå‰ç«¯ app_enhanced.py éœ€è¦ 'width' å’Œ 'height'ï¼Œè€Œä¸æ˜¯ 'w' å’Œ 'h'
        return {
            'x': int(x*sx), 
            'y': int(y*sy), 
            'width': int(w*sx), 
            'height': int(h*sy)
        }

    def ensemble_ground_phrase(self, image, phrase, caption, 
                             fixed_alpha=None, ablation_mode='adaptive',
                             use_harmonic=True, use_smoothing=True):
        
        # 1. Base Heatmap
        clip_map = self.ground_phrase_clip(image, phrase)
        
        # Center Bias (Attention simulation)
        h, w = self.heatmap_size
        y, x = np.ogrid[:h, :w]
        center_map = np.exp(-((x-w/2)**2 + (y-h/2)**2)/(2*(w/4)**2))
        
        # 2. Fusion
        alpha = fixed_alpha if fixed_alpha is not None else 0.75
        heatmap = alpha * clip_map + (1-alpha) * center_map
        
        # 3. Post-processing
        if ablation_mode != 'baseline' and use_harmonic:
            heatmap = self.apply_spatial_heuristics(heatmap, phrase)
            
        if use_smoothing:
            heatmap = cv2.GaussianBlur(heatmap, (3, 3), 0)
            
        use_refined = (ablation_mode == 'adaptive' and use_smoothing)
        binary_mask, threshold_val = self.extract_region_smart(heatmap, use_refined_threshold=use_refined)
        
        img_size = image.size if isinstance(image, Image.Image) else Image.open(image).size
        bbox = self.get_bounding_box(binary_mask, img_size)
        
        # å…³é”®ä¿®æ­£ï¼šè¿”å›žå®Œæ•´çš„æ•°æ®å­—å…¸ï¼Œæ»¡è¶³å‰ç«¯æ‰€æœ‰éœ€æ±‚
        return {
            'bbox': bbox, 
            'confidence': float(heatmap.max()),
            'phrase': phrase,
            'alpha': float(alpha),      # å‰ç«¯ç»Ÿè®¡éœ€è¦
            'heatmap': heatmap,         # D3 å¯è§†åŒ–éœ€è¦
            'clip_heatmap': clip_map,   # D3 å¯¹æ¯”éœ€è¦
            'threshold': float(threshold_val),
            'mask': binary_mask
        }

    def ground_phrase(self, image, caption, phrase, method='adaptive'):
        if method == 'clip_only': 
            return self.ensemble_ground_phrase(image, phrase, caption, fixed_alpha=1.0, ablation_mode='baseline')
        elif method == 'attention_only':
            return self.ensemble_ground_phrase(image, phrase, caption, fixed_alpha=0.0, ablation_mode='baseline')
        elif method == 'fixed_0.5':
             return self.ensemble_ground_phrase(image, phrase, caption, fixed_alpha=0.5, ablation_mode='baseline')
        elif method == 'adaptive_no_harmonic':
            return self.ensemble_ground_phrase(image, phrase, caption, use_harmonic=False)
        elif method == 'adaptive_no_smoothing':
            return self.ensemble_ground_phrase(image, phrase, caption, use_smoothing=False)
        else: # adaptive (OURS)
            return self.ensemble_ground_phrase(image, phrase, caption)