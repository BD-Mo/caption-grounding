"""
Enhanced RefCOCO Evaluation (Final Version)
Outputs both Summary Metrics AND Detailed Per-Sample Results
"""

import json
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import cv2
import argparse
import sys
import os
from typing import Dict, List
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))
from caption_generator import CaptionGenerator
from phrase_segmenter import PhraseSegmenter
from grounding_module import VisualGroundingModule

class EnhancedRefCOCOEvaluator:
    
    def __init__(self, refcoco_json_path: str, output_dir: str = "outputs/refcoco_eval"):
        self.dataset_root = Path(refcoco_json_path).parent
        
        print(f"Loading data from {refcoco_json_path}...")
        with open(refcoco_json_path, 'r') as f:
            self.image_data = json.load(f)
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.caption_gen = CaptionGenerator() 
        self.grounder = VisualGroundingModule(caption_generator=self.caption_gen)
        
        print(f"Loaded {len(self.image_data)} RefCOCO samples")

    def calculate_iou(self, pred_bbox, gt_bbox):
        x1_p, y1_p, x2_p, y2_p = pred_bbox
        x1_g, y1_g, x2_g, y2_g = gt_bbox

        xA, yA = max(x1_p, x1_g), max(y1_p, y1_g)
        xB, yB = min(x2_p, x2_g), min(y2_p, y2_g)

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = max(0, x2_p - x1_p) * max(0, y2_p - y1_p)
        boxBArea = max(0, x2_g - x1_g) * max(0, y2_g - y1_g)

        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    def _empty_metrics(self): 
        return {
            'iou': 0.0, 'pointing_acc': 0.0, 
            'pred_bbox': [0,0,0,0], 'gt_bbox': [0,0,0,0], 
            'valid': False
        }

    def evaluate_single_sample(self, image_data: Dict, method: str = 'adaptive') -> Dict:
        """
        评估单个样本，并返回详细数据
        """
        rel_path = image_data.get('file_path', image_data.get('image_path'))
        full_image_path = self.dataset_root / rel_path
        
        if not full_image_path.exists(): return self._empty_metrics()
            
        try:
            image = Image.open(full_image_path).convert('RGB')
        except Exception: return self._empty_metrics()

        phrase = image_data.get('caption', '')
        gt_bbox_raw = image_data.get('bbox', [])
        if len(gt_bbox_raw) < 4: return self._empty_metrics()
        
        # Parse GT
        g1, g2, g3, g4 = gt_bbox_raw
        if g3 < g1 and g4 < g2: gt_bbox = [g1, g2, g1 + g3, g2 + g4]
        else: gt_bbox = [g1, g2, g3, g4]

        # Grounding
        try:
            result = self.grounder.ground_phrase(image, phrase, phrase, method=method)
        except Exception: return self._empty_metrics()

        # Parse Pred
        pred_raw = result['bbox']
        if isinstance(pred_raw, dict):
            px, py, pw, ph = pred_raw.get('x',0), pred_raw.get('y',0), pred_raw.get('w',0), pred_raw.get('h',0)
            pred_bbox = [px, py, px + pw, py + ph]
        else: pred_bbox = [0, 0, 0, 0]

        iou = self.calculate_iou(pred_bbox, gt_bbox)
        
        cx, cy = (pred_bbox[0] + pred_bbox[2]) / 2, (pred_bbox[1] + pred_bbox[3]) / 2
        hit = (gt_bbox[0] <= cx <= gt_bbox[2]) and (gt_bbox[1] <= cy <= gt_bbox[3])

        # 返回丰富的信息供保存
        return {
            'iou': iou, 
            'pointing_acc': 1.0 if hit else 0.0,
            'pred_bbox': pred_bbox,  # [x1, y1, x2, y2]
            'gt_bbox': gt_bbox,      # [x1, y1, x2, y2]
            'phrase': phrase,
            'file_path': rel_path,   # 相对路径，方便前端加载
            'image_id': image_data.get('image_id', 'unknown'),
            'valid': True
        }

    def run_full_evaluation(self, max_images=None):
        summary_results = {}
        all_detailed_records = []  # <--- 新增：存储所有详细记录
        
        methods = [
            'adaptive',                 
            'adaptive_no_harmonic',     
            'adaptive_no_smoothing',    
            'clip_only',                
            'attention_only',           
            'fixed_0.5'                 
        ]
        
        print(f"\n🚀 Starting Full Evaluation Pipeline...")
        
        for method in methods:
            print(f"▶ Evaluating: {method}")
            method_metrics = {'iou': [], 'pointing_acc': []}
            
            count = 0
            start_time = time.time()
            
            pbar = tqdm(self.image_data, desc=f"   {method}")
            for item in pbar:
                if max_images and count >= max_images: break
                
                res = self.evaluate_single_sample(item, method=method)
                
                if res['valid']:
                    # 1. 记录数值用于计算平均分
                    method_metrics['iou'].append(res['iou'])
                    method_metrics['pointing_acc'].append(res['pointing_acc'])
                    
                    # 2. 记录详细信息用于可视化 (只存 adaptive 和 clip_only 这种关键的，或者存全部)
                    # 为了可视化全面，我们存全部，但你可以按需过滤
                    record = {
                        'method': method,
                        'image_id': res['image_id'],
                        'file_path': res['file_path'],
                        'phrase': res['phrase'],
                        'gt_bbox': [round(x, 1) for x in res['gt_bbox']],
                        'pred_bbox': [round(x, 1) for x in res['pred_bbox']],
                        'iou': round(res['iou'], 4),
                        'hit': bool(res['pointing_acc'] > 0.5)
                    }
                    all_detailed_records.append(record)
                    
                count += 1
                
                if count % 10 == 0:
                    curr_iou = np.mean(method_metrics['iou']) if method_metrics['iou'] else 0
                    pbar.set_postfix({'IoU': f'{curr_iou:.3f}'})
            
            avg_iou = np.mean(method_metrics['iou']) if method_metrics['iou'] else 0
            avg_acc = np.mean(method_metrics['pointing_acc']) if method_metrics['pointing_acc'] else 0
            std_iou = np.std(method_metrics['iou']) if method_metrics['iou'] else 0
            duration = time.time() - start_time
            
            summary_results[method] = {
                'avg_iou': avg_iou, 
                'avg_pointing_acc': avg_acc,
                'std_iou': std_iou
            }
            print(f"   ✅ Finished {method}: IoU={avg_iou:.4f}, Acc={avg_acc:.4f}\n")
            
        # --- 保存结果 ---
        
        # 1. 保存汇总 (Summary)
        summary_file = Path(self.output_dir) / "final_results.json"
        with open(summary_file, 'w') as f:
            json.dump(summary_results, f, indent=4)
            
        # 2. 保存详细记录 (Detailed) - 这就是你要的可视化数据
        detailed_file = Path(self.output_dir) / "detailed_results.json"
        print(f"💾 Saving detailed per-sample results to {detailed_file}...")
        with open(detailed_file, 'w') as f:
            json.dump(all_detailed_records, f, indent=2)
            
        return summary_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--refcoco-json', type=str, default='data/refcoco/refcoco_full_val.json') # 默认用全量
    parser.add_argument('--max-images', type=int, default=None) 
    parser.add_argument('--output-dir', type=str, default='outputs/refcoco_eval')
    
    args = parser.parse_args()
    
    evaluator = EnhancedRefCOCOEvaluator(args.refcoco_json, output_dir=args.output_dir)
    results = evaluator.run_full_evaluation(max_images=args.max_images)
    
    # Generate Final Table
    print("\n" + "="*80)
    print(f"{'Method':<30} | {'IoU':<10} | {'Acc':<10} | {'Std Dev':<10}")
    print("-" * 80)
    sorted_methods = sorted(results.items(), key=lambda x: x[1]['avg_iou'], reverse=True)
    
    for m, res in sorted_methods:
        tag = ""
        if m == 'adaptive': tag = "(Ours)"
        print(f"{m + ' ' + tag:<30} | {res['avg_iou']:.4f}     | {res['avg_pointing_acc']:.4f}     | {res['std_iou']:.4f}")
    print("="*80 + "\n")