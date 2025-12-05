"""
Batch Processing and Image Ranking Tool
批量处理与图像排序工具

Features:
✓ 批量处理文件夹中的所有图像
✓ 按置信度排序（优先处理低置信度图像）
✓ 保存详细结果用于后续分析
✓ 生成HTML报告
"""

import json
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

from caption_generator import CaptionGenerator
from phrase_segmenter import PhraseSegmenter
from grounding_module import VisualGroundingModule


class BatchProcessor:
    """批量图像处理器"""
    
    def __init__(self):
        """初始化模块"""
        print("Initializing Batch Processor...")
        
        self.caption_gen = CaptionGenerator()
        self.phrase_seg = PhraseSegmenter()
        self.grounder = VisualGroundingModule(caption_generator=self.caption_gen)
        
        print("✓ Batch Processor ready!\n")
    
    def process_folder(
        self,
        folder_path: str,
        min_phrases: int = 0,
        max_phrases: int = 100,
        save_visualizations: bool = False
    ) -> List[Dict]:
        """
        处理文件夹中的所有图像
        
        Args:
            folder_path: 图像文件夹路径
            min_phrases: 最小短语数量过滤
            max_phrases: 最大短语数量过滤
            save_visualizations: 是否保存可视化结果
            
        Returns:
            结果列表，每个元素包含图像处理结果
        """
        folder = Path(folder_path)
        
        # 查找所有图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(folder.glob(f'*{ext}'))
            image_files.extend(folder.glob(f'*{ext.upper()}'))
        
        print(f"Found {len(image_files)} images in {folder_path}")
        
        if len(image_files) == 0:
            print("⚠️  No images found!")
            return []
        
        results = []
        
        # 处理每张图像
        for img_path in tqdm(image_files, desc="Processing images"):
            try:
                result = self.process_single_image(
                    str(img_path),
                    min_phrases=min_phrases,
                    max_phrases=max_phrases
                )
                
                if result is not None:
                    results.append(result)
                
            except Exception as e:
                print(f"\n⚠️  Error processing {img_path.name}: {e}")
                continue
        
        print(f"\n✓ Successfully processed {len(results)}/{len(image_files)} images")
        
        return results
    
    def process_single_image(
        self,
        image_path: str,
        min_phrases: int = 0,
        max_phrases: int = 100
    ) -> Dict:
        """
        处理单张图像
        
        Returns:
            包含完整结果的字典，如果不满足过滤条件则返回None
        """
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        
        # 生成caption
        caption = self.caption_gen.generate_caption(image)
        
        # 提取短语
        segmenter_result = self.phrase_seg.extract_with_context(caption)
        phrases = segmenter_result['phrases']
        
        # 应用过滤器
        if len(phrases) < min_phrases or len(phrases) > max_phrases:
            return None
        
        # 如果没有短语，返回基础结果
        if len(phrases) == 0:
            return {
                'filename': Path(image_path).name,
                'image_path': str(image_path),
                'caption': caption,
                'phrase_count': 0,
                'avg_confidence': 0.0,
                'min_confidence': 0.0,
                'max_confidence': 0.0,
                'avg_alpha': 0.0,
                'phrases': []
            }
        
        # 执行grounding
        grounding_results = self.grounder.ground_phrases_batch(
            image,
            phrases,
            caption
        )
        
        # 计算统计信息
        confidences = [r['confidence'] for r in grounding_results]
        alphas = [r['alpha'] for r in grounding_results]
        
        result = {
            'filename': Path(image_path).name,
            'image_path': str(image_path),
            'caption': caption,
            'phrase_count': len(phrases),
            'avg_confidence': float(np.mean(confidences)),
            'min_confidence': float(np.min(confidences)),
            'max_confidence': float(np.max(confidences)),
            'avg_alpha': float(np.mean(alphas)),
            'phrases': [
                {
                    'text': r['phrase'],
                    'confidence': float(r['confidence']),
                    'alpha': float(r['alpha']),
                    'bbox': r['bbox']
                }
                for r in grounding_results
            ]
        }
        
        return result
    
    def rank_by_confidence(
        self,
        results: List[Dict],
        ascending: bool = True
    ) -> List[Dict]:
        """
        按平均置信度排序结果
        
        Args:
            results: 处理结果列表
            ascending: True=从低到高（默认），False=从高到低
            
        Returns:
            排序后的结果
        """
        return sorted(
            results,
            key=lambda x: x['avg_confidence'],
            reverse=not ascending
        )
    
    def save_results(
        self,
        results: List[Dict],
        output_path: str,
        include_phrases: bool = True
    ):
        """
        保存结果到JSON文件
        
        Args:
            results: 结果列表
            output_path: 输出文件路径
            include_phrases: 是否包含完整短语信息
        """
        # 如果不包含短语信息，精简结果
        if not include_phrases:
            results = [
                {k: v for k, v in r.items() if k != 'phrases'}
                for r in results
            ]
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Results saved to: {output_path}")
    
    def generate_html_report(
        self,
        results: List[Dict],
        output_path: str = "outputs/batch_report.html"
    ):
        """
        生成可视化HTML报告
        
        Args:
            results: 处理结果列表
            output_path: HTML文件输出路径
        """
        # 计算整体统计
        total_images = len(results)
        total_phrases = sum(r['phrase_count'] for r in results)
        avg_phrases = total_phrases / total_images if total_images > 0 else 0
        avg_confidence = np.mean([r['avg_confidence'] for r in results]) if results else 0
        
        # 置信度分布
        high_conf = sum(1 for r in results if r['avg_confidence'] > 0.7)
        med_conf = sum(1 for r in results if 0.5 <= r['avg_confidence'] <= 0.7)
        low_conf = sum(1 for r in results if r['avg_confidence'] < 0.5)
        
        html = f'''
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Batch Processing Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 30px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
            padding: 40px;
        }}
        h1 {{
            color: #2c3e50;
            margin-bottom: 10px;
            font-size: 32px;
        }}
        .subtitle {{
            color: #7f8c8d;
            margin-bottom: 30px;
            font-size: 16px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .stat-value {{
            font-size: 36px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .stat-label {{
            font-size: 14px;
            opacity: 0.9;
        }}
        .results-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }}
        .results-table th {{
            background: #34495e;
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}
        .results-table td {{
            padding: 12px 15px;
            border-bottom: 1px solid #ecf0f1;
        }}
        .results-table tr:hover {{
            background: #f8f9fa;
        }}
        .conf-bar {{
            height: 20px;
            background: #ecf0f1;
            border-radius: 10px;
            overflow: hidden;
            position: relative;
        }}
        .conf-fill {{
            height: 100%;
            border-radius: 10px;
        }}
        .conf-high {{ background: #27ae60; }}
        .conf-med {{ background: #f39c12; }}
        .conf-low {{ background: #e74c3c; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Batch Processing Report</h1>
        <p class="subtitle">Generated on {__import__('datetime').datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">Total Images</div>
                <div class="stat-value">{total_images}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Total Phrases</div>
                <div class="stat-value">{total_phrases}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Avg Phrases/Image</div>
                <div class="stat-value">{avg_phrases:.1f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Avg Confidence</div>
                <div class="stat-value">{avg_confidence:.1%}</div>
            </div>
        </div>
        
        <h2 style="margin: 30px 0 15px 0;">Confidence Distribution</h2>
        <div class="stats-grid">
            <div class="stat-card" style="background: #27ae60;">
                <div class="stat-label">High (>70%)</div>
                <div class="stat-value">{high_conf}</div>
            </div>
            <div class="stat-card" style="background: #f39c12;">
                <div class="stat-label">Medium (50-70%)</div>
                <div class="stat-value">{med_conf}</div>
            </div>
            <div class="stat-card" style="background: #e74c3c;">
                <div class="stat-label">Low (<50%)</div>
                <div class="stat-value">{low_conf}</div>
            </div>
        </div>
        
        <h2 style="margin: 30px 0 15px 0;">Detailed Results (Sorted by Confidence)</h2>
        <table class="results-table">
            <thead>
                <tr>
                    <th>#</th>
                    <th>Filename</th>
                    <th>Phrases</th>
                    <th>Confidence</th>
                    <th>Avg Alpha</th>
                </tr>
            </thead>
            <tbody>
        '''
        
        # 添加每个结果
        for idx, result in enumerate(results, 1):
            conf = result['avg_confidence']
            conf_class = 'conf-high' if conf > 0.7 else 'conf-med' if conf > 0.5 else 'conf-low'
            conf_width = int(conf * 100)
            
            html += f'''
                <tr>
                    <td>{idx}</td>
                    <td><strong>{result['filename']}</strong><br>
                        <small style="color: #7f8c8d;">{result['caption'][:80]}...</small>
                    </td>
                    <td>{result['phrase_count']}</td>
                    <td>
                        <div class="conf-bar">
                            <div class="conf-fill {conf_class}" style="width: {conf_width}%;"></div>
                        </div>
                        <small>{conf:.1%}</small>
                    </td>
                    <td>{result['avg_alpha']:.3f}</td>
                </tr>
            '''
        
        html += '''
            </tbody>
        </table>
    </div>
</body>
</html>
        '''
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"✓ HTML report generated: {output_path}")


def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch process images for grounding")
    parser.add_argument('folder', type=str, help='Path to image folder')
    parser.add_argument('--min-phrases', type=int, default=0, 
                       help='Minimum phrase count filter')
    parser.add_argument('--max-phrases', type=int, default=100,
                       help='Maximum phrase count filter')
    parser.add_argument('--output', type=str, default='outputs/batch_results.json',
                       help='Output JSON path')
    parser.add_argument('--html', type=str, default='outputs/batch_report.html',
                       help='Output HTML report path')
    parser.add_argument('--sort', type=str, default='asc',
                       choices=['asc', 'desc'],
                       help='Sort order: asc (low confidence first) or desc')
    
    args = parser.parse_args()
    
    # 初始化处理器
    processor = BatchProcessor()
    
    # 处理文件夹
    print(f"\nProcessing folder: {args.folder}")
    print(f"Filters: min_phrases={args.min_phrases}, max_phrases={args.max_phrases}\n")
    
    results = processor.process_folder(
        args.folder,
        min_phrases=args.min_phrases,
        max_phrases=args.max_phrases
    )
    
    if len(results) == 0:
        print("\n⚠️  No images matched the filters!")
        return
    
    # 排序
    print(f"\nSorting by confidence ({args.sort})...")
    results = processor.rank_by_confidence(
        results,
        ascending=(args.sort == 'asc')
    )
    
    # 保存结果
    processor.save_results(results, args.output)
    processor.generate_html_report(results, args.html)
    
    # 显示摘要
    print(f"\n{'='*70}")
    print("BATCH PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"\n📊 Summary:")
    print(f"  • Processed: {len(results)} images")
    print(f"  • Total phrases: {sum(r['phrase_count'] for r in results)}")
    print(f"  • Avg confidence: {np.mean([r['avg_confidence'] for r in results]):.1%}")
    print(f"\n📁 Outputs:")
    print(f"  • JSON: {args.output}")
    print(f"  • HTML: {args.html}")
    print(f"\n💡 Tip: Open the HTML file in your browser for visual report")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
