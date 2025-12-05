"""
Enhanced Caption Grounding System - Professional Dashboard Version
前端界面深度优化版

Features:
✓ Dashboard 布局 (左侧控制/右侧展示)
✓ 现代化 UI/UX 设计
✓ D3.js 深度集成与交互优化
✓ 完整的业务逻辑保留
"""

import gradio as gr
import os
import sys
import numpy as np
import cv2
from PIL import Image
import json
import base64
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Tuple
import shutil

# Add models directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

# 尝试导入后端模块，如果不存在则使用占位符（方便调试UI）
try:
    from caption_generator import CaptionGenerator
    from phrase_segmenter import PhraseSegmenter
    from grounding_module import VisualGroundingModule
except ImportError:
    print("Warning: Backend modules not found. Using mock classes for UI testing.")
    class CaptionGenerator:
        def generate_caption(self, *args, **kwargs): return "A person riding a bike on a dirt road."
    class PhraseSegmenter:
        def extract_with_context(self, text): return {'phrases': ["person", "bike", "dirt road"]}
    class VisualGroundingModule:
        def __init__(self, **kwargs): pass
        def ground_phrases_batch(self, image, phrases, caption):
            # Mock results
            return [{
                'phrase': p, 
                'confidence': 0.85, 
                'alpha': 0.6, 
                'bbox': {'x': 100, 'y': 100, 'width': 200, 'height': 200},
                'heatmap': np.zeros((24, 24)),
                'clip_heatmap': np.zeros((24, 24)),
                'threshold': 0.5,
                'mask': np.zeros((24, 24))
            } for p in phrases]


class CaptionGroundingApp:
    """Enhanced application with full features"""
    
    def __init__(self):
        """Initialize all modules"""
        print("Initializing Caption Grounding System...")
        
        self.caption_generator = CaptionGenerator()
        self.phrase_segmenter = PhraseSegmenter()
        self.grounding_module = VisualGroundingModule(
            caption_generator=self.caption_generator
        )
        
        # Create outputs directory
        os.makedirs("outputs", exist_ok=True)
        
        print("✓ System ready!")
    
    def process_image(self, image, use_edited_caption=False, edited_caption=""):
        """Process uploaded image through complete pipeline with error handling"""
        if image is None:
            return self._empty_results()
        
        try:
            # Generate or use caption
            if use_edited_caption and edited_caption.strip():
                caption = edited_caption.strip()
            else:
                print("[DEBUG] Generating caption...")
                caption = self.caption_generator.generate_caption(
                    image,
                    max_new_tokens=100,
                    num_beams=8
                )
                print(f"[DEBUG] Caption generated: {caption}")
            
            # Extract phrases
            print("[DEBUG] Extracting phrases...")
            segmenter_result = self.phrase_segmenter.extract_with_context(caption)
            phrases = [p['text'] for p in segmenter_result['phrases']]
            print(f"[DEBUG] Extracted {len(phrases)} phrases: {phrases}")
            
            if not phrases:
                return self._no_phrases_results(caption, image)
            
            # Ground phrases
            print("[DEBUG] Grounding phrases...")
            grounding_results = self.grounding_module.ground_phrases_batch(
                image,
                phrases,
                caption
            )
            print(f"[DEBUG] Grounding complete, got {len(grounding_results)} results")
            
            # Create all outputs
            print("[DEBUG] Creating visualizations...")
            vis_bbox = self.create_visualization(image, grounding_results)
            vis_heatmap = self.create_heatmap_visualization(image, grounding_results)
            phrases_html = self.create_phrase_list_html(grounding_results)
            
            print("[DEBUG] Preparing JSON data...")
            results_json = self.prepare_results_json(image, grounding_results)
            
            print("[DEBUG] Creating stats...")
            stats_html = self.create_stats_html(grounding_results)
            d3_data = results_json
            
            print("[DEBUG] Processing complete!")
            return (
                caption,        # caption_output
                phrases_html,   # phrases_display
                vis_bbox,       # bbox_visualization
                vis_heatmap,    # heatmap_visualization
                stats_html,     # stats_display
                d3_data,        # d3_data (hidden)
                gr.update(visible=True), # export_group
                caption         # caption_editor
            )
        except Exception as e:
            print(f"\n[ERROR] process_image failed: {e}")
            import traceback
            traceback.print_exc()
            
            # Return error state
            error_html = f'''
            <div style="background: #fee2e2; border: 2px solid #ef4444; border-radius: 8px; padding: 16px; color: #991b1b;">
                <strong>❌ Processing Error:</strong><br/>
                {str(e)}
            </div>
            '''
            return (
                f"Error: {str(e)}",  # caption_output
                error_html,          # phrases_display
                image,               # bbox_visualization
                image,               # heatmap_visualization
                error_html,          # stats_display
                "{}",                # d3_data
                gr.update(visible=False),  # export_group
                ""                   # caption_editor
            )
    
    def _empty_results(self):
        return (
            "", "", None, None, "", "{}", 
            gr.update(visible=False), ""
        )
    
    def _no_phrases_results(self, caption, image):
        return (
            caption,
            "<div class='p-4 text-gray-500'>No groundable phrases found</div>",
            image, image,
            "", "{}",
            gr.update(visible=False),
            caption
        )
    
    def create_visualization(self, image, results):
        """Create visualization with numbered bounding boxes"""
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        H, W = img_cv.shape[:2]
        overlay = img_cv.copy()
        
        colors = [
            (46, 204, 113), (52, 152, 219), (155, 89, 182), 
            (241, 196, 15), (231, 76, 60), (26, 188, 156)
        ]
        
        for idx, result in enumerate(results):
            color = colors[idx % len(colors)]
            bbox = result['bbox']
            x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
            
            # Draw
            thickness = max(2, int(3 + result['confidence'] * 2))
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, thickness)
            
            # Badge
            badge_size = 30
            badge_x = x
            badge_y = max(badge_size, y)
            cv2.circle(overlay, (badge_x + badge_size//2, badge_y - badge_size//2), badge_size//2 + 2, color, -1)
            
            number_text = str(idx + 1)
            text_size = cv2.getTextSize(number_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = badge_x + (badge_size - text_size[0]) // 2
            text_y = badge_y - (badge_size - text_size[1]) // 2 + text_size[1]
            cv2.putText(overlay, number_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        alpha = 0.35
        result_img = cv2.addWeighted(img_cv, 1-alpha, overlay, alpha, 0)
        return Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    
    def create_heatmap_visualization(self, image, results):
        """Create static heatmap grid"""
        img_array = np.array(image)
        H, W = img_array.shape[:2]
        n_phrases = len(results)
        if n_phrases == 0: return image
        
        n_cols = min(3, n_phrases + 1)
        n_rows = (n_phrases + n_cols) // n_cols
        cell_h = 400
        cell_w = int(W * cell_h / H)
        
        output_img = np.ones((n_rows * cell_h, n_cols * cell_w, 3), dtype=np.uint8) * 255
        
        # Original Image
        img_resized = cv2.resize(img_array, (cell_w, cell_h))
        output_img[0:cell_h, 0:cell_w] = img_resized
        cv2.putText(output_img, "Original", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 4)
        cv2.putText(output_img, "Original", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        for idx, result in enumerate(results):
            row = (idx + 1) // n_cols
            col = (idx + 1) % n_cols
            y_s, x_s = row * cell_h, col * cell_w
            
            heatmap = result.get('heatmap', result.get('mask'))
            if heatmap is None: continue
            
            heatmap_resized = cv2.resize(heatmap.astype(np.float32), (cell_w, cell_h))
            heatmap_color = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            
            blended = cv2.addWeighted(img_resized, 0.5, heatmap_color, 0.5, 0)
            output_img[y_s:y_s+cell_h, x_s:x_s+cell_w] = blended
            
            # Label
            label = f"{idx+1}. {result['phrase'][:20]}..."
            cv2.putText(output_img, label, (x_s+10, y_s+40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
            cv2.putText(output_img, label, (x_s+10, y_s+40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
        return Image.fromarray(output_img)
    
    def create_phrase_list_html(self, results):
        """Create improved HTML list of phrases"""
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#f1c40f', '#e74c3c', '#1abc9c']
        
        html = '''
        <div style="display: flex; flex-direction: column; gap: 8px;">
        '''
        
        for idx, result in enumerate(results):
            color = colors[idx % len(colors)]
            conf = result['confidence']
            # Determine logic for progress bar color
            bar_color = '#10b981' if conf > 0.7 else ('#f59e0b' if conf > 0.5 else '#ef4444')
            
            html += f'''
            <div style="background: white; border-radius: 8px; border-left: 4px solid {color}; padding: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); cursor: pointer; transition: transform 0.1s;" 
                 onclick="window.parent.postMessage({{type: 'phraseClick', id: {idx}}}, '*')"
                 onmouseover="this.style.transform='translateX(4px)'" 
                 onmouseout="this.style.transform='translateX(0)'">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: 600; font-size: 14px; color: #1f2937;">{idx+1}. {result['phrase']}</span>
                    <span style="font-size: 11px; background: #f3f4f6; color: #4b5563; padding: 2px 6px; border-radius: 4px;">α={result['alpha']:.2f}</span>
                </div>
                <div style="height: 6px; background: #e5e7eb; border-radius: 3px; overflow: hidden;">
                    <div style="width: {conf*100}%; height: 100%; background: {bar_color};"></div>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 4px; font-size: 10px; color: #9ca3af;">
                    <span>Conf: {conf:.1%}</span>
                    <span>Box: {result['bbox']['width']}x{result['bbox']['height']}</span>
                </div>
            </div>
            '''
        html += '</div>'
        return html
    
    def create_stats_html(self, results):
        """Create compact statistics summary"""
        if not results: return ""
        
        confs = [r['confidence'] for r in results]
        avg_conf = np.mean(confs)
        high = sum(1 for c in confs if c > 0.7)
        
        return f'''
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
            <div style="background: #eff6ff; padding: 12px; border-radius: 8px; text-align: center;">
                <div style="font-size: 24px; font-weight: 700; color: #3b82f6;">{len(results)}</div>
                <div style="font-size: 11px; color: #6b7280; font-weight: 500;">TOTAL PHRASES</div>
            </div>
            <div style="background: #ecfdf5; padding: 12px; border-radius: 8px; text-align: center;">
                <div style="font-size: 24px; font-weight: 700; color: #10b981;">{avg_conf:.1%}</div>
                <div style="font-size: 11px; color: #6b7280; font-weight: 500;">AVG CONFIDENCE</div>
            </div>
            <div style="background: #fdf2f8; padding: 12px; border-radius: 8px; text-align: center;">
                <div style="font-size: 24px; font-weight: 700; color: #db2777;">{high}</div>
                <div style="font-size: 11px; color: #6b7280; font-weight: 500;">HIGH QUALITY</div>
            </div>
            <div style="background: #fffbeb; padding: 12px; border-radius: 8px; text-align: center;">
                <div style="font-size: 24px; font-weight: 700; color: #d97706;">{np.mean([r['alpha'] for r in results]):.2f}</div>
                <div style="font-size: 11px; color: #6b7280; font-weight: 500;">AVG ADAPTIVE α</div>
            </div>
        </div>
        '''
    
    def prepare_results_json(self, image, results):
        """Prepare results for D3.js with robust error handling"""
        try:
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            phrases_data = []
            for idx, result in enumerate(results):
                try:
                    # Ensure heatmaps are numpy arrays
                    heatmap = result.get('heatmap')
                    clip_heatmap = result.get('clip_heatmap')
                    
                    if heatmap is None:
                        heatmap = np.zeros((24, 24))
                    elif not isinstance(heatmap, np.ndarray):
                        heatmap = np.array(heatmap)
                    
                    if clip_heatmap is None:
                        clip_heatmap = np.zeros((24, 24))
                    elif not isinstance(clip_heatmap, np.ndarray):
                        clip_heatmap = np.array(clip_heatmap)
                    
                    # Downsample heatmaps for performance
                    hm = cv2.resize(heatmap.astype(np.float32), (50, 50)) if heatmap.shape[0] > 50 else heatmap
                    clip_hm = cv2.resize(clip_heatmap.astype(np.float32), (50, 50)) if clip_heatmap.shape[0] > 50 else clip_heatmap
                    
                    phrases_data.append({
                        'id': idx,
                        'phrase': result['phrase'],
                        'confidence': float(result.get('confidence', 0.0)),
                        'alpha': float(result.get('alpha', 0.75)),
                        'bbox': result.get('bbox', {'x': 0, 'y': 0, 'width': 0, 'height': 0}),
                        'heatmap': hm.tolist(),
                        'clip_heatmap': clip_hm.tolist()
                    })
                except Exception as e:
                    print(f"Error processing phrase {idx}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Add a fallback entry
                    phrases_data.append({
                        'id': idx,
                        'phrase': result.get('phrase', 'unknown'),
                        'confidence': 0.0,
                        'alpha': 0.75,
                        'bbox': {'x': 0, 'y': 0, 'width': 0, 'height': 0},
                        'heatmap': [[0.0] * 50 for _ in range(50)],
                        'clip_heatmap': [[0.0] * 50 for _ in range(50)]
                    })
            
            return json.dumps({
                'image': f'data:image/png;base64,{img_str}',
                'image_size': {'width': image.width, 'height': image.height},
                'phrases': phrases_data
            }, separators=(',', ':'))
        except Exception as e:
            print(f"Error in prepare_results_json: {e}")
            import traceback
            traceback.print_exc()
            return json.dumps({'error': str(e)})
    
    def export_results(self, image, caption, results_json):
        if not results_json or results_json == "{}": return None, "No data"
        timestamp = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
        img_path = f"outputs/res_{timestamp}.jpg"
        image.save(img_path)
        return img_path, f"Saved to {img_path}"


def create_d3_html():
    """Create D3.js visualization component - Enhanced UI"""
    return '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body { font-family: 'Segoe UI', sans-serif; margin: 0; background: transparent; color: #374151; }
        
        .loading-state {
            height: 300px; display: flex; align-items: center; justify-content: center;
            flex-direction: column; color: #9ca3af; background: #f9fafb;
            border: 2px dashed #e5e7eb; border-radius: 12px; margin: 10px;
        }
        
        #main-view { display: none; padding: 10px; gap: 16px; flex-direction: column; }
        
        .controls {
            display: flex; align-items: center; gap: 10px; 
            background: white; padding: 10px; border-radius: 8px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }
        select {
            flex: 1; padding: 8px; border: 1px solid #d1d5db; border-radius: 6px;
            font-size: 14px; outline: none;
        }
        select:focus { border-color: #6366f1; }
        
        .viz-grid {
            display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
        }
        
        .panel {
            background: white; border-radius: 10px; padding: 12px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); border: 1px solid #f3f4f6;
        }
        .panel-header {
            font-size: 13px; font-weight: 600; color: #6b7280; margin-bottom: 8px;
            display: flex; justify-content: space-between;
        }
        .canvas-container {
            position: relative; width: 100%; display: flex; justify-content: center;
            background: #f9fafb; border-radius: 6px; overflow: hidden;
        }
        canvas { max-width: 100%; max-height: 350px; object-fit: contain; }
        
        .badge {
            background: #e0e7ff; color: #4338ca; padding: 2px 8px; 
            border-radius: 10px; font-size: 10px;
        }
    </style>
</head>
<body>
    <div id="loading" class="loading-state">
        <div style="font-size: 24px; margin-bottom: 8px;">👋</div>
        <div>Ready to visualize</div>
    </div>

    <div id="main-view">
        <div class="controls">
            <span style="font-size: 14px; font-weight: 500;">Select Phrase:</span>
            <select id="phraseSelect"></select>
        </div>

        <div class="viz-grid">
            <div class="panel">
                <div class="panel-header">
                    <span>Ensemble Attention (Ours)</span>
                    <span class="badge">Recommended</span>
                </div>
                <div class="canvas-container">
                    <canvas id="ensembleCanvas"></canvas>
                </div>
            </div>
            <div class="panel">
                <div class="panel-header">
                    <span>Standard CLIP Baseline</span>
                </div>
                <div class="canvas-container">
                    <canvas id="clipCanvas"></canvas>
                </div>
            </div>
        </div>
    </div>

    <script>
        let currentData = null;
        let currentPhraseId = 0;

        window.loadData = function(jsonStr) {
            try {
                const data = JSON.parse(jsonStr);
                if (data.phrases && data.phrases.length > 0) {
                    currentData = data;
                    init();
                }
            } catch (e) { console.error(e); }
        };

        function init() {
            document.getElementById('loading').style.display = 'none';
            document.getElementById('main-view').style.display = 'flex';
            
            const select = document.getElementById('phraseSelect');
            select.innerHTML = '';
            currentData.phrases.forEach((p, i) => {
                const opt = document.createElement('option');
                opt.value = i;
                opt.text = `${i+1}. ${p.phrase}`;
                select.add(opt);
            });
            
            select.onchange = (e) => {
                currentPhraseId = parseInt(e.target.value);
                render();
            };
            
            // Listen for external clicks
            window.addEventListener('message', (e) => {
                if (e.data.type === 'phraseClick') {
                    select.value = e.data.id;
                    currentPhraseId = e.data.id;
                    render();
                }
            });

            render();
        }

        function render() {
            const p = currentData.phrases[currentPhraseId];
            draw('ensembleCanvas', p.heatmap, p.bbox);
            draw('clipCanvas', p.clip_heatmap, p.bbox);
        }

        function draw(id, heatmap, bbox) {
            const cvs = document.getElementById(id);
            const ctx = cvs.getContext('2d');
            const parent = cvs.parentElement;
            
            // Layout calc
            const aspect = currentData.image_size.width / currentData.image_size.height;
            cvs.width = parent.clientWidth;
            cvs.height = cvs.width / aspect;

            const img = new Image();
            img.onload = () => {
                ctx.drawImage(img, 0, 0, cvs.width, cvs.height);
                
                // Heatmap Overlay
                const rows = heatmap.length;
                const cols = heatmap[0].length;
                const cw = cvs.width / cols;
                const ch = cvs.height / rows;

                ctx.globalAlpha = 0.55;
                for(let i=0; i<rows; i++) {
                    for(let j=0; j<cols; j++) {
                        const v = heatmap[i][j];
                        if (v > 0.15) {
                            ctx.fillStyle = valToColor(v);
                            ctx.fillRect(j*cw, i*ch, cw+1, ch+1);
                        }
                    }
                }
                
                // BBox
                ctx.globalAlpha = 1.0;
                const sx = cvs.width / currentData.image_size.width;
                const sy = cvs.height / currentData.image_size.height;
                ctx.strokeStyle = '#2ecc71';
                ctx.lineWidth = 3;
                ctx.shadowColor = 'black'; ctx.shadowBlur = 4;
                ctx.strokeRect(bbox.x*sx, bbox.y*sy, bbox.width*sx, bbox.height*sy);
                ctx.shadowBlur = 0;
            };
            img.src = currentData.image;
        }

        function valToColor(v) {
            // Jet-like map
            v = Math.max(0, Math.min(1, v));
            const r = Math.min(255, Math.max(0, 255 * (1.5 - Math.abs(1 - 4 * (v - 0.5)))));
            const g = Math.min(255, Math.max(0, 255 * (1.5 - Math.abs(1 - 4 * (v - 0.25)))));
            const b = Math.min(255, Math.max(0, 255 * (1.5 - Math.abs(1 - 4 * v))));
            return `rgb(${r},${g},${b})`;
        }
    </script>
</body>
</html>
'''

def create_interface():
    """Create the Optimized Gradio Interface"""
    app = CaptionGroundingApp()
    
    # Custom Theme: Professional & Soft
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        radius_size=gr.themes.sizes.radius_sm
    ).set(
        body_background_fill="#f8fafc",
        block_background_fill="#ffffff",
        block_shadow="0 4px 6px -1px rgba(0,0,0,0.05)",
        button_primary_background_fill="#4f46e5",
        button_primary_background_fill_hover="#4338ca"
    )

    css = """
    .gradio-container { min-height: 100vh; }
    h1 { color: #1e293b; font-weight: 800 !important; margin-bottom: 0 !important; }
    .subtitle { color: #64748b; margin-bottom: 20px; font-size: 1.1em; }
    
    /* Scrollable phrase list */
    .phrase-scroll { 
        max-height: 400px; 
        overflow-y: auto; 
        padding-right: 4px;
    }
    .phrase-scroll::-webkit-scrollbar { width: 4px; }
    .phrase-scroll::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }
    
    /* Component adjustments */
    .stats-container { margin-bottom: 16px; }
    """

    with gr.Blocks(theme=theme, css=css, title="Grounding AI Dashboard") as demo:
        
        # --- Header ---
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("# 👁️ Visual Grounding AI\n<div class='subtitle'>Adaptive Phrase Localization System</div>")
        
        # --- Main Layout (Left: Controls, Right: Visuals) ---
        with gr.Row():
            
            # === LEFT COLUMN: Controls ===
            with gr.Column(scale=3):
                with gr.Group():
                    gr.Markdown("### 1. Image Input")
                    input_image = gr.Image(type="pil", label="Upload", height=280, sources=["upload", "clipboard"])
                    process_btn = gr.Button("🚀 Analyze Image", variant="primary", size="lg")
                
                with gr.Accordion("📝 Edit Caption", open=False):
                    caption_editor = gr.Textbox(lines=3, label="Current Caption", placeholder="Process image first...")
                    reprocess_btn = gr.Button("🔄 Reprocess", variant="secondary")
                
                # Export & Hidden Outputs
                with gr.Group(visible=False) as export_group:
                    gr.Markdown("### 💾 Export")
                    export_btn = gr.Button("Download Result")
                    export_status = gr.Textbox(show_label=False, container=False)
                
                # Hidden data carriers
                caption_output = gr.Textbox(visible=False)
                d3_data = gr.Textbox(visible=False, value="{}")

            # === RIGHT COLUMN: Visualization Dashboard ===
            with gr.Column(scale=7):
                
                # Upper: Visualizations
                with gr.Tabs():
                    with gr.Tab("🔥 Interactive Analysis", id="tab_interactive"):
                        gr.HTML(value=create_d3_html(), label="Interactive Interface", elem_id="d3_view")
                    
                    with gr.Tab("📦 Static Result", id="tab_static"):
                        with gr.Row():
                            bbox_viz = gr.Image(label="Bounding Boxes", interactive=False)
                            heatmap_viz = gr.Image(label="Heatmap Grid", interactive=False)

                # Lower: Data Insights
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### 📊 Statistics")
                        stats_display = gr.HTML()
                        
                    with gr.Column(scale=7):
                        gr.Markdown("### 📋 Detected Phrases")
                        with gr.Group(elem_classes="phrase-scroll"):
                            phrases_display = gr.HTML()

        # --- Footer Examples ---
        with gr.Accordion("📸 Try Examples", open=False):
            gr.Markdown("Click an image below to test the system.")
            example_images = [str(p) for p in Path("data").glob("*") if p.suffix.lower() in ['.jpg', '.png']] if Path("data").exists() else []
            if example_images:
                gr.Examples(examples=example_images[:4], inputs=input_image)

        # --- Event Wiring ---
        outputs = [
            caption_output, phrases_display, bbox_viz, heatmap_viz, 
            stats_display, d3_data, export_group, caption_editor
        ]
        
        # 1. Process Image
        process_btn.click(
            fn=app.process_image,
            inputs=[input_image],
            outputs=outputs
        ).then(
            # Send data to D3 via JS injection
            fn=None, inputs=[d3_data], 
            js="(data) => { if(window.frames[0]) window.frames[0].loadData(data); }"
        )
        
        # 2. Reprocess
        reprocess_btn.click(
            fn=lambda img, cap: app.process_image(img, True, cap),
            inputs=[input_image, caption_editor],
            outputs=outputs
        ).then(
            fn=None, inputs=[d3_data], 
            js="(data) => { if(window.frames[0]) window.frames[0].loadData(data); }"
        )
        
        # 3. Export
        export_btn.click(
            fn=app.export_results,
            inputs=[input_image, caption_editor, d3_data],
            outputs=[bbox_viz, export_status]
        )

    return demo

if __name__ == "__main__":
    print("Starting Optimized Dashboard...")
    demo = create_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)