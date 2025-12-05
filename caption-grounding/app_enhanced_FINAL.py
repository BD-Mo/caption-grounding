"""
Enhanced Caption Grounding System - Interactive Version v2
新增功能：
1. 点击phrase显示对应的可视化遮罩 (修复为叠加热力图)
2. 修复D3可视化显示问题
3. 添加phrase hover效果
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from models.caption_generator import CaptionGenerator
from models.phrase_segmenter import PhraseSegmenter
from models.grounding_module import VisualGroundingModule


class CaptionGroundingApp:
    """Enhanced application with interactive phrase visualization"""
    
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
        
        # Store current processing results
        self.current_image = None
        self.current_results = []
        
        print("✓ System ready!")
    
    def process_image(self, image):
        """Process uploaded image through complete pipeline"""
        if image is None:
            return self._empty_results()
        
        try:
            print("[DEBUG] Generating caption...")
            caption = self.caption_generator.generate_caption(
                image,
                max_new_tokens=100,
                num_beams=8
            )
            print(f"[DEBUG] Caption generated: {caption}")
            
            print("[DEBUG] Extracting phrases...")
            segmenter_result = self.phrase_segmenter.extract_with_context(caption)
            phrases = [p['text'] for p in segmenter_result['phrases']]
            print(f"[DEBUG] Extracted {len(phrases)} phrases: {phrases}")
            
            if not phrases:
                return self._no_phrases_results(caption, image)
            
            print("[DEBUG] Grounding phrases...")
            grounding_results = self.grounding_module.ground_phrases_batch(
                image,
                phrases,
                caption
            )
            print(f"[DEBUG] Grounding complete, got {len(grounding_results)} results")
            
            # Store for interactive use
            self.current_image = image
            self.current_results = grounding_results
            
            # Create visualizations
            print("[DEBUG] Creating visualizations...")
            vis_bbox = self.create_visualization(image, grounding_results)
            vis_heatmap = self.create_heatmap_visualization(image, grounding_results)
            
            # Create phrase selector dropdown choices
            phrase_choices = [(f"{i+1}. {r['phrase']}", i) for i, r in enumerate(grounding_results)]
            
            # Create initial interactive visualization (first phrase)
            interactive_vis = self.create_single_phrase_visualization(image, grounding_results[0], 0)
            
            # Create phrase list HTML
            phrases_html = self.create_phrase_list_html(grounding_results)
            
            # Create stats
            stats_html = self.create_stats_html(grounding_results)
            
            # Prepare D3 data
            d3_data = self.prepare_results_json(image, grounding_results)
            
            print("[DEBUG] Processing complete!")
            return (
                caption,                         # caption_output
                gr.update(choices=phrase_choices, value=0, visible=True),  # phrase_selector
                interactive_vis,                 # interactive_display
                phrases_html,                    # phrases_display
                vis_bbox,                        # bbox_visualization
                vis_heatmap,                     # heatmap_visualization
                stats_html,                      # stats_display
                d3_data,                         # d3_data
                gr.update(visible=True),         # export_group
                caption,                         # caption_editor
                image,                           # stored_image (hidden)
                json.dumps(grounding_results, default=str)  # stored_results (hidden)
            )
        except Exception as e:
            print(f"\n[ERROR] process_image failed: {e}")
            import traceback
            traceback.print_exc()
            
            error_html = f'''
            <div style="background: #fee2e2; border: 2px solid #ef4444; border-radius: 8px; padding: 16px; color: #991b1b;">
                <strong>❌ Processing Error:</strong><br/>
                {str(e)}
            </div>
            '''
            return (
                f"Error: {str(e)}",
                gr.update(choices=[], visible=False),
                None,
                error_html,
                image,
                image,
                error_html,
                "{}",
                gr.update(visible=False),
                "",
                None,
                "[]"
            )
    
    def update_interactive_visualization(self, phrase_idx, stored_image, stored_results_str):
        """Update visualization when phrase is selected"""
        try:
            print(f"\n[DEBUG] update_interactive_visualization called")
            
            # 1. 优先尝试使用内存中的数据 (self.current_results)
            # 这样可以获取到完整的 numpy heatmap 数组，避免 JSON 序列化带来的数据丢失
            if hasattr(self, 'current_results') and self.current_results and phrase_idx is not None:
                if 0 <= phrase_idx < len(self.current_results):
                    print("[DEBUG] Using in-memory results")
                    result = self.current_results[phrase_idx]
                    # 如果内存中有图就用内存的，否则用传入的
                    image = self.current_image if self.current_image is not None else stored_image
                    return self.create_single_phrase_visualization(image, result, phrase_idx)
            
            # 2. 如果内存数据不可用，尝试使用存储的 JSON 数据
            if stored_image is None or not stored_results_str or stored_results_str == "[]":
                print("[DEBUG] Missing data, returning None")
                return None
            
            # Parse results
            results = json.loads(stored_results_str)
            
            if phrase_idx is None or phrase_idx >= len(results):
                phrase_idx = 0
            
            # Use stored image
            image = stored_image
            result = results[phrase_idx]
            
            return self.create_single_phrase_visualization(image, result, phrase_idx)
            
        except Exception as e:
            print(f"[ERROR] update_interactive_visualization failed: {e}")
            import traceback
            traceback.print_exc()
            # Last resort: return the original image
            return stored_image
    
    def create_single_phrase_visualization(self, image, result, phrase_idx):
        """显示单个phrase的热力图并叠加在原图上 (Blended Heatmap)"""
        try:
            print(f"[DEBUG] Creating blended heatmap for phrase: {result['phrase']}")
            
            # 1. 准备原图
            img_array = np.array(image)
            img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            H, W = img_cv.shape[:2]
        
            # 2. 获取 Heatmap
            # 优先获取 'heatmap'，如果没有尝试 'mask'
            heatmap = result.get('heatmap', result.get('mask'))
            
            # 如果是列表（从JSON加载），转为numpy
            if isinstance(heatmap, list):
                heatmap = np.array(heatmap)
                
            if heatmap is None:
                return image
            
            # 3. 处理热力图
            # 确保是float类型
            heatmap = heatmap.astype(np.float32)
            
            # 将heatmap调整为原图大小
            heatmap_resized = cv2.resize(heatmap, (W, H))
            
            # 应用颜色映射 (JET Colormap)
            heatmap_colored = cv2.applyColorMap(
                (heatmap_resized * 255).astype(np.uint8), 
                cv2.COLORMAP_JET
            )
        
            # 4. 混合图片 (0.5原图 + 0.5热力图)
            blended = cv2.addWeighted(img_cv, 0.5, heatmap_colored, 0.5, 0)
            
            # 5. 转回RGB并添加文字标签
            blended_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
            
            label = f"{phrase_idx+1}. {result['phrase']}"
            # 文字描边（白色，增强对比度）
            cv2.putText(blended_rgb, label, (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
            # 文字主体（黑色）
            cv2.putText(blended_rgb, label, (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        
            return Image.fromarray(blended_rgb)
            
        except Exception as e:
            print(f"[ERROR] create_single_phrase_visualization failed: {e}")
            import traceback
            traceback.print_exc()
            return image
    
    def create_simple_crop_visualization(self, image, result, phrase_idx):
        """(Legacy) Create a simple visualization by cropping and highlighting the bbox region"""
        # 保留此函数作为备用，但主流程不再调用它
        return self.create_visualization(image, [result])
    
    def _empty_results(self):
        return (
            "", gr.update(choices=[], visible=False), None, "", 
            None, None, "", "{}", gr.update(visible=False), "", None, "[]"
        )
    
    def _no_phrases_results(self, caption, image):
        no_phrase_html = "<div class='p-4 text-gray-500'>No groundable phrases found</div>"
        return (
            caption, gr.update(choices=[], visible=False), image, no_phrase_html,
            image, image, "", "{}", gr.update(visible=False), caption, image, "[]"
        )
    
    def create_visualization(self, image, results):
        """Create visualization with numbered bounding boxes"""
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        overlay = img_cv.copy()
        
        colors = [
            (46, 204, 113), (52, 152, 219), (155, 89, 182), 
            (241, 196, 15), (231, 76, 60), (26, 188, 156)
        ]
        
        for idx, result in enumerate(results):
            color = colors[idx % len(colors)]
            bbox = result['bbox']
            x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
            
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
            
            label = f"{idx+1}. {result['phrase'][:20]}..."
            cv2.putText(output_img, label, (x_s+10, y_s+40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
            cv2.putText(output_img, label, (x_s+10, y_s+40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
        return Image.fromarray(output_img)
    
    def create_phrase_list_html(self, results):
        """Create HTML list of phrases"""
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#f1c40f', '#e74c3c', '#1abc9c']
        
        html = '<div style="display: flex; flex-direction: column; gap: 8px;">'
        
        for idx, result in enumerate(results):
            color = colors[idx % len(colors)]
            conf = result.get('confidence', 0)
            bar_color = '#10b981' if conf > 0.7 else ('#f59e0b' if conf > 0.5 else '#ef4444')
            
            html += f'''
            <div style="background: white; border-radius: 8px; border-left: 4px solid {color}; padding: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: 600; font-size: 14px; color: #1f2937;">{idx+1}. {result['phrase']}</span>
                    <span style="font-size: 11px; background: #f3f4f6; color: #4b5563; padding: 2px 6px; border-radius: 4px;">α={result.get('alpha', 0.75):.2f}</span>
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
        """Create statistics summary"""
        if not results: return ""
        
        confs = [r.get('confidence', 0) for r in results]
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
                <div style="font-size: 24px; font-weight: 700; color: #d97706;">{np.mean([r.get('alpha', 0.75) for r in results]):.2f}</div>
                <div style="font-size: 11px; color: #6b7280; font-weight: 500;">AVG ADAPTIVE α</div>
            </div>
        </div>
        '''
    
    def prepare_results_json(self, image, results):
        """Prepare results for D3.js"""
        try:
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            phrases_data = []
            for idx, result in enumerate(results):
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
                
                hm = cv2.resize(heatmap.astype(np.float32), (50, 50))
                clip_hm = cv2.resize(clip_heatmap.astype(np.float32), (50, 50))
                
                phrases_data.append({
                    'id': idx,
                    'phrase': result['phrase'],
                    'confidence': float(result.get('confidence', 0.0)),
                    'alpha': float(result.get('alpha', 0.75)),
                    'bbox': result.get('bbox', {'x': 0, 'y': 0, 'width': 0, 'height': 0}),
                    'heatmap': hm.tolist(),
                    'clip_heatmap': clip_hm.tolist()
                })
            
            return json.dumps({
                'image': f'data:image/png;base64,{img_str}',
                'image_size': {'width': image.width, 'height': image.height},
                'phrases': phrases_data
            })
        except Exception as e:
            print(f"Error in prepare_results_json: {e}")
            return json.dumps({'error': str(e)})
    
    def export_results(self, image, caption, results_json):
        if not results_json or results_json == "{}": return None, "No data"
        timestamp = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
        img_path = f"outputs/res_{timestamp}.jpg"
        image.save(img_path)
        return img_path, f"Saved to {img_path}"


def create_interface():
    """Create the Interactive Gradio Interface"""
    app = CaptionGroundingApp()
    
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
    .phrase-scroll { 
        max-height: 400px; 
        overflow-y: auto; 
        padding-right: 4px;
    }
    .phrase-scroll::-webkit-scrollbar { width: 4px; }
    .phrase-scroll::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }
    """

    with gr.Blocks(theme=theme, css=css, title="Interactive Grounding Dashboard") as demo:
        
        gr.Markdown("# 👁️ Visual Grounding AI\n<div class='subtitle'>Interactive Phrase Localization System</div>")
        
        with gr.Row():
            # LEFT: Controls
            with gr.Column(scale=3):
                with gr.Group():
                    gr.Markdown("### 1. Image Input")
                    input_image = gr.Image(type="pil", label="Upload Image", height=280, sources=["upload", "clipboard"])
                    process_btn = gr.Button("🚀 Analyze Image", variant="primary", size="lg")
                
                with gr.Accordion("📝 Edit Caption", open=False):
                    caption_editor = gr.Textbox(lines=3, label="Current Caption", placeholder="Process image first...")
                
                # Hidden data storage
                caption_output = gr.Textbox(visible=False)
                d3_data = gr.Textbox(visible=False, value="{}")
                stored_image = gr.Image(visible=False, type="pil")
                stored_results = gr.Textbox(visible=False, value="[]")
                
                with gr.Group(visible=False) as export_group:
                    gr.Markdown("### 💾 Export")
                    export_btn = gr.Button("Download Result")
                    export_status = gr.Textbox(show_label=False, container=False)

            # RIGHT: Visualizations
            with gr.Column(scale=7):
                with gr.Tabs() as tabs:
                    with gr.Tab("🎯 Interactive Visualization"):
                        gr.Markdown("### Select a phrase to visualize")
                        phrase_selector = gr.Dropdown(
                            label="Phrase Selector",
                            choices=[],
                            visible=False,
                            interactive=True
                        )
                        interactive_display = gr.Image(label="Click phrases to see regions", interactive=False)
                    
                    with gr.Tab("📦 All Phrases"):
                        with gr.Row():
                            bbox_viz = gr.Image(label="Bounding Boxes", interactive=False)
                            heatmap_viz = gr.Image(label="Heatmap Grid", interactive=False)

                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### 📊 Statistics")
                        stats_display = gr.HTML()
                        
                    with gr.Column(scale=7):
                        gr.Markdown("### 📋 Detected Phrases")
                        with gr.Group(elem_classes="phrase-scroll"):
                            phrases_display = gr.HTML()

        # Event handlers
        outputs = [
            caption_output, phrase_selector, interactive_display,
            phrases_display, bbox_viz, heatmap_viz, 
            stats_display, d3_data, export_group, caption_editor,
            stored_image, stored_results
        ]
        
        # Process image
        process_btn.click(
            fn=app.process_image,
            inputs=[input_image],
            outputs=outputs
        )
        
        # Update visualization when phrase is selected
        phrase_selector.change(
            fn=app.update_interactive_visualization,
            inputs=[phrase_selector, stored_image, stored_results],
            outputs=[interactive_display]
        )
        
        # Export
        export_btn.click(
            fn=app.export_results,
            inputs=[input_image, caption_editor, d3_data],
            outputs=[bbox_viz, export_status]
        )

    return demo


if __name__ == "__main__":
    print("Starting Interactive Grounding Dashboard...")
    demo = create_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=True)