import os
import json
from datasets import load_dataset
from tqdm import tqdm
import shutil

def download_full_refcoco(output_dir="data/refcoco"):
    """
    下载完整的 RefCOCO 验证集 (无数量限制)
    """
    print(f"🚀 开始全量下载 RefCOCO 数据...")
    
    # 1. 创建目录
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 2. 加载数据集 (使用国内镜像)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    print("📥 正在连接 Hugging Face (moondream/refcoco-m)...")
    try:
        ds = load_dataset("moondream/refcoco-m", split="validation")
    except Exception as e:
        print(f"❌ 数据集加载失败: {e}")
        return

    formatted_data = []
    print(f"📊 数据集总大小: {len(ds)} 张图片")
    
    # 3. 遍历并保存 (全量)
    for i, item in tqdm(enumerate(ds), total=len(ds), desc="Processing"):
        try:
            # 文件名处理
            if 'file_name' in item:
                file_name = item['file_name']
            else:
                img_id = item.get('image_id', i)
                file_name = f"COCO_train2014_{int(img_id):012d}.jpg"
            
            image_path = os.path.join(images_dir, file_name)
            
            # 保存图片 (如果不存在才保存，避免重复下载)
            if not os.path.exists(image_path):
                image = item['image']
                if image.mode != "RGB":
                    image = image.convert("RGB")
                image.save(image_path)
            
            width, height = item['image'].width, item['image'].height

            # 解析 samples
            samples = item.get('samples', [])
            for sample in samples:
                raw_bbox = sample.get('bbox', [])
                if len(raw_bbox) < 4: continue
                
                # [x, y, w, h] -> [x1, y1, x2, y2]
                x, y, w, h = raw_bbox
                bbox_xyxy = [x, y, x + w, y + h]
                
                sentences = sample.get('sentences', [])
                for sentence in sentences:
                    formatted_data.append({
                        "file_name": file_name,
                        "file_path": f"images/{file_name}",
                        "image_id": item.get('image_id', i),
                        "width": width,
                        "height": height,
                        "caption": sentence,
                        "bbox": bbox_xyxy
                    })
                    
        except Exception as e:
            continue

    # 4. 保存 JSON
    json_path = os.path.join(output_dir, "refcoco_full_val.json")
    with open(json_path, "w") as f:
        json.dump(formatted_data, f, indent=2)
        
    print(f"\n✅ 全量数据准备完成！")
    print(f"   图片总数: {len(ds)}")
    print(f"   测试样本数 (Pairs): {len(formatted_data)}")
    print(f"   JSON保存位置: {json_path}")

if __name__ == "__main__":
    download_full_refcoco()