import os
import json
from datasets import load_dataset
from tqdm import tqdm

def prepare_refcoco_final(output_dir="data/refcoco", max_samples=None):
    """
    针对 COCO-Ref 嵌套结构 (samples -> sentences) 的专用数据准备脚本
    """
    print(f"🚀 开始处理 RefCOCO 数据 (COCO-Ref 格式)...")
    
    # 1. 创建目录
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 2. 加载数据集
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    print("📥 正在加载数据集...")
    try:
        # 依然尝试加载 refcoco-m，假设它返回的是你描述的结构
        # 如果你是在用本地 json 或其他 dataset，请确保变量名 ds 对应那个数据源
        ds = load_dataset("moondream/refcoco-m", split="validation")
    except Exception as e:
        print(f"❌ 数据集加载失败: {e}")
        return

    formatted_data = []
    
    # 计数器
    processed_images = 0
    total_expressions = 0
    
    print(f"💾 开始解析数据...")
    
    # 遍历数据集中的每一张图
    for i, item in tqdm(enumerate(ds)):
        if max_samples and processed_images >= max_samples:
            break
            
        try:
            # 1. 获取基础信息
            # 注意：根据你的描述，file_name 在 item 顶层
            # 如果 item 里没有 file_name，我们用 image_id 构造一个 COCO 风格的文件名
            if 'file_name' in item:
                file_name = item['file_name']
            else:
                # Fallback: 构造 COCO 2014 文件名
                img_id = item.get('image_id', i)
                file_name = f"COCO_train2014_{int(img_id):012d}.jpg"
            
            image_path = os.path.join(images_dir, file_name)
            
            # 2. 保存图片 (如果还没保存过)
            image = item['image']
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            if not os.path.exists(image_path):
                image.save(image_path)
            
            width, height = image.width, image.height
            processed_images += 1

            # 3. 解析 samples (这是你提供的核心结构)
            # 你的描述：item['samples'] 是一个列表
            samples = item.get('samples', [])
            
            # 针对 Moondream 数据集的特殊处理：
            # 有时 HF dataset 会把 json 字符串化，或者结构略有不同
            # 这里我们严格按照你提供的结构解析
            
            for sample in samples:
                # 提取 bbox: [x, y, w, h] (绝对坐标)
                raw_bbox = sample.get('bbox', [])
                if not raw_bbox or len(raw_bbox) < 4:
                    continue
                
                # 转换 bbox: [x, y, w, h] -> [x1, y1, x2, y2]
                # x2 = x + w, y2 = y + h
                x, y, w, h = raw_bbox
                bbox_xyxy = [x, y, x + w, y + h]
                
                # 提取 sentences
                sentences = sample.get('sentences', [])
                
                # 为每个句子创建一个评估条目
                for sentence in sentences:
                    entry = {
                        "file_name": file_name,
                        "file_path": f"images/{file_name}",
                        "image_id": item.get('image_id', i),
                        "width": width,
                        "height": height,
                        "caption": sentence,      # 描述文本
                        "bbox": bbox_xyxy,        # Ground Truth [x1, y1, x2, y2]
                        "category": sample.get('category', 'unknown')
                    }
                    formatted_data.append(entry)
                    total_expressions += 1
                    
        except Exception as e:
            print(f"⚠️ 跳过图片 {i}: {e}")
            continue

    # 4. 保存最终 JSON
    json_path = os.path.join(output_dir, "refcoco_val.json")
    with open(json_path, "w") as f:
        json.dump(formatted_data, f, indent=2)
        
    print(f"\n✅ 数据准备完成！")
    print(f"   处理图片数: {processed_images}")
    print(f"   生成条目数 (Caption-BBox Pairs): {total_expressions}")
    print(f"   输出文件: {json_path}")
    
    # 打印前 3 个条目供检查
    print("\n🔍 检查前 3 条生成的数据:")
    print(json.dumps(formatted_data[:3], indent=2))

if __name__ == "__main__":
    # 先跑 50 张图来测试
    prepare_refcoco_final(max_samples=50)