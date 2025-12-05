"""
检查RefCOCO数据集的实际结构
"""
from datasets import load_dataset
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("Loading dataset...")
ds = load_dataset("moondream/refcoco-m", split="validation")

print(f"\nTotal samples: {len(ds)}")
print("\nFirst sample structure:")
sample = ds[0]

print("\nTop-level keys:")
print(sample.keys())

print("\n\nDetailed structure:")
for key, value in sample.items():
    if key == 'image':
        print(f"{key}: <PIL.Image>")
    elif isinstance(value, list):
        print(f"{key}: list with {len(value)} items")
        if len(value) > 0:
            print(f"  First item type: {type(value[0])}")
            if isinstance(value[0], dict):
                print(f"  First item keys: {value[0].keys()}")
                for k, v in value[0].items():
                    print(f"    {k}: {type(v).__name__} = {v if not isinstance(v, (list, dict)) else '...'}")
    else:
        print(f"{key}: {type(value).__name__} = {value}")

print("\n\n" + "="*70)
print("Use this info to fix the download script!")
print("="*70)
