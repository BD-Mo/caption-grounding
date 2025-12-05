import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub
dataset = fo.Dataset.from_dir("C:/Users/BDMoUS/Desktop/ECS289H/Final/Code/caption-grounding/final_final_datasett", fo.types.FiftyOneDataset)
session = fo.launch_app(dataset, auto=False)
session.open_tab()
session.wait() 