"""
Setup and Dependency Checker
环境安装与依赖检查脚本
"""

import subprocess
import sys
from pathlib import Path


def check_python_version():
    """检查Python版本"""
    print("🔍 Checking Python version...")
    version = sys.version_info
    
    if version.major == 3 and version.minor >= 8:
        print(f"   ✅ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ❌ Python {version.major}.{version.minor}.{version.micro}")
        print(f"   ⚠️  Python 3.8+ required!")
        return False


def check_package(package_name, import_name=None):
    """检查单个包是否安装"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        return True
    except ImportError:
        return False


def install_package(package):
    """安装单个包"""
    print(f"   📦 Installing {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def check_and_install_dependencies():
    """检查并安装所有依赖"""
    print("\n🔍 Checking dependencies...")
    
    # Core dependencies
    dependencies = {
        'torch': 'torch',
        'transformers': 'transformers',
        'open_clip_torch': 'open_clip',
        'spacy': 'spacy',
        'gradio': 'gradio',
        'opencv-python': 'cv2',
        'pillow': 'PIL',
        'numpy': 'numpy',
        'tqdm': 'tqdm',
        'datasets': 'datasets',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
    }
    
    missing = []
    
    for package, import_name in dependencies.items():
        if check_package(package, import_name):
            print(f"   ✅ {package}")
        else:
            print(f"   ❌ {package} (missing)")
            missing.append(package)
    
    if missing:
        print(f"\n📦 Installing {len(missing)} missing packages...")
        for package in missing:
            try:
                install_package(package)
                print(f"   ✅ {package} installed")
            except Exception as e:
                print(f"   ❌ Failed to install {package}: {e}")
                return False
    
    return True


def download_spacy_model():
    """下载spaCy模型"""
    print("\n🔍 Checking spaCy model...")
    
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
            print("   ✅ en_core_web_sm")
            return True
        except OSError:
            print("   📦 Downloading en_core_web_sm...")
            subprocess.check_call([
                sys.executable, "-m", "spacy", "download", "en_core_web_sm"
            ])
            print("   ✅ en_core_web_sm installed")
            return True
    except Exception as e:
        print(f"   ❌ Failed to download spaCy model: {e}")
        return False


def check_gpu():
    """检查GPU可用性"""
    print("\n🔍 Checking GPU...")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✅ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"   ✅ CUDA version: {torch.version.cuda}")
            print(f"   ✅ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("   ⚠️  No GPU found - will use CPU (slower)")
            print("   💡 For better performance, install CUDA and GPU-enabled PyTorch")
            return False
    except Exception as e:
        print(f"   ❌ Error checking GPU: {e}")
        return False


def create_directories():
    """创建必要的目录"""
    print("\n📁 Creating directories...")
    
    directories = [
        'data',
        'data/refcoco',
        'data/refcoco/images',
        'outputs',
        'outputs/refcoco_eval',
        'cache',
        'cache/models',
    ]
    
    for directory in directories:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {directory}")
    
    return True


def verify_models():
    """验证核心模型文件"""
    print("\n🔍 Verifying model files...")
    
    required_files = [
        'models/caption_generator.py',
        'models/phrase_segmenter.py',
        'models/grounding_module.py',
    ]
    
    all_exist = True
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} (missing)")
            all_exist = False
    
    return all_exist


def test_imports():
    """测试所有导入"""
    print("\n🔍 Testing imports...")
    
    try:
        print("   Testing core modules...")
        from models.caption_generator import CaptionGenerator
        print("   ✅ CaptionGenerator")
        
        from models.phrase_segmenter import PhraseSegmenter
        print("   ✅ PhraseSegmenter")
        
        from models.grounding_module import VisualGroundingModule
        print("   ✅ VisualGroundingModule")
        
        return True
    except Exception as e:
        print(f"   ❌ Import failed: {e}")
        return False


def print_next_steps():
    """打印后续步骤"""
    print("\n" + "="*70)
    print("✨ SETUP COMPLETE!")
    print("="*70)
    print("\n📚 Quick Start Guide:\n")
    
    print("1️⃣  Launch Interactive Interface:")
    print("   python run.py interface")
    print("   → Visit http://localhost:7860\n")
    
    print("2️⃣  Download RefCOCO Dataset:")
    print("   python run.py download-refcoco --max-samples 100")
    print("   → Quick test with 100 samples\n")
    
    print("3️⃣  Run Evaluation:")
    print("   python run.py evaluate --max-images 50")
    print("   → Test on 50 images first\n")
    
    print("4️⃣  Batch Processing:")
    print("   python run.py batch data/my_images/")
    print("   → Process folder of images\n")
    
    print("5️⃣  Full Experiment Pipeline:")
    print("   python run.py full-experiment")
    print("   → Complete workflow for paper\n")
    
    print("="*70)
    print("📖 For detailed guide, see: README_COMPLETE.md")
    print("="*70 + "\n")


def main():
    """主函数"""
    print("="*70)
    print("CAPTION GROUNDING SYSTEM - SETUP & VERIFICATION")
    print("="*70)
    
    checks = []
    
    # Check Python version
    checks.append(("Python version", check_python_version()))
    
    # Install dependencies
    checks.append(("Dependencies", check_and_install_dependencies()))
    
    # Download spaCy model
    checks.append(("spaCy model", download_spacy_model()))
    
    # Check GPU
    gpu_available = check_gpu()
    
    # Create directories
    checks.append(("Directories", create_directories()))
    
    # Verify model files
    checks.append(("Model files", verify_models()))
    
    # Test imports
    checks.append(("Imports", test_imports()))
    
    # Print summary
    print("\n" + "="*70)
    print("SETUP SUMMARY")
    print("="*70)
    
    all_passed = True
    for name, passed in checks:
        status = "✅" if passed else "❌"
        print(f"{status} {name}")
        if not passed:
            all_passed = False
    
    if gpu_available:
        print("✅ GPU acceleration (optional)")
    else:
        print("⚠️  GPU not available (will use CPU)")
    
    print("="*70)
    
    if all_passed:
        print("\n🎉 All checks passed!")
        print_next_steps()
        return 0
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
