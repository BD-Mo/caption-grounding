"""
Quick Launch Script - 快速启动脚本
一键运行系统的各种功能

Usage:
    python run.py --help
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_interface():
    """启动交互式界面"""
    print("🚀 Launching Enhanced Gradio Interface...")
    print("   Visit: http://localhost:7860")
    print("   Press Ctrl+C to stop\n")
    subprocess.run([sys.executable, "app_enhanced.py"])


def run_batch(folder, **kwargs):
    """运行批量处理"""
    print(f"📊 Processing folder: {folder}\n")
    
    cmd = [sys.executable, "batch_processor.py", folder]
    
    if kwargs.get('min_phrases'):
        cmd.extend(['--min-phrases', str(kwargs['min_phrases'])])
    if kwargs.get('max_phrases'):
        cmd.extend(['--max-phrases', str(kwargs['max_phrases'])])
    if kwargs.get('output'):
        cmd.extend(['--output', kwargs['output']])
    if kwargs.get('html'):
        cmd.extend(['--html', kwargs['html']])
    if kwargs.get('sort'):
        cmd.extend(['--sort', kwargs['sort']])
    
    subprocess.run(cmd)


def download_refcoco(**kwargs):
    """下载RefCOCO数据集"""
    print("🔽 Downloading RefCOCO dataset...\n")
    
    cmd = [sys.executable, "download_refcoco_fixed.py"]
    
    if kwargs.get('output_dir'):
        cmd.extend(['--output-dir', kwargs['output_dir']])
    if kwargs.get('max_samples'):
        cmd.extend(['--max-samples', str(kwargs['max_samples'])])
    
    subprocess.run(cmd)


def run_evaluation(**kwargs):
    """运行RefCOCO评估"""
    refcoco_json = kwargs.get('refcoco_json', 'data/refcoco/refcoco_val.json')
    
    if not Path(refcoco_json).exists():
        print(f"❌ RefCOCO JSON not found: {refcoco_json}")
        print("\n💡 Run: python run.py download-refcoco")
        return
    
    print(f"🎯 Running RefCOCO evaluation...")
    print(f"   Dataset: {refcoco_json}\n")
    
    cmd = [sys.executable, "evaluate_refcoco_enhanced.py", '--refcoco-json', refcoco_json]
    
    if kwargs.get('max_images'):
        cmd.extend(['--max-images', str(kwargs['max_images'])])
    if kwargs.get('method'):
        cmd.extend(['--method', kwargs['method']])
    if kwargs.get('output_dir'):
        cmd.extend(['--output-dir', kwargs['output_dir']])
    
    subprocess.run(cmd)


def run_full_experiment():
    """运行完整实验流程"""
    print("="*70)
    print("RUNNING COMPLETE EXPERIMENT PIPELINE")
    print("="*70)
    print("\nThis will:")
    print("  1. Download RefCOCO dataset (500 samples)")
    print("  2. Run quick test (50 samples)")
    print("  3. Run full evaluation (all methods + ablations)")
    print("  4. Generate batch report")
    print("\nEstimated time: ~1 hour (with GPU)")
    print("="*70)
    
    response = input("\nContinue? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    # Step 1: Download dataset
    print("\n" + "="*70)
    print("STEP 1: Downloading RefCOCO Dataset")
    print("="*70 + "\n")
    download_refcoco(max_samples=500)
    
    # Step 2: Quick test
    print("\n" + "="*70)
    print("STEP 2: Quick Test (50 samples)")
    print("="*70 + "\n")
    run_evaluation(max_images=50, method='adaptive')
    
    # Step 3: Full evaluation
    print("\n" + "="*70)
    print("STEP 3: Full Evaluation")
    print("="*70 + "\n")
    run_evaluation(method='all')
    
    # Step 4: Batch report
    print("\n" + "="*70)
    print("STEP 4: Generating Batch Report")
    print("="*70 + "\n")
    run_batch(
        'data/refcoco/images',
        max_phrases=10,
        output='outputs/refcoco_batch.json',
        html='outputs/refcoco_batch.html',
        sort='asc'
    )
    
    print("\n" + "="*70)
    print("✅ COMPLETE EXPERIMENT FINISHED!")
    print("="*70)
    print("\n📁 Check these files:")
    print("  • outputs/refcoco_eval/evaluation_summary.json")
    print("  • outputs/refcoco_eval/comparison_chart.png")
    print("  • outputs/refcoco_eval/results_latex.tex")
    print("  • outputs/refcoco_batch.html")
    print("\n💡 Open the HTML file in your browser for visual report")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Quick Launch Script for Caption Grounding System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Launch interactive interface
  python run.py interface

  # Download RefCOCO dataset
  python run.py download-refcoco
  python run.py download-refcoco --max-samples 100

  # Run batch processing
  python run.py batch data/my_images/
  python run.py batch data/my_images/ --min-phrases 2 --max-phrases 10

  # Run RefCOCO evaluation
  python run.py evaluate
  python run.py evaluate --max-images 100
  python run.py evaluate --method adaptive

  # Run complete experiment pipeline
  python run.py full-experiment
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Interface command
    subparsers.add_parser('interface', help='Launch interactive Gradio interface')
    
    # Batch processing command
    batch_parser = subparsers.add_parser('batch', help='Run batch processing')
    batch_parser.add_argument('folder', type=str, help='Image folder path')
    batch_parser.add_argument('--min-phrases', type=int, default=0)
    batch_parser.add_argument('--max-phrases', type=int, default=100)
    batch_parser.add_argument('--output', type=str, default='outputs/batch_results.json')
    batch_parser.add_argument('--html', type=str, default='outputs/batch_report.html')
    batch_parser.add_argument('--sort', type=str, choices=['asc', 'desc'], default='asc')
    
    # Download RefCOCO command
    download_parser = subparsers.add_parser('download-refcoco', help='Download RefCOCO dataset')
    download_parser.add_argument('--output-dir', type=str, default='data/refcoco')
    download_parser.add_argument('--max-samples', type=int, default=None)
    
    # Evaluation command
    eval_parser = subparsers.add_parser('evaluate', help='Run RefCOCO evaluation')
    eval_parser.add_argument('--refcoco-json', type=str, default='data/refcoco/refcoco_val.json')
    eval_parser.add_argument('--max-images', type=int, default=None)
    eval_parser.add_argument('--method', type=str, default='all',
                            choices=['all', 'adaptive', 'clip_only', 'attention_only', 'fixed_0.5'])
    eval_parser.add_argument('--output-dir', type=str, default='outputs/refcoco_eval')
    
    # Full experiment command
    subparsers.add_parser('full-experiment', help='Run complete experiment pipeline')
    
    args = parser.parse_args()
    
    if args.command == 'interface':
        run_interface()
    elif args.command == 'batch':
        run_batch(
            args.folder,
            min_phrases=args.min_phrases,
            max_phrases=args.max_phrases,
            output=args.output,
            html=args.html,
            sort=args.sort
        )
    elif args.command == 'download-refcoco':
        download_refcoco(
            output_dir=args.output_dir,
            max_samples=args.max_samples
        )
    elif args.command == 'evaluate':
        run_evaluation(
            refcoco_json=args.refcoco_json,
            max_images=args.max_images,
            method=args.method,
            output_dir=args.output_dir
        )
    elif args.command == 'full-experiment':
        run_full_experiment()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
