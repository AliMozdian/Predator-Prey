# diagnose_results.py
"""
Diagnostic script to find where Phase 5 results are actually saved.
"""

import os

def find_result_files(start_dir="."):
    """Find all Phase 5 result files."""
    print("\n" + "="*70)
    print("SEARCHING FOR PHASE 5 RESULT FILES")
    print("="*70)
    
    result_files = []
    
    # Search for any .json files that look like results
    for root, dirs, files in os.walk(start_dir):
        # Skip __pycache__ and .git
        dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git', 'node_modules']]
        
        for file in files:
            if file.startswith("run_") and file.endswith(".json"):
                filepath = os.path.join(root, file)
                result_files.append(filepath)
    
    if result_files:
        print(f"\n✓ Found {len(result_files)} result file(s):\n")
        
        # Group by directory
        by_dir = {}
        for filepath in result_files:
            dirname = os.path.dirname(filepath)
            if dirname not in by_dir:
                by_dir[dirname] = []
            by_dir[dirname].append(os.path.basename(filepath))
        
        for dirname, files in sorted(by_dir.items()):
            print(f"\n{dirname}:")
            for file in sorted(files):
                print(f"  - {file}")
    else:
        print("\n❌ No result files found!")
        print("\nSearched from:", os.path.abspath(start_dir))
        print("\nDid you run experiments? Try:")
        print("  python main_phase5.py single")
    
    return result_files


def check_directory_structure():
    """Check if expected directories exist."""
    print("\n" + "="*70)
    print("CHECKING DIRECTORY STRUCTURE")
    print("="*70)
    
    expected_dirs = [
        "results",
        "results/experiments",
        "experiments",
    ]
    
    for dir_path in expected_dirs:
        exists = os.path.exists(dir_path)
        symbol = "✓" if exists else "❌"
        abs_path = os.path.abspath(dir_path)
        print(f"{symbol} {dir_path:<30} ({abs_path})")
    
    # Check what's in results/ if it exists
    if os.path.exists("results"):
        print("\nContents of results/:")
        for item in os.listdir("results"):
            item_path = os.path.join("results", item)
            if os.path.isdir(item_path):
                print(f"  📁 {item}/")
            else:
                print(f"  📄 {item}")


def check_recent_files():
    """Check for recently created files."""
    print("\n" + "="*70)
    print("RECENTLY CREATED FILES (last 24 hours)")
    print("="*70)
    
    import time
    now = time.time()
    day_ago = now - (24 * 60 * 60)
    
    recent_files = []
    
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git', 'node_modules']]
        
        for file in files:
            if file.endswith(".json"):
                filepath = os.path.join(root, file)
                try:
                    mtime = os.path.getmtime(filepath)
                    if mtime > day_ago:
                        recent_files.append((filepath, mtime))
                except:
                    pass
    
    if recent_files:
        recent_files.sort(key=lambda x: x[1], reverse=True)
        print(f"\nFound {len(recent_files)} recent .json file(s):\n")
        
        for filepath, mtime in recent_files[:20]:  # Show first 20
            age_hours = (now - mtime) / 3600
            print(f"  {filepath} ({age_hours:.1f} hours ago)")
    else:
        print("\n❌ No recent .json files found")


def main():
    print("\n" + "="*70)
    print("PHASE 5 DIAGNOSTIC TOOL")
    print("="*70)
    print("\nThis will help find where your experiment results are saved.")
    print("="*70)
    
    # Check directory structure
    check_directory_structure()
    
    # Find result files
    result_files = find_result_files()
    
    # Check recent files
    check_recent_files()
    
    # Summary
    print("\n" + "="*70)
    print("DIAGNOSIS SUMMARY")
    print("="*70)
    
    if result_files:
        print(f"\n✓ Found {len(result_files)} result files")
        
        # Find the most common directory
        dirs = [os.path.dirname(f) for f in result_files]
        from collections import Counter
        most_common_dir = Counter(dirs).most_common(1)[0][0]
        
        print(f"\nMost results in: {most_common_dir}")
        print("\nTo analyze these results, use:")
        print(f'  from experiments.analyze_results import generate_report')
        print(f'  generate_report("{most_common_dir}")')
        
        # Or suggest fixing the path
        if "experiments" in most_common_dir:
            # Extract the base path
            base = most_common_dir.split("experiments")[0] + "experiments"
            print(f'\nOr analyze all experiments:')
            print(f'  generate_report("{base}")')
    else:
        print("\n❌ No result files found")
        print("\nPossible reasons:")
        print("  1. Experiments haven't been run yet")
        print("  2. Results are in a different location")
        print("  3. main_phase5.py encountered an error")
        print("\nTry running:")
        print("  python main_phase5.py single")
        print("\nThen run this diagnostic again.")


if __name__ == "__main__":
    main()
