# test_analysis.py
"""
Test script for analyzing Phase 5 results.
Run this from your project root directory.
"""

from experiments.analyze_results import generate_report, load_scenario_results, compare_scenarios
import os

def test_load_results():
    """Test loading results from a scenario."""
    print("\n" + "="*70)
    print("Testing Result Loading")
    print("="*70)
    
    # Check if results exist
    base_dir = "results/experiments"
    
    if not os.path.exists(base_dir):
        print(f"❌ Results directory not found: {base_dir}")
        print("   Run some experiments first: python main_phase5.py single")
        return False
    
    # Find first scenario with results
    scenario_found = None
    for root, dirs, files in os.walk(base_dir):
        has_results = any(
            f.startswith("run_") and f.endswith(".json") and
            not f.endswith("_config.json") and
            not f.endswith("_metrics.json")
            for f in files
        )
        if has_results:
            scenario_found = root
            break
    
    if scenario_found:
        print(f"✓ Found scenario: {scenario_found}")
        results = load_scenario_results(scenario_found)
        print(f"✓ Loaded {len(results)} result(s)")
        
        if results:
            result = results[0]
            print(f"\nExample result:")
            print(f"  Seed: {result.seed}")
            print(f"  Success Rate: {result.eval_metrics['success_rate']:.3f}")
            print(f"  Avg Steps: {result.eval_metrics['avg_steps_success']:.2f}")
            print(f"  Avg Reward: {result.eval_metrics['avg_reward']:.2f}")
        return True
    else:
        print(f"❌ No results found in {base_dir}")
        print("   Run some experiments first: python main_phase5.py single")
        return False


def test_generate_report():
    """Test generating analysis report."""
    print("\n" + "="*70)
    print("Generating Analysis Report")
    print("="*70)
    
    base_dir = "results/experiments"
    
    if not os.path.exists(base_dir):
        print(f"❌ Results directory not found: {base_dir}")
        return False
    
    generate_report(base_dir, output_file="results/analysis_report.txt")
    
    # Check if report was created
    if os.path.exists("results/analysis_report.txt"):
        print("\n✓ Report generated successfully!")
        
        # Print first few lines
        with open("results/analysis_report.txt", 'r') as f:
            lines = f.readlines()
            if len(lines) > 5:
                print("\nReport preview (first few lines):")
                for line in lines[:10]:
                    print(line.rstrip())
        return True
    else:
        print("❌ Report file not created")
        return False


def main():
    print("\n" + "="*70)
    print("PHASE 5 ANALYSIS TEST")
    print("="*70)
    print("\nThis script tests the analysis functions.")
    print("Make sure you've run at least one experiment first!")
    print("  Example: python main_phase5.py single")
    print("="*70)
    
    # Test loading
    load_ok = test_load_results()
    
    # Test report generation
    if load_ok:
        report_ok = test_generate_report()
        
        if report_ok:
            print("\n" + "="*70)
            print("✓ ALL TESTS PASSED!")
            print("="*70)
            print("\nYou can now:")
            print("  1. View the report: results/analysis_report.txt")
            print("  2. Run more analysis in your own scripts")
            print("  3. Compare scenarios using compare_scenarios()")
        else:
            print("\n❌ Report generation failed")
    else:
        print("\n❌ No results to analyze. Run experiments first:")
        print("   python main_phase5.py single")


if __name__ == "__main__":
    main()
