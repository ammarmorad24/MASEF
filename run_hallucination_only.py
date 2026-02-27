import sys
import os
from datetime import datetime
from layers.artifact import HallucinationMetric

def main():
    if len(sys.argv) < 2:
        print("Usage: python run_hallucination_only.py <fact_table_path>")
        sys.exit(1)
        
    fact_table_path = sys.argv[1]
    output_dir = "evaluation_output"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    analysis_path = os.path.join(output_dir, f"hallucination_analysis_{timestamp}.json")
    
    print("\n" + "-"*40)
    print("STEP 2: Hallucination Analysis")
    print("-"*40)
    
    try:
        metric = HallucinationMetric()
        analysis = metric.analyze(fact_table_path, analysis_path)
        metric.print_report(analysis)
        print(f"\n[OK] Analysis saved to: {analysis_path}")
    except Exception as e:
        print(f"\n[ERROR] Error during hallucination analysis: {e}")

if __name__ == '__main__':
    main()
