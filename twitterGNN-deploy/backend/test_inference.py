"""
test_inference.py  (Phase 5 - encoding-safe version)
"""
import sys, os, logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_loader import load_all
from inference import get_event_list, run_inference, _load_metadata

def main():
    print("=" * 64)
    print("  TwitterGNN-Deploy -- Inference Test (Phase 5)")
    print("=" * 64)

    print("\n[1/3] Loading GNN checkpoint + RoBERTa...")
    load_all()
    print("      OK: Models loaded.")

    print("\n[2/3] Loading Twitter16 events...")
    _load_metadata()
    events = get_event_list()
    print(f"      OK: {len(events)} events available.")

    print("\n[3/3] Running inference on first 3 events...\n")
    for ev in events[:3]:
        eid = ev["event_id"]
        print("-" * 64)
        print(f"  Event ID      : {eid}")
        print(f"  Ground Truth  : {ev['ground_truth_label']}")
        try:
            result = run_inference(eid)
            print(f"  Source Tweet  : {result['source_text'][:120]}...")
            print(f"  Num Nodes     : {result['statistics']['num_nodes']}")
            print(f"  Num Edges     : {result['statistics']['num_edges']}")
            print(f"  Depth         : {result['statistics']['depth']}")
            print(f"  Prediction    : {result['prediction']}")
            print(f"  Confidence    : {result['confidence']:.4f}")
            print(f"  Probabilities :")
            for cls, prob in result["probabilities"].items():
                bar = "#" * int(prob * 30)
                print(f"    {cls:<15} {bar:<32} {prob*100:5.1f}%")
            gate = result.get("explainability", {})
            if gate.get("available"):
                print(f"  ASAG Gates    : {gate['gate_values']}")
            match = result['prediction'] == ev['ground_truth_label']
            print(f"  Match GT?     : {'YES' if match else 'NO'}")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()

    print("\n" + "=" * 64)
    print("  Test complete.")
    print("=" * 64)

if __name__ == "__main__":
    main()
