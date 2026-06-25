import json, glob, sys
sys.path.insert(0, ".")
sys.path.insert(0, "dashboard")
from app.validation.capability import compute_capability

files = sorted(glob.glob("traces/annotated_mmlu_traces_fixed/*.json"))
reasoning_ok = 0
reasoning_locked = 0
levels = {}
for fp in files:
    cap = compute_capability(json.load(open(fp)))
    levels[cap["max_level"]] = levels.get(cap["max_level"], 0) + 1
    if cap["supports"].get("reasoning_eval"):
        reasoning_ok += 1
    else:
        reasoning_locked += 1
        print(f"reasoning still locked: {fp.split('/')[-1]}")

print(f"\nmax_level distribution: {levels}")
print(f"reasoning_eval unlocked: {reasoning_ok} / {len(files)}")
print(f"reasoning_eval locked  : {reasoning_locked} / {len(files)}")
