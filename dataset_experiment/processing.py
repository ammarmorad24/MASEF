
# Try common strategies in order, returns Python object or generator for large files
def parse_with_fallback(path):
    import io, json, ast
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)                         # normal JSON
    except Exception as e_json:
        text_start = ""
        with open(path, "r", encoding="utf-8") as f:
            for _ in range(5):
                line = f.readline()
                if not line.strip(): continue
                text_start += line
                break
        # 1) NDJSON (newline-delimited JSON) -> yield per-line objects
        if text_start.lstrip().startswith("{") and "\n" in open(path, "r", encoding="utf-8").read(1000):
            def gen_ndjson(p):
                import json
                for ln in open(p, "r", encoding="utf-8"):
                    ln = ln.strip()
                    if not ln: continue
                    yield json.loads(ln)
            return list(gen_ndjson(path))
        # 2) Try streaming parser for huge/malformed-but-itemized JSON
        try:
            import ijson
            with open(path, "rb") as f:
                return list(ijson.items(f, "item"))
        except Exception:
            pass
        # 3) Relaxed JSON via json5 (accepts single quotes, trailing commas)
        try:
            import json5
            with open(path, "r", encoding="utf-8") as f:
                return json5.load(f)
        except Exception:
            pass
        # 4) Repair common trailing-comma issues and re-parse
        try:
            import re, json
            txt = open(path, "r", encoding="utf-8").read()
            txt = re.sub(r",(\s*[}\]])", r"\1", txt)   # remove trailing commas before } or ]
            return json.loads(txt)
        except Exception:
            pass
        # 5) Last resort: ast.literal_eval after tiny replacements
        try:
            txt = open(path, "r", encoding="utf-8").read()
            txt = txt.replace("null", "None").replace("true", "True").replace("false", "False")
            return ast.literal_eval(txt)
        except Exception as e_final:
            raise RuntimeError("All parsers failed; last error: " + str(e_final)) from e_json

# Usage
data = parse_with_fallback("MAD_full_dataset.json")
print(type(data), (len(data) if hasattr(data, "__len__") else "generator"))


import json, os
print("cwd:", os.getcwd())
print("len(data):", len(data))                  # from your earlier cell

no = 100000

# Inspect a few top-level keys/types safely
sample = data[0]
print("sample type:", type(sample))
if isinstance(sample, dict):
    print("top keys (sample):", list(sample.keys())[:20])

# Safe extraction for index 3 and nested keys
idx = 5
if idx < len(data) and isinstance(data[idx], dict):
    item = data[idx]
    traj = item.get("trace", {}).get("trajectory")
    print("trajectory type:", type(traj), "length:" , (len(traj) if hasattr(traj, "__len__") else "n/a"))
    # show first 5 points (or full summary if not list)
    if isinstance(traj, list):
        for i, p in enumerate(traj[:5], 1):
            print(f"{i}: {p}")
    else:
        print("trajectory preview:", str(traj)[:no])
else:
    print(f"Index {idx} missing or not a dict: {data[idx] if idx < len(data) else 'out of range'}")