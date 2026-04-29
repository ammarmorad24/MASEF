import json
import os
import argparse
import re

# Parse fallback function (robustly load large/malformed JSON)
def parse_with_fallback(path):
    import io, json, ast
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e_json:
        text_start = ""
        with open(path, "r", encoding="utf-8") as f:
            for _ in range(5):
                line = f.readline()
                if not line.strip():
                    continue
                text_start += line
                break
        # NDJSON
        if text_start.lstrip().startswith("{") and "\n" in open(path, "r", encoding="utf-8").read(1000):
            def gen_ndjson(p):
                import json
                for ln in open(p, "r", encoding="utf-8"):
                    ln = ln.strip()
                    if not ln:
                        continue
                    yield json.loads(ln)

            return list(gen_ndjson(path))
        # streaming ijson
        try:
            import ijson
            with open(path, "rb") as f:
                return list(ijson.items(f, "item"))
        except Exception:
            pass
        # json5
        try:
            import json5
            with open(path, "r", encoding="utf-8") as f:
                return json5.load(f)
        except Exception:
            pass
        # repair trailing commas
        try:
            import re, json
            txt = open(path, "r", encoding="utf-8").read()
            txt = re.sub(r",(\s*[}\]])", r"\1", txt)
            return json.loads(txt)
        except Exception:
            pass
        # ast.literal_eval fallback
        try:
            txt = open(path, "r", encoding="utf-8").read()
            txt = txt.replace("null", "None").replace("true", "True").replace("false", "False")
            return ast.literal_eval(txt)
        except Exception as e_final:
            raise RuntimeError("All parsers failed; last error: " + str(e_final)) from e_json


def matches_filter(item, mas_name=None, trace_id=None):
    if not isinstance(item, dict):
        return False
    if mas_name is not None:
        # check common places for mas_name
        if str(item.get("mas_name") or "").lower() != str(mas_name).lower():
            return False
    if trace_id is not None:
        # try several potential trace id locations
        tid = item.get("trace", {}).get("trace_id") if isinstance(item.get("trace"), dict) else None
        if tid is None:
            tid = item.get("trace", {}).get("id") if isinstance(item.get("trace"), dict) else None
        if tid is None:
            tid = item.get("trace_id")
        if tid is None:
            tid = item.get("id")
        if tid is None:
            return False
        if str(tid) != str(trace_id):
            return False
    return True


def main():
    p = argparse.ArgumentParser(description="Extract trajectories from MAD_full_dataset.json (optionally filter by mas_name and trace_id)")
    p.add_argument("--input", "-i", default="MAD_full_dataset.json", help="input dataset file")
    p.add_argument("--mas-name", help="filter by mas_name (exact match, case-insensitive)")
    p.add_argument("--trace-id", help="filter by trace_id (string or numeric)")
    p.add_argument("--output", "-o", default="trajectories.json", help="output file for extracted trajectories")
    p.add_argument("--summary", default="trajectories_summary.json", help="summary output file")
    args = p.parse_args()

    print("Loading dataset...")
    data = parse_with_fallback(args.input)
    print(f"Loaded {len(data)} items")

    extracted = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        if matches_filter(item, mas_name=args.mas_name, trace_id=args.trace_id):
            traj = None
            # common trajectory locations
            if isinstance(item.get("trace"), dict):
                traj = item.get("trace", {}).get("trajectory")
            if traj is None:
                traj = item.get("trajectory")
            if traj is None:
                # try alternative key names
                for k in ("trace_path", "path", "traj"):
                    if k in item:
                        traj = item.get(k)
                        break
            extracted.append({"index": idx, "item_id": item.get("id"), "mas_name": item.get("mas_name"), "trace_id": (item.get("trace", {}) or {}).get("trace_id") if isinstance(item.get("trace"), dict) else item.get("trace_id"), "trajectory": traj})

    print(f"Extracted {len(extracted)} matching entries")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(extracted, f, indent=2)
    print(f"Saved trajectories to {args.output}")

    summary = {"total_items": len(data), "extracted": len(extracted), "filter": {"mas_name": args.mas_name, "trace_id": args.trace_id}}
    if extracted:
        summary["sample"] = extracted[0]
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {args.summary}")


if __name__ == "__main__":
    main()
