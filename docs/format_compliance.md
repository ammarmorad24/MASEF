# Format Compliance Metric

## Motivation

MAS system prompts frequently instruct agents to respond in a specific format — JSON objects, controlled vocabularies, XML structures, etc. When an agent ignores that instruction, it is a **structural defect** that can break downstream parsing, routing logic, or tool invocation. The artifact layer currently has no metric to detect this class of errors.

## Scope

- **Input:** `artifact_layer_traces.json` (from the parse step — no fact table needed)
- **Output:** `format_compliance.json` in the run directory
- **No LLM or transformer required** — the schema is explicitly stated in the prompt; validation is structural
- **No new dependencies** — uses only stdlib (`json`, `re`, `xml.etree.ElementTree`)

---

## Pipeline

### Phase 1: Schema Extraction

Deterministic regex/pattern mining from `system_prompts` dict and `task_description`.

Each format directive found in a system prompt produces a `FormatDirective`:

```python
@dataclass
class FormatDirective:
    agent: str               # which agent this applies to
    schema_type: str         # 'json_schema' | 'controlled_vocabulary' | 'xml_schema' | 'markdown_format' | 'negative_constraint'
    constraint: str          # raw text of the constraint
    parsed_schema: dict      # structured representation (see below)
    source_text: str         # the original prompt snippet
    strictness: str          # 'strict' (ONLY/EXACTLY/MUST) vs 'soft' (should/prefer)
```

#### Detection patterns

| Pattern in Prompt | Detection Regex | Schema Type | `parsed_schema` structure |
|---|---|---|---|
| `"Return ONLY a JSON object"` + inline `{...}` example | `Return\s+ONLY\s+a\s+JSON` + brace-balanced extraction | `json_schema` | `{required_keys: [...], key_types: {k: type_str}, example: {...}}` |
| `"respond with ONLY one word: either \"X\" or \"Y\""` | `ONLY\s+one\s+word` + extract quoted tokens | `controlled_vocabulary` | `{allowed_values: [...]}` |
| `"respond in XML format"` / `"<tag>...</tag>"` | `XML` keyword + detect `<...>` tag patterns | `xml_schema` | `{root_tag: str, required_tags: [...]}` |
| `"output as markdown"` / `"use bullet points"` | Keyword matching (`markdown`, `bullet`, `heading`) | `markdown_format` | `{required_elements: [...]}` |
| `"Do NOT output X"` | `Do\s+NOT\s+(?:output|use|include)` | `negative_constraint` | `{forbidden: [...]}` |
| Inline JSON example without "ONLY" | Brace-balanced `{...}` that parses as valid JSON | `json_example` (soft) | Same as `json_schema` but `strictness='soft'` |

#### JSON schema derivation (no LLM)

When the prompt contains an inline JSON example like `{"sub_topics": ["..."]}`, we:

1. Extract the brace-balanced block
2. `json.loads()` it
3. Derive:
   - `required_keys` — all keys present in the example
   - `key_types` — `str`, `int`, `bool`, `list`, `dict` inferred from example values
4. No optional keys by default (only what's shown is required unless prompt text implies otherwise)

For `controlled_vocabulary`, extract quoted tokens — exact match is trivial.

---

### Phase 2: Output Validation

For each `agent_response` interaction, look up that agent's `FormatDirective`s and validate:

| Schema Type | Validation Logic | Needs Transformer? |
|---|---|---|
| `json_schema` / `json_example` | `json.loads()` on output (strip markdown fences first). Check required keys exist + value types match. | No |
| `controlled_vocabulary` | Exact string match (case-insensitive) against allowed values | No |
| `xml_schema` | `ElementTree.fromstring()`, check required tags | No |
| `markdown_format` | Regex checks (headings, bullets, etc.) | No |
| `negative_constraint` | Check if forbidden patterns appear | No |

#### Edge cases handled

| Case | Handling |
|---|---|
| JSON wrapped in <code>\`\`\`json\n{...}\n\`\`\`</code> | Strip markdown fences before parsing; flag as `format_drift` (warning) since prompt said "ONLY" |
| JSON with extra keys not in schema | Flag as `schema_extension` (info) — not necessarily wrong |
| Preamble before JSON (e.g. `"Here is the JSON:\n{...}"`) | Flag as `preamble_violation` (critical if prompt said "ONLY") |
| Output with thinking/reasoning before JSON | Stripped via `thinking_text` field; only `output_text` is validated |

Each violation produces a `FormatViolation`:

```python
@dataclass
class FormatViolation:
    step: int
    agent: str
    directive: FormatDirective
    violation_type: str   # 'not_json' | 'schema_mismatch' | 'missing_key' | 'type_mismatch' |
                          # 'controlled_vocab_mismatch' | 'preamble_violation' | 'forbidden_content' | 'format_drift'
    severity: str         # 'critical' | 'warning' | 'info'
    detail: str           # human-readable explanation
    actual_output_snippet: str  # first 200 chars of the offending output
```

---

### Phase 3: Metric Computation

```python
@dataclass
class FormatComplianceResult:
    overall_compliance_rate: float    # compliant / total constrained outputs
    per_agent_compliance: dict[str, float]
    directives_found: int
    agents_with_directives: list[str]
    agents_without_directives: list[str]
    total_constrained_outputs: int    # agent responses that had a directive
    compliant_outputs: int
    violations: list[FormatViolation]
    compliance_progressive: list[float]  # rate at each step (like ROSCOE progressive)
```

#### Formal definition

Overall compliance rate:

$$C_{\text{format}} = \frac{1}{N_c} \sum_{i=1}^{N_c} \mathbb{1}[\text{output}_i \models \text{schema}_i]$$

where $N_c$ is the number of constrained outputs (agent responses with at least one format directive) and $\models$ denotes conformance.

Per-agent compliance:

$$C_{\text{format}}^{(a)} = \frac{1}{N_c^{(a)}} \sum_{i \in \text{outputs}(a)} \mathbb{1}[\text{output}_i \models \text{schema}_a]$$

Progressive compliance (cumulative at step $k$):

$$C_{\text{format}}^{(k)} = \frac{1}{|\{i \leq k : \text{directives}(i) \neq \emptyset\}|} \sum_{i=1}^{k} \mathbb{1}[\text{output}_i \models \text{schema}_i]$$

---

## Integration

- **New file:** `layers/artifact/metrics/format_compliance.py`
- **New step:** `--step format_compliance` in `main.py` (standalone, or part of `--step all`)
- **Input:** `artifact_layer_traces.json` — no fact table dependency
- **Output:** `format_compliance.json` in the run directory
- **Config:** `FORMAT_COMPLIANCE_STRICT` flag in `layers/config.py` (default: `True` — markdown fences count as violations; `False` — they're tolerated)

### CLI usage

```bash
# Standalone
python -m layers.artifact.main format_compliance -t traces/trace.json

# As part of full pipeline
python -m layers.artifact.main all -t traces/trace.json
```

---

## What this does NOT cover

- **Semantic correctness** of JSON values (e.g., `score: 999` when schema says 1-10) — that's groundedness/ROSCOE's domain
- **Inferring a schema the prompt didn't state** — we only check what the prompt explicitly says
- **Free-form agents with no format directives** — these get `compliance = N/A` (not penalized, not rewarded)

## Why no transformer is needed

The schema is *explicitly stated* in the prompt — it's a constraint the MAS designer wrote. We parse what they wrote and check if the output matches structurally. The validation is purely syntactic (can it parse? does it have the right keys/types?). No semantic understanding is needed, which makes this metric cheap, deterministic, and reproducible.
