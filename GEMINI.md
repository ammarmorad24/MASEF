# MASEF Workspace Context

## Project Overview
This repository contains **MASEF (Multi-Agent System Evaluation Framework)**, a comprehensive evaluation and tracing tool for multi-agent systems (MAS) built primarily with LangGraph. MASEF captures execution traces via OpenTelemetry and processes them through a four-layer evaluation architecture:
1. **Artifact Layer (`layers/artifact/`)**: Evaluates outputs (factual claim extraction, hallucination detection, reasoning ROSCOE scores, code evaluation).
2. **Agent Layer (`layers/agents/`)**: Evaluates agent behavior and graph topology (loop detection, UPR, network influence, TD(λ) credit assignment).
3. **Tool Layer (`layers/tools/`)**: Evaluates tool execution and agent private knowledge.
4. **Performance Layer (`layers/performance/`)**: Evaluates execution speed, throughput, resource utilization, and token costs.

MASEF uses a central `MASEFRegistry` (`core/registry.py`) to manage a single shared instance of LLMs (judge), sentence embedders, and NLI models across all evaluation steps to optimize VRAM and API usage. Configuration is heavily driven by YAML files in `configs/`.

## Key Technologies
- **Core**: Python 3.10+, LangGraph, LangChain.
- **Tracing**: OpenTelemetry (`opentelemetry-api`, `opentelemetry-sdk`), OpenInference.
- **Evaluation**: `sentence-transformers`, `transformers`, PyTorch, `networkx`, `scikit-learn`.
- **UI**: Streamlit (`dashboard.py`), Plotly, Pandas.
- **Configuration**: Pydantic, PyYAML.

## Building and Running

### Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Set API keys (e.g., `export OPENROUTER_API_KEY=...`, `export NVIDIA_API_KEY=...`).

### Running Examples
Generate a trace using one of the built-in MAS examples (e.g., `call_center`, `research_team`):
```bash
python run_example.py --example call_center --query "My transaction #881 failed"
```

### Running Evaluation
The evaluation pipeline is run via `run_evaluation.py`. You can target specific layers or run the full suite:
```bash
# Run all layers
python run_evaluation.py --layer all -t traces/latest_trace.json

# Run a specific layer
python run_evaluation.py --layer agents -t traces/latest_trace.json

# Run specific artifact steps (e.g., facts extraction, roscoe)
python run_evaluation.py --layer artifact --artifact-step facts -t traces/latest_trace.json
```
*Outputs are saved to `evaluation_output/<example_name>/`.*

### Launching the Dashboard
```bash
streamlit run dashboard.py
```

## Development Conventions
- **Shared Registry**: Always use `core.registry.get_registry()` to access LLMs, embedders, or NLI models instead of instantiating new clients. This ensures caching and proper GPU VRAM lifecycle management (e.g., `registry.scope("nli")` for unloading).
- **Layer Architecture**: New evaluation logic should be placed in the appropriate layer directory under `layers/`. Each layer has its own `models.py`, `parser.py`, `printer.py`, and `main.py`.
- **Dynamic Adapter**: `run_example.py` is generic. To add a new MAS example, it must implement `build_agents_registry`, `build_tools_registry`, and `build_communication_graph` in its `registry.py` to satisfy the adapter contract.
- **Context Propagation**: When using parallel agents (e.g., LangGraph `Send`), explicit OpenTelemetry context propagation is required to maintain the span tree hierarchy.