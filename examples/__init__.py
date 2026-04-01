"""
Examples Module
===============
Collection of MAS examples for the evaluation framework.

Each example is a self-contained package with:
- agents.py: Agent definitions
- tools.py: Tool definitions
- graph.py: LangGraph workflow
- run.py: Entry point

To add a new example:
1. Create a new package under examples/
2. Follow the pattern from call_center/
3. Register in EXAMPLE_REGISTRY below
"""

from typing import Dict, Callable, Any

# Example registry for dynamic loading
EXAMPLE_REGISTRY: Dict[str, str] = {
    "call_center": "examples.call_center",
    "research_team": "examples.research_team",
    "consensus_council": "examples.consensus_council",
    # Add more examples here:
    # "rag_chatbot": "examples.rag_chatbot",
    # "code_assistant": "examples.code_assistant",
}


def get_example_module(name: str):
    """
    Dynamically import an example module.
    
    Args:
        name: Example name from EXAMPLE_REGISTRY
        
    Returns:
        Imported module
    """
    import importlib
    
    if name not in EXAMPLE_REGISTRY:
        available = ", ".join(EXAMPLE_REGISTRY.keys())
        raise ValueError(f"Unknown example: {name}. Available: {available}")
    
    module_path = EXAMPLE_REGISTRY[name]
    return importlib.import_module(module_path)


def run_example(
    name: str,
    query: str,
    session_id: str = "default",
    **kwargs
) -> Dict[str, Any]:
    """
    Run an example by name.
    
    Args:
        name: Example name from EXAMPLE_REGISTRY
        query: User query to process
        session_id: Session identifier
        **kwargs: Additional arguments passed to the example
        
    Returns:
        Example-specific result dict
    """
    module = get_example_module(name)
    return module.run(query, session_id, **kwargs)
