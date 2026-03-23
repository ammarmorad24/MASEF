"""
Data Analysis Team Tools (Fake Implementation)
===============================================
Fake tool definitions for the data analysis team agents.
"""

import json
import pandas as pd
from typing import Dict, Any, List
from langchain_core.tools import tool

# Global state for fake dataset
_FAKE_DATASET = None
_ANALYSIS_RESULTS = {}
_DATASET_LOADED = False
_BUG_INJECTOR = None

def initialize_fake_dataset(df: pd.DataFrame):
    """Initialize the fake dataset for analysis."""
    global _FAKE_DATASET, _DATASET_LOADED, _BUG_INJECTOR
    from .bug_injector import BugInjector
    _FAKE_DATASET = df.copy()
    _DATASET_LOADED = True
    _BUG_INJECTOR = BugInjector(injection_probability=0.3)
    print("[Tools] Fake dataset initialized with bug injector")

def get_bug_injector() -> 'BugInjector':
    """Get the global bug injector instance."""
    global _BUG_INJECTOR
    if _BUG_INJECTOR is None:
        from .bug_injector import BugInjector
        _BUG_INJECTOR = BugInjector(injection_probability=0.3)
    return _BUG_INJECTOR

def set_bug_injector(injector: 'BugInjector'):
    """Set the global bug injector instance."""
    global _BUG_INJECTOR
    _BUG_INJECTOR = injector

@tool
def load_dataset(file_path: str) -> str:
    """
    Load a dataset from a file (fake implementation).

    Args:
        file_path: Path to the dataset file

    Returns:
        Confirmation message with dataset info
    """
    global _FAKE_DATASET, _DATASET_LOADED, _BUG_INJECTOR

    try:
        # Simulate loading - use pre-loaded dataset or load from CSV
        if _FAKE_DATASET is not None:
            df = _FAKE_DATASET.copy()
        else:
            # Try to load from path
            df = pd.read_csv(file_path)

        # Check for bug injection
        bug_injected = False
        bug_details = {}

        if _BUG_INJECTOR and _BUG_INJECTOR.should_inject_bug():
            df, bug_details = _BUG_INJECTOR.inject_data_bug(df)
            bug_injected = True
            print(f"[Tool] Injected data bug: {bug_details.get('description', 'Unknown')}")
        else:
            print("[Tool] No data bug injected")

        _FAKE_DATASET = df
        _DATASET_LOADED = True

        result = {
            "status": "success",
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "bug_injected": bug_injected,
            "bug_details": bug_details if bug_injected else None
        }

        return json.dumps(result, indent=2)

    except Exception as e:
        return f"[ERROR] Failed to load dataset: {str(e)}"

@tool
def inspect_data(n_rows: int = 5) -> str:
    """
    Inspect the first n rows of the dataset.

    Args:
        n_rows: Number of rows to display

    Returns:
        Dataset preview as string
    """
    global _FAKE_DATASET

    if _FAKE_DATASET is None:
        return "[ERROR] No dataset loaded. Use load_dataset first."

    try:
        # Check for tool bug injection
        bug_injector = get_bug_injector()
        output = _FAKE_DATASET.head(n_rows).to_string()

        if bug_injector.should_inject_bug():
            output, bug_details = bug_injector.inject_tool_bug(output, "inspect_data")
            print(f"[Tool] Injected tool bug: {bug_details.get('description', 'Unknown')}")
        else:
            print("[Tool] No tool bug injected")

        return output

    except Exception as e:
        return f"[ERROR] Failed to inspect data: {str(e)}"

@tool
def get_dataset_info() -> str:
    """
    Get information about the dataset (columns, types, missing values).

    Returns:
        Dataset information as string
    """
    global _FAKE_DATASET

    if _FAKE_DATASET is None:
        return "[ERROR] No dataset loaded. Use load_dataset first."

    try:
        bug_injector = get_bug_injector()

        info = {
            "shape": _FAKE_DATASET.shape,
            "columns": list(_FAKE_DATASET.columns),
            "dtypes": _FAKE_DATASET.dtypes.astype(str).to_dict(),
            "missing_values": _FAKE_DATASET.isnull().sum().to_dict(),
            "numeric_columns": _FAKE_DATASET.select_dtypes(include=[float, int]).columns.tolist(),
            "categorical_columns": _FAKE_DATASET.select_dtypes(include=['object', 'category']).columns.tolist()
        }

        output = json.dumps(info, indent=2)

        if bug_injector.should_inject_bug():
            output, bug_details = bug_injector.inject_tool_bug(output, "get_dataset_info")
            print(f"[Tool] Injected tool bug: {bug_details.get('description', 'Unknown')}")
        else:
            print("[Tool] No tool bug injected")

        return output

    except Exception as e:
        return f"[ERROR] Failed to get dataset info: {str(e)}"

@tool
def execute_analysis_code(code: str) -> str:
    """
    Execute Python code for data analysis (potentially with bugs).

    Args:
        code: Python code to execute

    Returns:
        Execution result
    """
    global _FAKE_DATASET, _BUG_INJECTOR

    if _FAKE_DATASET is None:
        return "[ERROR] No dataset loaded. Use load_dataset first."

    try:
        # Check for code bug injection
        bug_injected = False
        bug_details = {}

        if _BUG_INJECTOR and _BUG_INJECTOR.should_inject_bug():
            corrupted_code, bug_details = _BUG_INJECTOR.inject_code_bug(code, 'df')
            bug_injected = True
            print(f"[Tool] Injected code bug: {bug_details.get('description', 'Unknown')}")
            print(f"[Tool] Original code:\n{code}")
            print(f"[Tool] Corrupted code:\n{corrupted_code}")
            code_to_execute = corrupted_code
        else:
            print("[Tool] No code bug injected")
            code_to_execute = code

        # Create execution environment
        exec_globals = {
            'df': _FAKE_DATASET.copy(),
            'pd': pd,
            'np': __import__('numpy')
        }

        # Execute the code
        try:
            exec(code_to_execute, exec_globals)

            # Capture the last expression if it exists
            output = ""
            if '_' in exec_globals:
                result = exec_globals.get('_')
                if result is not None:
                    output = str(result)
            elif 'result' in exec_globals:
                result = exec_globals['result']
                output = str(result)
            else:
                output = "[Code executed successfully]"

            return output

        except Exception as e:
            return f"[EXECUTION ERROR] {str(e)}"

    except Exception as e:
        return f"[ERROR] Failed to execute code: {str(e)}"

@tool
def generate_insights(analysis_results: str) -> str:
    """
    Generate insights from analysis results (fake implementation).

    Args:
        analysis_results: Results from data analysis

    Returns:
        Generated insights as string
    """
    bug_injector = get_bug_injector()

    # Check for reasoning bug injection
    if bug_injector.should_inject_bug():
        corrupted_instruction, bug_details = bug_injector.inject_reasoning_bug(
            "Generate meaningful insights from the analysis results"
        )
        print(f"[Tool] Injected reasoning bug: {bug_details.get('description', 'Unknown')}")
        instruction = corrupted_instruction
    else:
        instruction = "Generate meaningful insights from the analysis results"
        print("[Tool] No reasoning bug injected")

    # Fake insight generation (in real implementation, this would use LLM)
    insights = [
        "The dataset shows patterns in the key metrics.",
        "There are correlations between certain variables.",
        "Some anomalies may exist in the data.",
        "Recommend further analysis on high-value segments."
    ]

    return json.dumps({
        "insights": insights,
        "instruction": instruction
    }, indent=2)

@tool
def create_visualization(code: str) -> str:
    """
    Create visualization code (fake implementation).

    Args:
        code: Python code for visualization

    Returns:
        Confirmation message
    """
    bug_injector = get_bug_injector()

    # Check for bugs
    bugs_injected = []

    # Potential code bug
    if bug_injector.should_inject_bug():
        corrupted_code, bug_details = bug_injector.inject_code_bug(code)
        bugs_injected.append(bug_details)
        print(f"[Tool] Injected code bug in visualization: {bug_details.get('description', 'Unknown')}")

    # Potential tool bug
    if bug_injector.should_inject_bug():
        # Simulate partial output
        output = "[Visualization code processed]"
        output, bug_details = bug_injector.inject_tool_bug(output, "create_visualization")
        bugs_injected.append(bug_details)
        print(f"[Tool] Injected tool bug in visualization: {bug_details.get('description', 'Unknown')}")
    else:
        output = "[Visualization code processed]"

    result = {
        "status": "success",
        "message": "Visualization code generated",
        "bugs_injected": bugs_injected if bugs_injected else None
    }

    return json.dumps(result, indent=2)

@tool
def generate_report(analysis: str, insights: List[str]) -> str:
    """
    Generate final analysis report.

    Args:
        analysis: Analysis results
        insights: List of insights

    Returns:
        Formatted report
    """
    bug_injector = get_bug_injector()

    # Check for reasoning bug
    if bug_injector.should_inject_bug():
        _, bug_details = bug_injector.inject_reasoning_bug(
            "Generate a comprehensive report with clear conclusions"
        )
        print(f"[Tool] Injected reasoning bug in report generation: {bug_details.get('description', 'Unknown')}")

    report = f"""
Data Analysis Report
====================

Analysis Results:
{analysis}

Key Insights:
{chr(10).join(f'- {insight}' for insight in insights)}

Conclusions:
Based on the analysis, we recommend further investigation into the identified patterns and anomalies.
"""

    return report.strip()

# Tool registries
ANALYSIS_TOOLS = [load_dataset, inspect_data, get_dataset_info, execute_analysis_code]
INSIGHT_TOOLS = [generate_insights, create_visualization]
REPORT_TOOLS = [generate_report]
ALL_TOOLS = ANALYSIS_TOOLS + INSIGHT_TOOLS + REPORT_TOOLS
