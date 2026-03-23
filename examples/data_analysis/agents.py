"""
Data Analysis Team Agents
===========================
Agent definitions for the multi-agent data analysis system.

Architecture Flow:
User Query → Planner Agent → Coder Agent → Execution Environment → Data
                                                              ↓
                                                          Analyst Agent
                                                              ↓
                                                          Reporter Agent
"""

import json
from typing import Dict, Any, Optional, List
from opentelemetry import context as otel_context
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from examples.data_analysis.state import DataAnalysisTeamState
from examples.data_analysis.tools import (
    load_dataset,
    inspect_data,
    get_dataset_info,
    execute_analysis_code,
    generate_insights,
    create_visualization,
    generate_report,
    initialize_fake_dataset,
    get_bug_injector
)
from tracing import get_tracer

# Context propagation helpers
_parent_context = None
_tracer = None

def _get_tracer():
    global _tracer
    if _tracer is None:
        _tracer = get_tracer(__name__)
    return _tracer

def set_parent_context(ctx):
    """Store the OTel context captured BEFORE graph.invoke()."""
    global _parent_context
    _parent_context = ctx

def _get_parent_context():
    """Return the stored parent context (or current context as fallback)."""
    return _parent_context or otel_context.get_current()

def load_example_dataset():
    """Load example sales dataset for analysis."""
    import pandas as pd
    import os

    dataset_path = os.path.join(
        os.path.dirname(__file__),
        'sales_data.csv'
    )

    try:
        df = pd.read_csv(dataset_path)
        initialize_fake_dataset(df)
        print("[Agents] Example dataset loaded successfully")
        return True
    except Exception as e:
        print(f"[Agents] Failed to load dataset: {e}")
        return False

# ============================================================================
# PLANNER AGENT
# ============================================================================

def create_planner_agent(llm):
    """
    Planner Agent: Analyzes user query and creates a structured analysis plan.
    """
    def planner_node(state: DataAnalysisTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("planner", context=ctx) as span:
            query = state.get("user_query", "")

            span.set_attribute("input.value", query)

            sys_prompt = f"""You are the Data Analysis Planner.

Given this user query: "{query}"

Create a structured analysis plan that includes:
1. What data needs to be loaded
2. What initial exploration should be done
3. What specific analyses or calculations are needed
4. What insights should be generated
5. What visualizations might be helpful

Return ONLY a JSON object with this exact structure:
{{
    "plan": {{
        "objective": "<clear statement of analysis goal>",
        "steps": [
            {{"step": 1, "action": "<action>", "tool": "<tool_name>", "description": "<description>"}},
            {{"step": 2, "action": "<action>", "tool": "<tool_name>", "description": "<description>"}},
            ...
        ],
        "expected_outputs": ["<output1>", "<output2>", ...],
        "analysis_type": "<exploratory|descriptive|predictive|diagnostic>"
    }}
}}"""

            messages = [SystemMessage(content=sys_prompt)]
            response = llm.invoke(messages)

            try:
                content = response.content.replace('```json', '').replace('```', '').strip()
                parsed = json.loads(content)
                analysis_plan = parsed.get("plan", {})

                # Ensure default structure
                if not analysis_plan:
                    analysis_plan = {
                        "objective": "Analyze the dataset based on user query",
                        "steps": [
                            {"step": 1, "action": "load", "tool": "load_dataset", "description": "Load the dataset"},
                            {"step": 2, "action": "explore", "tool": "inspect_data", "description": "Explore initial data"},
                            {"step": 3, "action": "analyze", "tool": "execute_analysis_code", "description": "Perform analysis"}
                        ],
                        "expected_outputs": ["analysis_results", "insights"],
                        "analysis_type": "exploratory"
                    }

                print(f"[Planner] Created plan with {len(analysis_plan.get('steps', []))} steps")
                span.set_attribute("output.value", json.dumps(analysis_plan))
                span.set_attribute("plan.steps", len(analysis_plan.get('steps', [])))

                return {
                    "analysis_plan": analysis_plan,
                    "next_action": "code"
                }

            except Exception as e:
                print(f"[Planner] Error parsing plan: {e}")
                # Return default plan
                default_plan = {
                    "objective": query,
                    "steps": [
                        {"step": 1, "action": "load", "tool": "load_dataset", "description": "Load the dataset"},
                        {"step": 2, "action": "inspect", "tool": "inspect_data", "description": "Inspect data"}
                    ],
                    "expected_outputs": [],
                    "analysis_type": "exploratory"
                }
                return {
                    "analysis_plan": default_plan,
                    "next_action": "code"
                }

    return planner_node

# ============================================================================
# CODER AGENT (with bug injection)
# ============================================================================

def create_coder_agent(llm):
    """
    Coder Agent: Generates analysis code based on the plan.
    Has 30% chance to inject bugs (code-level or data-level already in dataset).
    """
    def coder_node(state: DataAnalysisTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("coder", context=ctx) as span:
            query = state.get("user_query", "")
            plan = state.get("analysis_plan", {})
            bug_injector = get_bug_injector()

            span.set_attribute("input.value", f"query={query[:100]}, plan_objective={plan.get('objective', 'N/A')}")

            # Check if bug should be injected at reasoning level
            if bug_injector.should_inject_bug():
                corrupted_query, bug_details = bug_injector.inject_reasoning_bug(query)
                print(f"[Coder] Injected reasoning bug: {bug_details.get('description', 'Unknown')}")
                effective_query = corrupted_query
            else:
                effective_query = query
                print("[Coder] No reasoning bug injected")

            steps = plan.get("steps", [])
            objective = plan.get("objective", "")

            sys_prompt = f"""You are a Data Analyst Coder.

User Query: {effective_query}
Analysis Objective: {objective}
Planned Steps: {json.dumps(steps, indent=2)}

Generate Python code to execute the analysis plan.
Use pandas (pd) and numpy (np) as available.
The dataset 'df' is already loaded in the environment.

Requirements:
- Write clean, efficient code
- Include comments explaining key steps
- Store final results in a variable called 'result'
- If needed, also create 'insights' list with key findings

Return ONLY the Python code, no markdown formatting."""

            messages = [SystemMessage(content=sys_prompt)]
            response = llm.invoke(messages)

            generated_code = response.content.strip()

            # Remove markdown code blocks if present
            if '```python' in generated_code:
                generated_code = generated_code.split('```python')[1].split('```')[0].strip()
            elif '```' in generated_code:
                generated_code = generated_code.split('```')[1].split('```')[0].strip()

            # Check for additional code bug injection (separate from reasoning)
            final_code = generated_code
            if bug_injector.should_inject_bug():
                final_code, code_bug_details = bug_injector.inject_code_bug(generated_code)
                print(f"[Coder] Injected code bug: {code_bug_details.get('description', 'Unknown')}")
                print(f"[Coder] Original: {generated_code[:100]}...")
                print(f"[Coder] Corrupted: {final_code[:100]}...")
                bug_type = "code"
                bug_desc = code_bug_details
            else:
                bug_type = None
                bug_desc = {}

            span.set_attribute("output.value", f"code_length={len(final_code)}")
            span.set_attribute("code.length", len(final_code))

            return {
                "generated_code": final_code,
                "bug_injected": bug_type is not None,
                "bug_type": bug_type,
                "bug_details": bug_desc if bug_type else None,
                "next_action": "execute"
            }

    return coder_node

def create_execution_environment():
    """
    Execution Environment: Executes code and tracks results.
    This is not an agent but a function node in the graph.
    """
    def execute_node(state: DataAnalysisTeamState):
        tracer = _get_tracer()
        with tracer.start_as_current_span("execute", context=_get_parent_context()) as span:
            code = state.get("generated_code", "")
            bug_injector = get_bug_injector()

            span.set_attribute("input.value", f"code_length={len(code)}")

            # Execute the code
            try:
                from .tools import execute_analysis_code
                # Direct execution via tool (already handles bugs)
                result = execute_analysis_code.invoke({'code': code})
                execution_success = not result.startswith("[ERROR]") and not result.startswith("[EXECUTION ERROR]")

                span.set_attribute("output.value", f"success={execution_success}")
                span.set_attribute("execution.success", execution_success)

                print(f"[Execution] {'SUCCESS' if execution_success else 'FAILED'}")
                print(f"[Execution] Output: {result[:200]}...")

                return {
                    "execution_result": result,
                    "execution_success": execution_success,
                    "next_action": "analyze" if execution_success else "report"
                }

            except Exception as e:
                print(f"[Execution] EXCEPTION: {e}")
                span.set_attribute("output.value", f"error={str(e)}")
                return {
                    "execution_result": f"[ERROR] {str(e)}",
                    "execution_success": False,
                    "next_action": "report"
                }

    return execute_node

def get_execution_environment():
    """Get the execution environment function node."""
    return create_execution_environment()

# ============================================================================
# ANALYST AGENT
# ============================================================================

def create_analyst_agent(llm):
    """
    Analyst Agent: Analyzes execution results and generates insights.
    Can also receive bug information.
    """
    def analyst_node(state: DataAnalysisTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("analyst", context=ctx) as span:
            query = state.get("user_query", "")
            result = state.get("execution_result", "")
            success = state.get("execution_success", False)
            bug_injected = state.get("bug_injected", False)
            bug_type = state.get("bug_type")
            bug_details = state.get("bug_details", {})

            span.set_attribute("input.value", f"success={success}, bug_injected={bug_injected}")
            span.set_attribute("analysis.success", success)
            if bug_type:
                span.set_attribute("bug.type", bug_type)

            # Generate analysis based on results
            if success:
                analysis_prompt = f"""Analyze these data analysis results for the query: "{query}"

Execution Results:
{result}

Provide a structured analysis focusing on:
1. Key findings and patterns
2. Statistical significance if applicable
3. Data quality observations
4. Any anomalies or concerns

Return a JSON object:
{{
    "analysis": "<detailed analysis>",
    "insights": ["<insight1>", "<insight2>", ...]
}}"""

                messages = [SystemMessage(content=analysis_prompt)]
                response = llm.invoke(messages)

                try:
                    content = response.content.replace('```json', '').replace('```', '').strip()
                    parsed = json.loads(content)
                    analysis = parsed.get("analysis", "No analysis generated")
                    insights = parsed.get("insights", [])
                except:
                    analysis = response.content
                    insights = []

                span.set_attribute("output.value", f"insights_count={len(insights)}")

                print(f"[Analyst] Generated {len(insights)} insights")

                return {
                    "analysis_report": analysis,
                    "insights": insights,
                    "next_action": "report"
                }

            else:
                # Execution failed
                analysis = f"Analysis execution failed. Cannot generate insights. Error: {result}"
                span.set_attribute("output.value", "analysis_failed")
                return {
                    "analysis_report": analysis,
                    "insights": ["Execution failed - review needed"],
                    "next_action": "report"
                }

    return analyst_node

# ============================================================================
# REPORTER AGENT
# ============================================================================

def create_reporter_agent(llm):
    """
    Reporter Agent: Generates final comprehensive report.
    Aggregates all results and presents findings to user.
    """
    def reporter_node(state: DataAnalysisTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("reporter", context=ctx) as span:
            query = state.get("user_query", "")
            analysis = state.get("analysis_report", "")
            insights = state.get("insights", [])
            code = state.get("generated_code", "")
            exec_result = state.get("execution_result", "")
            bug_injected = state.get("bug_injected", False)
            bug_type = state.get("bug_type")
            bug_details = state.get("bug_details", {})

            span.set_attribute("input.value", query)
            span.set_attribute("bug_injected", bug_injected)
            if bug_type:
                span.set_attribute("bug.type", bug_type)

            sys_prompt = f"""You are the Data Analysis Reporter. Create a comprehensive final report.

User Query: {query}

Analysis Results:
{analysis}

Key Insights:
{chr(10).join(f'- {i}' for i in insights)}

Technical Details:
- Code executed: {code[:200]}...
- Execution result: {exec_result[:300]}...

{f'IMPORTANT: A bug was injected during this analysis. Type: {bug_type}. Details: {json.dumps(bug_details, default=str)}' if bug_injected else 'No bugs were injected.'}

Create a professional report with:
1. Executive Summary (2-3 sentences)
2. Analysis Methodology
3. Key Findings (bullet points)
4. Detailed Insights
5. Conclusions and Recommendations
6. Notes about any issues encountered (including bugs if any)

Format in Markdown with clear headings."""

            messages = [SystemMessage(content=sys_prompt)]
            response = llm.invoke(messages)

            final_report = response.content

            span.set_attribute("output.value", f"report_length={len(final_report)}")

            print(f"[Reporter] Generated final report ({len(final_report)} chars)")

            return {
                "final_report": final_report,
                "next_action": "end"
            }

    return reporter_node

# Agent factories for registry
AGENT_REGISTRY = {
    "planner_agent": create_planner_agent,
    "coder_agent": create_coder_agent,
    "analyst_agent": create_analyst_agent,
    "reporter_agent": create_reporter_agent,
}

# Agent definitions for registry
_AGENT_DEFINITIONS = [
    {
        "agent_name": "planner_agent",
        "description": "Planner — creates structured analysis plan from user query",
        "system_prompt": "Creates a step-by-step analysis plan defining objectives, steps, tools, and expected outputs",
        "tools_bound": [],
        "node_name": "planner",
        "factory_function": "create_planner_agent",
        "can_communicate_with": ["coder_agent"],
    },
    {
        "agent_name": "coder_agent",
        "description": "Coder — generates and executes analysis code (with potential bug injection)",
        "system_prompt": "Generates Python code for data analysis based on the plan. Code may contain bugs.",
        "tools_bound": ["execute_analysis_code"],
        "node_name": "coder",
        "factory_function": "create_coder_agent",
        "can_communicate_with": ["analyst_agent"],
    },
    {
        "agent_name": "analyst_agent",
        "description": "Analyst — interprets results and generates insights",
        "system_prompt": "Analyzes execution results and extracts meaningful insights",
        "tools_bound": ["generate_insights"],
        "node_name": "analyst",
        "factory_function": "create_analyst_agent",
        "can_communicate_with": ["reporter_agent"],
    },
    {
        "agent_name": "reporter_agent",
        "description": "Reporter — creates final comprehensive report",
        "system_prompt": "Synthesizes all outputs into a professional report",
        "tools_bound": ["generate_report"],
        "node_name": "reporter",
        "factory_function": "create_reporter_agent",
        "can_communicate_with": [],
    },
]

def get_agent_definition(agent_name: str) -> Optional[Dict[str, Any]]:
    """Get agent definition by name."""
    for agent_def in _AGENT_DEFINITIONS:
        if agent_def["agent_name"] == agent_name:
            return agent_def.copy()
    return None

def list_all_agents() -> List[Dict[str, Any]]:
    """List all agent definitions."""
    return [defn.copy() for defn in _AGENT_DEFINITIONS]
