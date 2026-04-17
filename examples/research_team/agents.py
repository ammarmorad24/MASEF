"""
Research Team Agents
=====================
Agent definitions for the parallel research team MAS.

Includes:
- Orchestrator: Divide the topic into sub-topics
- Researcher (Parallel): Search and gather facts with local tool-use loop
- Writer: Synthesize the findings into a draft
- Critic: Review the draft against a rubric
- DB Saver: Persist the approved draft with local tool-use loop
"""

import json
from opentelemetry import context as otel_context
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from examples.research_team.state import ResearchTeamState
from examples.research_team.tools import search_web, save_research
from tracing import get_tracer

# ---------------------------------------------------------------------------
# Context propagation helpers
# LangGraph parallel execution (Send) breaks OTel context propagation.
# We store the parent context before graph.invoke() and restore it inside
# each agent node so all child spans share the same trace_id.
# ---------------------------------------------------------------------------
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

def _extract_text(content):
    """Safely extract string text from LLM response.content which might be a list."""
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict) and "text" in c)
    return str(content) if content else ""

def create_orchestrator_agent(llm):
    def orchestrator_node(state: ResearchTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("orchestrator", context=ctx) as span:
            topic = state.get("research_topic", "")
            span.set_attribute("input.value", topic)
            
            # Using HumanMessage instead of SystemMessage for Gemini compatibility 
            # when it's the only message in the list.
            prompt = HumanMessage(content=f"""You are the Lead Project Manager for a research team.
Your task is to take the broad research topic: '{topic}'
and break it down into EXACTLY 2 distinct, focused sub-topics for your two researchers to investigate in parallel.

Return ONLY a JSON object with this exact structure, nothing else:
{{
    "sub_topics": ["<Sub-topic 1>", "<Sub-topic 2>"]
}}""")
            
            response = llm.invoke([prompt])
            
            try:
                # Clean up potential markdown formatting
                content = _extract_text(response.content).replace('```json', '').replace('```', '').strip()
                parsed = json.loads(content)
                sub_topics = parsed.get("sub_topics", [])
                if len(sub_topics) < 2:
                    sub_topics = [f"{topic} Overview", f"{topic} Details"]
                sub_topics = sub_topics[:2]
            except Exception as e:
                print(f"Orchestrator error parsing JSON: {e}")
                sub_topics = [f"{topic} Concept 1", f"{topic} Concept 2"]

            print(f"[Orchestrator] Divided topic into:\n1. {sub_topics[0]}\n2. {sub_topics[1]}")
            span.set_attribute("output.value", json.dumps(sub_topics))
            return {"sub_topics": sub_topics, "next_action": "research"}
        
    return orchestrator_node

def create_researcher_agent(llm, agent_id: int):
    # Bind the search tool
    agent_llm = llm.bind_tools([search_web])
    
    def researcher_node(state: ResearchTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span(f"researcher_{agent_id}", context=ctx) as span:
            sub_topics = state.get("sub_topics", [])
            topic = state.get("research_topic", "")
            
            if len(sub_topics) >= agent_id:
                my_topic = sub_topics[agent_id - 1]
            else:
                my_topic = f"{topic} Perspective {agent_id}"
                
            span.set_attribute("input.value", my_topic)
            sys_prompt = f"""You are Researcher {agent_id}. Your assigned sub-topic is: '{my_topic}'.
You MUST use the search_web tool to gather factual information about this topic.
Perform at least 1 search. Then, summarize your findings.
Do NOT output emojis like arrows or checkmarks."""

            print(f"[Researcher {agent_id}] Starting research on: '{my_topic}'")
            
            messages = [HumanMessage(content=sys_prompt)]
            
            # Internal tool execution loop
            max_iterations = 3
            iterations = 0
            
            while iterations < max_iterations:
                iterations += 1
                response = agent_llm.invoke(messages)
                messages.append(response)
                
                if not response.tool_calls:
                    break
                    
                for tool_call in response.tool_calls:
                    print(f"[Researcher {agent_id}] Searching: '{tool_call['args'].get('query', '')}'")
                    with tracer.start_as_current_span(f"tool:search_web") as tool_span:
                        tool_span.set_attribute("tool.name", "search_web")
                        tool_span.set_attribute("input.value", tool_call['args'].get('query', ''))
                        tool_msg = search_web.invoke(tool_call)
                        content_str = str(tool_msg.content)
                        tool_span.set_attribute("output.value", content_str)
                    messages.append(ToolMessage(
                        content=content_str,
                        tool_call_id=tool_call['id']
                    ))
            
            # Final summary generation if last message was a tool result
            if messages[-1].type == "tool":
                final_prompt = HumanMessage(content="Consolidate your findings into a detailed summary based on the search results.")
                messages.append(final_prompt)
                final_response = llm.invoke(messages)
                finding_text = final_response.content
            else:
                finding_text = messages[-1].content
                
            print(f"[Researcher {agent_id}] Completed research.")
            span.set_attribute("output.value", str(finding_text) if finding_text else "")
            
            # Update the state with our specific ID to avoid parallel collisions
            current_findings = state.get("research_findings", {})
            return {
                "research_findings": {f"r{agent_id}": finding_text},
                "next_action": "write"
            }
        
    return researcher_node

def create_writer_agent(llm):
    def writer_node(state: ResearchTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("writer", context=ctx) as span:
            topic = state.get("research_topic", "")
            findings = state.get("research_findings", {})
            critique = state.get("critique", "")
            
            f1 = findings.get("r1", "No findings from Researcher 1.")
            f2 = findings.get("r2", "No findings from Researcher 2.")
            
            span.set_attribute("input.value", f"topic={topic}, has_critique={bool(critique)}")
            sys_prompt = f"""You are the Lead Writer. Your task is to synthesize research into a cohesive article.
Main Topic: {topic}

Research from Team:
---
Part 1:
{f1}
---
Part 2:
{f2}
---
"""
            messages = [HumanMessage(content=sys_prompt)]
            
            if critique:
                messages.append(HumanMessage(content=f"Previous critique to address: {critique}\n\nPlease revise the article to improve upon these points."))
            else:
                messages.append(HumanMessage(content="Please write the first draft of the research article. Combine the findings smoothly. Ensure professional formatting."))
                
            print("[Writer] Drafting research article...")
            response = llm.invoke(messages)
            draft_text = _extract_text(response.content)
            
            span.set_attribute("output.value", draft_text if draft_text else "")
            return {"draft": draft_text, "next_action": "critique"}
        
    return writer_node

def create_critic_agent(llm):
    def critic_node(state: ResearchTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("critic", context=ctx) as span:
            topic = state.get("research_topic", "")
            draft = state.get("draft", "")
            rev_count = state.get("revision_count", 0)
            
            span.set_attribute("input.value", f"topic={topic}, revision={rev_count}")
            sys_prompt = f"""You are the Chief Editor and Critic. 
Review the following draft about '{topic}'.

Evaluate it on:
1. Accuracy and Depth (based on logical cohesion)
2. Structure and Flow
3. Clarity and Professional Tone

Return ONLY a JSON object with this exact structure:
{{
    "score": <integer from 1-10>,
    "critique": "<detailed feedback on what needs to be fixed or 'Perfect' if score >= 8>",
    "approved": <boolean, true if score >= 8>
}}"""
            
            messages = [
                HumanMessage(content=sys_prompt),
                HumanMessage(content=f"Draft to review:\n\n{draft}")
            ]
            
            print("[Critic] Evaluating draft...")
            response = llm.invoke(messages)
            
            try:
                content = _extract_text(response.content).replace('```json', '').replace('```', '').strip()
                parsed = json.loads(content)
                score = int(parsed.get("score", 5))
                critique = parsed.get("critique", "Needs improvement.")
                approved = bool(parsed.get("approved", False)) or score >= 8
            except Exception:
                score = 5
                critique = "Failed to parse critique format. Please improve overall structure and depth."
                approved = False
                
            print(f"[Critic] Score: {score}/10 | Approved: {approved}")
            span.set_attribute("output.value", f"score={score}, approved={approved}")
            span.set_attribute("research.score", score)
            
            return {
                "score": score,
                "critique": critique,
                "approved": approved,
                "revision_count": rev_count + 1 if not approved else rev_count,
                "next_action": "save_db" if approved else "write"
            }
        
    return critic_node


def create_db_saver_agent(llm):
    agent_llm = llm.bind_tools([save_research])
    
    def db_saver_node(state: ResearchTeamState):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("db_saver", context=ctx) as span:
            topic = state.get("research_topic", "")
            sub_topics = state.get("sub_topics", [])
            draft = state.get("draft", "")
            score = state.get("score", 0)
            rev_count = state.get("revision_count", 0)
            
            span.set_attribute("input.value", f"topic={topic}, score={score}")
            sys_prompt = f"""You are the Database Archiver.
The research paper has been approved. You MUST use the `save_research` tool to save it.

Topic: {topic}
Sub-topics: {', '.join(sub_topics)}
Score: {score}
Revisions: {rev_count}

Draft Content:
{draft}"""

            print("[DB Saver] Saving approved research to database...")
            messages = [HumanMessage(content=sys_prompt), HumanMessage(content="Please save the research now.")]
            
            # Internal tool execution loop
            response = agent_llm.invoke(messages)
            messages.append(response)
            
            if response.tool_calls:
                for tool_call in response.tool_calls:
                    with tracer.start_as_current_span("tool:save_research") as tool_span:
                        tool_span.set_attribute("tool.name", "save_research")
                        tool_msg = save_research.invoke(tool_call)
                        tool_span.set_attribute("output.value", str(tool_msg.content))
                    messages.append(ToolMessage(
                        content=str(tool_msg.content),
                        tool_call_id=tool_call['id']
                    ))
                    print(f"[DB Saver] {tool_msg.content}")
            
            # Final message to ensure completion    
            final_prompt = HumanMessage(content="Confirm the save is complete.")
            messages.append(final_prompt)
            llm.invoke(messages)
            
            span.set_attribute("output.value", "save_complete")
            return {"next_action": "end"}
        
    return db_saver_node
