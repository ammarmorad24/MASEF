import json
import uuid
from datetime import datetime
import ast


# ---------------------------------------------------------
# LAYER 1 & 2: UPDATED SCHEMA (Multi-Parent Support)
# ---------------------------------------------------------

class EvaluationSystem:
    def __init__(self):
        self.artifacts = []       
        self.agent_steps = []     
        self.tool_executions = [] 

    # ### UPDATE 1: Changed 'parent_id' (singular) to 'source_ids' (list)
    def add_artifact(self, content, type, creator_id, source_ids=None, metadata=None):
        if source_ids is None:
            source_ids = []
            
        artifact = {
            "artifact_id": str(uuid.uuid4())[:8],
            "type": type,
            "content": content,
            "provenance": {
                "creator_id": creator_id,
                "source_artifact_ids": source_ids  # ### UPDATE: Storing the list
            },
            "metadata": metadata or {}
        }
        self.artifacts.append(artifact)
        return artifact

    def add_tool_execution(self, tool_name, status, raw_output, called_by_step):
        # Tools usually have NO source artifact (they are the root), so source_ids=[]
        artifact = self.add_artifact(
            content=raw_output, 
            type="raw_tool_output", 
            creator_id=f"tool:{tool_name}",
            source_ids=[] 
        )
        
        execution = {
            "execution_id": str(uuid.uuid4())[:8],
            "tool_name": tool_name,
            "status": status,
            "called_by_step_id": called_by_step,
            "produced_artifact_id": artifact['artifact_id']
        }
        self.tool_executions.append(execution)
        return execution

    # ### UPDATE 2: Pass the full list of inputs to the artifact creation
    def add_agent_step(self, agent_id, intent, input_artifact_ids, output_content):
        # The output artifact is created FROM the input artifacts
        output_artifact = self.add_artifact(
            content=output_content,
            type="agent_output",
            creator_id=agent_id,
            source_ids=input_artifact_ids # ### UPDATE: Passing the list
        )

        step = {
            "step_id": str(uuid.uuid4())[:8],
            "agent_id": agent_id,
            "intent": intent,
            "context_window_inputs": input_artifact_ids, 
            "produced_artifact_id": output_artifact['artifact_id']
        }
        self.agent_steps.append(step)
        return step

# ---------------------------------------------------------
# THE ADAPTER (Updated Logic)
# ---------------------------------------------------------

def parse_ahmed_trace(json_data):
    system = EvaluationSystem()
    
    span_to_step_map = {}
    
    # Context Accumulator - tracks all artifacts produced so far
    all_previous_artifacts = [] 

    # Sort spans by start_time to process in order
    spans = sorted(json_data['spans'], key=lambda x: x['start_time'])

    for span in spans:
        # 1. PARSE AGENT STEPS - Record step info for later linking
        if span['name'] == 'MAS.agent.step':
            agent_id = span['attributes'].get('agent.role', 'unknown')
            intent = span['attributes'].get('mas.step.intent', 'unknown')
            
            # Agent sees all previous artifacts as input context
            input_context = list(all_previous_artifacts) 
            
            span_to_step_map[span['span_id']] = {
                "agent_id": agent_id, 
                "intent": intent, 
                "inputs": input_context,
                "span_id": span['span_id']
            }

        # 2. PARSE TOOL CALLS
        elif span['name'] == 'Tool.call':
            tool_name = span['attributes'].get('tool.name', 'unknown_tool')
            # Tool output is in 'tool.output' attribute
            raw_output = span['attributes'].get('tool.output', '')
            parent_step_id = span['parent_span_id']
            
            # Determine status from output
            status = "success"
            if isinstance(raw_output, str):
                try:
                    output_parsed = json.loads(raw_output)
                    if output_parsed.get('error') or output_parsed.get('fallback'):
                        status = "partial" if output_parsed.get('fallback') else "error"
                except:
                    pass
            
            exec_record = system.add_tool_execution(
                tool_name=tool_name,
                status=status,
                raw_output=raw_output,
                called_by_step=parent_step_id
            )
            
            # Add to global context
            all_previous_artifacts.append(exec_record['produced_artifact_id'])

        # 3. PARSE MAS.message - Agent outputs/handoffs between agents
        elif span['name'] == 'MAS.message':
            parent_span = span['parent_span_id']
            message_content = span['attributes'].get('mas.message.content', '')
            sender = span['attributes'].get('mas.message.sender', 'unknown')
            receiver = span['attributes'].get('mas.message.receiver', 'unknown')
            message_type = span['attributes'].get('mas.message.type', 'unknown')
            
            # Link to parent agent step if exists
            if parent_span in span_to_step_map:
                step_info = span_to_step_map[parent_span]
                
                step_record = system.add_agent_step(
                    agent_id=step_info['agent_id'],
                    intent=step_info['intent'],
                    input_artifact_ids=step_info['inputs'],
                    output_content=message_content
                )
                
                # Store additional message metadata
                step_record['message_type'] = message_type
                step_record['sender'] = sender
                step_record['receiver'] = receiver
                
                # Add result to global context for NEXT agents
                all_previous_artifacts.append(step_record['produced_artifact_id'])

        # 4. PARSE MAS.memory - Storage/persistence operations
        elif span['name'] == 'MAS.memory':
            parent_span = span['parent_span_id']
            operation = span['attributes'].get('mas.memory.operation', 'unknown')
            key = span['attributes'].get('mas.memory.key', '')
            value = span['attributes'].get('mas.memory.value', '')
            
            # Create artifact for memory operation
            artifact = system.add_artifact(
                content=value,
                type=f"memory_{operation}",
                creator_id=f"memory:{operation}",
                source_ids=list(all_previous_artifacts),
                metadata={"key": key, "operation": operation}
            )
            
            # If parent step exists, also create the agent step record
            if parent_span in span_to_step_map:
                step_info = span_to_step_map[parent_span]
                
                step_record = system.add_agent_step(
                    agent_id=step_info['agent_id'],
                    intent=step_info['intent'],
                    input_artifact_ids=step_info['inputs'],
                    output_content=f"Memory {operation}: {key} -> {value}"
                )
                
                all_previous_artifacts.append(step_record['produced_artifact_id'])

    return system
# ---------------------------------------------------------
# EXECUTION WITH YOUR DATA
# ---------------------------------------------------------

# Loading your provided file content (simulated here)
with open('test_trace.json', 'r') as f:
    trace_data = json.load(f)

clean_system = parse_ahmed_trace(trace_data) # Accessing the entire trace data

print(f"--- TRANSFORMED DATA ---")
print(f"Artifacts Created: {len(clean_system.artifacts)}")
print(f"Agent Steps Recorded: {len(clean_system.agent_steps)}")
print(f"Tool Executions: {len(clean_system.tool_executions)}")

print("\n--- LAYER 1: DATA LINEAGE (For Info Loss Eval) ---")
# Let's look at the flow of artifacts to check for Compaction
for i, art in enumerate(clean_system.artifacts):
    preview = art['content'][:50].replace('\n', ' ') + "..."
    sources = art['provenance'].get('source_artifact_ids', [])
    sources_str = ", ".join(sources) if sources else "ROOT"
    print(f"[{art['artifact_id']}] Type: {art['type']:<15} | Sources: [{sources_str}] | Content: {preview}")


print("\n--- LAYER 2: CONTROL FLOW ---")


# Let's look at who talked to whom
for step in clean_system.agent_steps:
    print(f"Step {step['step_id']}: {step['agent_id']} ({step['intent']}) -> Produced Artifact {step['produced_artifact_id']}")

# ---------------------------------------------------------
# SAVE EACH LAYER TO SEPARATE FILES
# ---------------------------------------------------------

# Layer 1: Artifacts (Data Lineage)
with open('layer1_artifacts.json', 'w') as f:
    json.dump(clean_system.artifacts, f, indent=2)
print("\n✓ Layer 1 (Artifacts) saved to layer1_artifacts.json")

# Layer 2: Agent Steps (Control Flow)
with open('layer2_agent_steps.json', 'w') as f:
    json.dump(clean_system.agent_steps, f, indent=2)
print("✓ Layer 2 (Agent Steps) saved to layer2_agent_steps.json")

# Layer 3: Tool Executions (Grounding)
with open('layer3_tool_executions.json', 'w') as f:
    json.dump(clean_system.tool_executions, f, indent=2)
print("✓ Layer 3 (Tool Executions) saved to layer3_tool_executions.json")

