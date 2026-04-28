import json
import re
import uuid
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class MMLUStep:
    step_num: int
    role: str
    agent: str
    content: str
    code_block: Optional[str] = None
    execution_result: Optional[Dict[str, Any]] = None
    suggested_speaker: Optional[str] = None
    final_solution: Optional[str] = None

class MMLUConverter:
    def __init__(self):
        self.step_header_re = re.compile(r"^--- Step (\d+) \| Role: (\w+) \| Agent: ([\w_]+) ---")
        self.code_block_re = re.compile(r"```python\n(.*?)\n```", re.DOTALL)
        self.exec_result_re = re.compile(r"exitcode: (\d+) \(execution (\w+)\)\nCode output: (.*?)(?=\n\n|\n---|$)", re.DOTALL)
        self.suggested_speaker_re = re.compile(r"SUGGESTED NEXT SPEAKER: ([\w_]+)")
        self.boxed_re = re.compile(r"SOLUTION_FOUND \\boxed\{(.+?)\}")

    def parse_trajectory(self, trajectory: str) -> List[MMLUStep]:
        # Try to parse as list of dicts (AG2 format)
        try:
            import ast
            processed_traj = trajectory.strip()
            if not processed_traj.startswith('['):
                processed_traj = re.sub(r'\}\s*\{', '}, {', processed_traj)
                processed_traj = '[' + processed_traj + ']'
            
            data = ast.literal_eval(processed_traj)
            if isinstance(data, list):
                steps = []
                for i, item in enumerate(data):
                    content_list = item.get('content', [])
                    content = '\n'.join(content_list) if isinstance(content_list, list) else str(content_list)
                    step = MMLUStep(
                        step_num=i + 1,
                        role=item.get('role', 'unknown'),
                        agent=item.get('name', 'unknown'),
                        content=content
                    )
                    self._extract_metadata(step)
                    steps.append(step)
                return steps
        except Exception:
            pass

        # Fallback to text parsing
        lines = trajectory.split('\n')
        steps = []
        current_step = None
        current_content = []

        for line in lines:
            header_match = self.step_header_re.match(line)
            if header_match:
                if current_step:
                    current_step.content = '\n'.join(current_content).strip()
                    self._extract_metadata(current_step)
                    steps.append(current_step)
                
                current_step = MMLUStep(
                    step_num=int(header_match.group(1)),
                    role=header_match.group(2),
                    agent=header_match.group(3),
                    content=""
                )
                current_content = []
            else:
                current_content.append(line)

        if current_step:
            current_step.content = '\n'.join(current_content).strip()
            self._extract_metadata(current_step)
            steps.append(current_step)

        return steps

    def _extract_metadata(self, step: MMLUStep):
        # Extract code blocks
        code_match = self.code_block_re.search(step.content)
        if code_match:
            step.code_block = code_match.group(1)

        # Extract execution results
        exec_match = self.exec_result_re.search(step.content)
        if exec_match:
            step.execution_result = {
                "exitcode": int(exec_match.group(1)),
                "status": exec_match.group(2),
                "output": exec_match.group(3).strip()
            }

        # Extract suggested speaker
        speaker_match = self.suggested_speaker_re.search(step.content)
        if speaker_match:
            step.suggested_speaker = speaker_match.group(1)

        # Extract final solution
        boxed_match = self.boxed_re.search(step.content)
        if boxed_match:
            step.final_solution = boxed_match.group(1)

    def to_masef(self, steps: List[MMLUStep], trace_id: str, task_desc: str = "", annotations: Dict[str, Any] = None) -> Dict[str, Any]:
        if not task_desc and steps:
            task_desc = steps[0].content.split('\n\n')[0] # Usually the first part of Step 1

        run_id = str(uuid.uuid4())
        base_time = datetime.utcnow()
        export_time = base_time.isoformat() + "Z"
        
        spans = []
        agents = {}
        
        # Extract system prompts from chat_manager introduction if available
        system_prompts = {}
        for step in steps:
            if step.agent == "chat_manager":
                parts = re.split(r'(\bAgent_[\w_]+:)', step.content)
                if len(parts) > 1:
                    for i in range(1, len(parts), 2):
                        name = parts[i].strip(':')
                        desc = parts[i+1].strip()
                        desc = '\n'.join(line.strip() for line in desc.split('\n') if line.strip())
                        system_prompts[name] = desc

        edges = []
        
        # Registry mapping
        for step in steps:
            if step.agent not in agents:
                desc = system_prompts.get(step.agent, f"MMLU Agent: {step.agent}")
                agents[step.agent] = {
                    "agent_name": step.agent,
                    "node_name": step.agent,
                    "description": desc,
                    "system_prompt": desc if step.agent in system_prompts else None,
                    "can_communicate_with": [],
                    "participated": True
                }

        # Build spans and graph with synthesized timestamps
        current_time = base_time
        for i, step in enumerate(steps):
            step_span_id = str(uuid.uuid4())
            
            # Synthesize 5 seconds per step
            step_start = current_time
            step_end = step_start + timedelta(seconds=5)
            current_time = step_end

            # Chain span for the step
            step_span = {
                "name": f"Step_{step.step_num}",
                "trace_id": trace_id,
                "span_id": step_span_id,
                "parent_span_id": None,
                "start_time": step_start.isoformat() + "Z",
                "end_time": step_end.isoformat() + "Z",
                "duration_ms": 5000.0,
                "status": "OK",
                "kind": "INTERNAL",
                "service_name": "MMLU_Framework",
                "span_kind": "CHAIN",
                "attributes": {
                    "step_number": step.step_num,
                    "agent": step.agent,
                    "role": step.role,
                    "openinference.span.kind": "CHAIN"
                }
            }
            spans.append(step_span)

            # Message span within the step
            msg_span_id = str(uuid.uuid4())
            spans.append({
                "name": f"{step.agent}_Message",
                "trace_id": trace_id,
                "span_id": msg_span_id,
                "parent_span_id": step_span_id,
                "start_time": step_start.isoformat() + "Z",
                "end_time": step_end.isoformat() + "Z",
                "span_kind": "message",
                "attributes": {
                    "mas.message.sender": step.agent,
                    "mas.message.content": step.content,
                    "openinference.span.kind": "message"
                }
            })

            # Tool span if code exists
            if step.code_block:
                tool_span_id = str(uuid.uuid4())
                spans.append({
                    "name": "python_execution",
                    "trace_id": trace_id,
                    "span_id": tool_span_id,
                    "parent_span_id": step_span_id,
                    "start_time": step_start.isoformat() + "Z",
                    "end_time": step_end.isoformat() + "Z",
                    "span_kind": "TOOL",
                    "attributes": {
                        "tool.name": "python",
                        "tool.input": step.code_block,
                        "openinference.span.kind": "TOOL"
                    }
                })

            # Execution result
            if step.execution_result:
                spans.append({
                    "name": "python_output",
                    "trace_id": trace_id,
                    "span_id": str(uuid.uuid4()),
                    "parent_span_id": step_span_id,
                    "start_time": step_start.isoformat() + "Z",
                    "end_time": step_end.isoformat() + "Z",
                    "span_kind": "TOOL",
                    "attributes": {
                        "tool.name": "python",
                        "tool.output": step.execution_result["output"],
                        "tool.exit_code": step.execution_result["exitcode"],
                        "openinference.span.kind": "TOOL"
                    }
                })

            # Graph edges
            if i > 0:
                prev_agent = steps[i-1].agent
                if step.agent not in agents[prev_agent]["can_communicate_with"]:
                    agents[prev_agent]["can_communicate_with"].append(step.agent)
                
                edges.append({
                    "source": prev_agent,
                    "target": step.agent,
                    "edge_type": "sequential",
                    "traversed": True
                })

        # Final Decision span
        final_solution = next((s.final_solution for s in reversed(steps) if s.final_solution), None)
        if final_solution:
            spans.append({
                "name": "Final_Decision",
                "trace_id": trace_id,
                "span_id": str(uuid.uuid4()),
                "span_kind": "CHAIN",
                "attributes": {
                    "output_value": final_solution,
                    "openinference.span.kind": "CHAIN"
                }
            })

        output = {
            "export_time": export_time,
            "agents_registry": {
                "framework_name": "AutoGen-MMLU",
                "total_agents": len(agents),
                "agents": list(agents.values())
            },
            "tools_registry": {
                "framework_name": "MMLU_Framework",
                "total_tools": 1,
                "tools": [{"name": "python", "description": "Python code executor"}]
            },
            "communication_graph": {
                "entry_point": steps[0].agent if steps else None,
                "edges": edges
            },
            "session_count": 1,
            "span_count": len(spans),
            "spans": spans,
            "run_id": run_id,
            "task": {"description": task_desc}
        }
        
        if annotations:
            output["mast_annotation"] = annotations
            
        return output

def convert_mmlu_log(trajectory: str, trace_id: str = "0", annotations: Dict[str, Any] = None) -> Dict[str, Any]:
    converter = MMLUConverter()
    steps = converter.parse_trajectory(trajectory)
    return converter.to_masef(steps, trace_id, annotations=annotations)

if __name__ == "__main__":
    import argparse
    import sys
    import os

    parser = argparse.ArgumentParser(description="Convert MMLU logs to MASEF trace format.")
    parser.add_argument("--input", help="Path to MMLU log file")
    parser.add_argument("--dataset", help="Path to MAD_full_dataset.json")
    parser.add_argument("--trace-id", help="Specific trace ID to extract from dataset")
    parser.add_argument("--output", help="Output JSON file path or directory")
    parser.add_argument("--extract-annotated", action="store_true", help="Extract all MMLU traces that have annotations")

    args = parser.parse_args()

    if args.input:
        with open(args.input, 'r') as f:
            content = f.read()
        trace = convert_mmlu_log(content)
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(trace, f, indent=2)
        else:
            print(json.dumps(trace, indent=2))
    
    elif args.dataset:
        from extract_trajectories import parse_with_fallback
        data = parse_with_fallback(args.dataset)
        
        if args.extract_annotated:
            output_dir = args.output or "annotated_mmlu_traces"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            count = 0
            for item in data:
                if not isinstance(item, dict): continue
                if item.get("benchmark_name") == "MMLU" and item.get("mast_annotation"):
                    traj = item.get("trace", {}).get("trajectory")
                    if traj:
                        tid = item.get("trace_id")
                        trace = convert_mmlu_log(traj, trace_id=str(tid), annotations=item.get("mast_annotation"))
                        output_file = os.path.join(output_dir, f"mmlu_trace_{tid}.json")
                        with open(output_file, 'w') as f:
                            json.dump(trace, f, indent=2)
                        count += 1
            print(f"Extracted {count} annotated MMLU traces to {output_dir}")
        else:
            target_id = args.trace_id or "0"
            found = False
            for item in data:
                if not isinstance(item, dict): continue
                
                if item.get("benchmark_name") == "MMLU":
                    tid = item.get("trace_id")
                    if str(tid) == str(target_id):
                        traj = item.get("trace", {}).get("trajectory")
                        if traj:
                            trace = convert_mmlu_log(traj, trace_id=target_id, annotations=item.get("mast_annotation"))
                            if args.output:
                                if os.path.isdir(args.output):
                                    output_file = os.path.join(args.output, f"mmlu_trace_{target_id}.json")
                                else:
                                    output_file = args.output
                                with open(output_file, 'w') as f:
                                    json.dump(trace, f, indent=2)
                            else:
                                print(json.dumps(trace, indent=2))
                            found = True
                            break
            if not found:
                print(f"MMLU Trace ID {target_id} not found in dataset.")
