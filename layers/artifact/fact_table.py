"""
Fact Table Generator
====================
Extracts content from MAS trace JSON files and generates a fact table
using OpenRouter API for fact extraction.

Supports both:
- OpenTelemetry/OpenInference traces (from main project)
- Custom MAS trace format (from layers idea demo)
"""

import json
import os
import re
import requests
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

from layers import config


@dataclass
class Fact:
    """Represents a single extracted fact."""
    fact_id: int
    claim: str
    source: str
    source_type: str  # 'tool' or 'agent'
    span_id: str


class FactTableGenerator:
    """
    Extracts facts from MAS trace JSON and creates a fact table.
    
    Supports both OpenTelemetry/OpenInference format and custom MAS trace format.
    """
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        Initialize the generator.
        
        Args:
            api_key: OpenRouter API key (or uses config/env var)
            model: Model to use via OpenRouter
        """
        self.api_key = api_key or config.OPENROUTER_API_KEY
        self.model = model or config.MODEL_NAME
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
    
    def detect_trace_format(self, data: Dict[str, Any]) -> str:
        """
        Detect the trace format based on JSON structure.
        
        Returns:
            'otel' for OpenTelemetry format
            'mas' for custom MAS format
        """
        # OpenTelemetry format has 'sessions' at top level
        if 'sessions' in data:
            return 'otel'
        # MAS format has 'spans' with 'span_kind' attribute
        if 'spans' in data and len(data['spans']) > 0:
            first_span = data['spans'][0]
            if 'span_kind' in first_span:
                return 'mas'
        return 'otel'  # Default to otel
    
    def extract_content_from_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract text content from trace, auto-detecting format."""
        trace_format = self.detect_trace_format(data)
        
        if trace_format == 'otel':
            return self._extract_from_otel_trace(data)
        else:
            return self._extract_from_mas_trace(data)
    
    def _extract_from_otel_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract content from OpenTelemetry/OpenInference trace format."""
        contents = []
        
        for session in data.get('sessions', []):
            spans = session.get('spans', [])
            
            for span in spans:
                openinf = span.get('openinference', {})
                attrs = span.get('attributes', {})
                span_kind = attrs.get('openinference.span.kind', '')
                span_id = span.get('span_id', '')
                
                # Extract from tool outputs (ground truth)
                if span_kind == 'TOOL':
                    tool_name = openinf.get('tool_name', attrs.get('tool.name', 'unknown'))
                    output = openinf.get('output_value', '')
                    
                    text = self._extract_text_from_otel_output(output)
                    if text and len(text) > 20:
                        contents.append({
                            'text': text,
                            'source': f"tool:{tool_name}",
                            'source_type': 'tool',
                            'span_id': span_id
                        })
                
                # Extract from LLM outputs (agent-generated content)
                elif span_kind == 'LLM':
                    model_name = openinf.get('llm_model_name', 'unknown')
                    output = openinf.get('output_value', '')
                    
                    text = self._extract_text_from_llm_output(output)
                    if text and len(text) > 50:
                        contents.append({
                            'text': text,
                            'source': f"agent:{model_name}",
                            'source_type': 'agent',
                            'span_id': span_id
                        })
        
        return self._deduplicate(contents)
    
    def _extract_text_from_otel_output(self, output: str) -> str:
        """Parse OpenTelemetry tool output JSON and extract content."""
        try:
            data = json.loads(output)
            if isinstance(data, dict):
                # Get content from tool message
                content = data.get('content', '')
                if content:
                    return content
        except json.JSONDecodeError:
            pass
        except:
            pass
        
        # Return as-is if it's plain text
        if output and not output.startswith('{'):
            return output
        return ''
    
    def _extract_text_from_llm_output(self, output: str) -> str:
        """Parse LLM output JSON and extract the generated text."""
        try:
            data = json.loads(output)
            if isinstance(data, dict):
                # Navigate LLMResult structure
                generations = data.get('generations', [[]])
                if generations and len(generations) > 0:
                    gen_list = generations[0]
                    if gen_list and len(gen_list) > 0:
                        gen = gen_list[0]
                        # Get text directly or from message
                        text = gen.get('text', '')
                        if text:
                            return text
                        message = gen.get('message', {})
                        if isinstance(message, dict):
                            kwargs = message.get('kwargs', {})
                            return kwargs.get('content', '')
        except json.JSONDecodeError:
            pass
        except:
            pass
        return ''
    
    def _extract_from_mas_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract content from custom MAS trace format."""
        contents = []
        spans = data.get('spans', [])
        
        for span in spans:
            # Extract from tool outputs (ground truth)
            if span.get('span_kind') == 'TOOL':
                attrs = span.get('attributes', {})
                tool_output = attrs.get('tool.output', '')
                tool_name = attrs.get('tool.name', 'unknown')
                
                text = self._extract_text_from_output(tool_output)
                if text and len(text) > 50:
                    contents.append({
                        'text': text,
                        'source': f"tool:{tool_name}",
                        'source_type': 'tool',
                        'span_id': span.get('span_id', '')
                    })
            
            # Extract from agent messages (generated content)
            elif span.get('span_kind') == 'message':
                attrs = span.get('attributes', {})
                message = attrs.get('mas.message.content', '')
                sender = attrs.get('mas.message.sender', 'unknown')
                
                text = self._extract_text_from_message(message)
                if text and len(text) > 50:
                    contents.append({
                        'text': text,
                        'source': f"agent:{sender}",
                        'source_type': 'agent',
                        'span_id': span.get('span_id', '')
                    })
        
        return self._deduplicate(contents)
    
    def _extract_text_from_output(self, output: str) -> str:
        """Parse tool output JSON and extract answer text."""
        try:
            data = json.loads(output)
            if isinstance(data, dict):
                # Skip errors
                if data.get('error') or data.get('fallback'):
                    return ''
                return data.get('answer', '') or data.get('content', '') or data.get('text', '')
        except json.JSONDecodeError:
            # Try to extract answer even from malformed JSON
            match = re.search(r'"answer"\s*:\s*"(.*?)(?:"\s*[,}]|"$)', output, re.DOTALL)
            if match:
                answer = match.group(1).replace('\\n', '\n').replace('\\"', '"')
                return answer
        except:
            pass
        return ''
    
    def _extract_text_from_message(self, message: str) -> str:
        """Parse message JSON and extract main content."""
        try:
            data = json.loads(message)
            if isinstance(data, dict):
                if 'summary' in data:
                    return data['summary']
                if 'wikipedia' in data and isinstance(data['wikipedia'], dict):
                    return data['wikipedia'].get('answer', '')
                return data.get('answer', '') or data.get('content', '')
        except:
            pass
        return ''
    
    def _deduplicate(self, contents: List[Dict]) -> List[Dict]:
        """Remove duplicate content, but keep one from each source type."""
        tool_contents = [c for c in contents if c['source_type'] == 'tool']
        agent_contents = [c for c in contents if c['source_type'] == 'agent']
        
        def dedup_group(items):
            seen = set()
            unique = []
            for item in items:
                key = item['text'][:100]
                if key not in seen:
                    seen.add(key)
                    unique.append(item)
            return unique
        
        return dedup_group(tool_contents) + dedup_group(agent_contents)
    
    def extract_facts_with_llm(self, text: str) -> List[str]:
        """Use OpenRouter LLM to extract atomic facts from text."""
        if not self.api_key:
            raise ValueError("OpenRouter API key not set. Set OPENROUTER_API_KEY env var or pass api_key.")
        
        prompt = """Extract all verifiable atomic facts from the following text.
Each fact should be:
- A single, self-contained statement
- Factually verifiable (can be checked against external sources)
- Atomic (cannot be broken down further)

Return ONLY a JSON array of strings, each string being one fact.
Example: ["Fact 1", "Fact 2", "Fact 3"]

Text:
"""
        
        response = requests.post(
            self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "user", "content": prompt + text}
                ],
                "temperature": 0
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"API error: {response.status_code} - {response.text}")
        
        result = response.json()
        content = result['choices'][0]['message']['content']
        
        # Parse the JSON array from response
        try:
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            facts = json.loads(content.strip())
            return facts if isinstance(facts, list) else []
        except:
            return [line.strip().lstrip("- ").lstrip("•") 
                    for line in content.split("\n") 
                    if line.strip() and not line.startswith("[")]
    
    def generate_fact_table(
        self, 
        input_file: str, 
        output_file: str = None
    ) -> Dict[str, Any]:
        """
        Generate a fact table from a trace JSON file.
        
        Args:
            input_file: Path to trace JSON file
            output_file: Optional output path (default: fact_table.json in output dir)
            
        Returns:
            Fact table dictionary with tool_facts and agent_facts
        """
        # Load trace
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Get task info
        trace_format = self.detect_trace_format(data)
        if trace_format == 'mas':
            task = data.get('task', {})
            task_desc = task.get('description', '')
            run_id = data.get('run_id', '')
        else:
            # OpenTelemetry format - get from first session
            sessions = data.get('sessions', [])
            run_id = sessions[0].get('trace_id', '') if sessions else ''
            task_desc = ''  # Not typically stored in OTEL traces
        
        # Extract content
        contents = self.extract_content_from_trace(data)
        print(f"Found {len(contents)} content sources")
        
        # Extract facts from each content
        tool_facts = []
        agent_facts = []
        fact_id = 1
        
        for content in contents:
            print(f"  Extracting facts from {content['source']}...")
            try:
                facts = self.extract_facts_with_llm(content['text'])
            except Exception as e:
                print(f"    Warning: Failed to extract facts: {e}")
                continue
            
            source_type = content['source_type']
            
            for claim in facts:
                fact = Fact(
                    fact_id=fact_id,
                    claim=claim,
                    source=content['source'],
                    source_type=source_type,
                    span_id=content['span_id']
                )
                if source_type == 'tool':
                    tool_facts.append(fact)
                else:
                    agent_facts.append(fact)
                fact_id += 1
        
        # Build output
        fact_table = {
            "run_id": run_id,
            "task": task_desc,
            "generated_at": datetime.now().isoformat(),
            "trace_format": trace_format,
            "summary": {
                "total_facts": len(tool_facts) + len(agent_facts),
                "tool_facts_count": len(tool_facts),
                "agent_facts_count": len(agent_facts)
            },
            "tool_facts": [asdict(f) for f in tool_facts],
            "agent_facts": [asdict(f) for f in agent_facts],
            "all_facts": [asdict(f) for f in tool_facts + agent_facts]
        }
        
        # Save if output file specified
        if output_file:
            os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(fact_table, f, indent=2, ensure_ascii=False)
            print(f"\n[OK] Generated fact table -> {output_file}")
        
        print(f"  Tool facts (ground truth): {len(tool_facts)}")
        print(f"  Agent facts (to verify):   {len(agent_facts)}")
        
        return fact_table


def main():
    """CLI entry point for standalone usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate fact table from MAS trace')
    parser.add_argument('input', help='Input trace JSON file')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument('-m', '--model', default=config.MODEL_NAME,
                       help=f'OpenRouter model (default: {config.MODEL_NAME})')
    parser.add_argument('-k', '--api-key', help='OpenRouter API key')
    
    args = parser.parse_args()
    
    generator = FactTableGenerator(api_key=args.api_key, model=args.model)
    generator.generate_fact_table(args.input, args.output)


if __name__ == '__main__':
    main()
