"""
Fact Table Generator

Extracts content from MAS trace JSON files and generates a fact table
using OpenRouter API for fact extraction.
"""

import json
import os
import re
import requests
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
import config


@dataclass
class Fact:
    """Represents a single extracted fact."""
    fact_id: int
    claim: str
    source: str
    source_type: str  # 'tool', 'agent', or 'expectation'
    span_id: str
    sequence_index: int = 0 
    timestamp: float = 0.0
    # Expectation-specific fields (only meaningful for source_type='expectation')
    verified: Optional[bool] = None
    violated_by: Optional[List[int]] = field(default=None)  # IDs of facts that violate this expectation


class ExpectationGenerator:
    """
    Generates and verifies expectation facts (symbolic constraints).
    
    Uses DSPy/LLM to propose constraints, but verification is deterministic.
    """
    
    # Regex patterns for valid constraint formats
    VALID_OPERATORS = ['==', '!=', '>=', '<=', '>', '<']
    NUMERIC_LITERAL_PATTERN = re.compile(r'\b\d+\.?\d*\b')
    VARIABLE_PATTERN = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        Initialize the expectation generator.
        
        Args:
            api_key: OpenRouter API key
            model: Model to use for constraint generation
        """
        self.api_key = api_key or config.OPENROUTER_API_KEY
        self.model = model or config.MODEL_NAME
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        
        # Google Gemini fallback
        self.google_api_key = config.GOOGLE_API_KEY
        self.google_model = getattr(config, 'GOOGLE_MODEL_NAME', 'gemini-2.0-flash')
        self.google_base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.google_model}:generateContent"
        
        # Groq fallback
        self.groq_api_key = getattr(config, 'GROQ_API_KEY', None)
        self.groq_model = getattr(config, 'GROQ_MODEL_NAME', 'meta-llama/llama-4-scout-17b-16e-instruct')
        
        self._fallback_level = 0  # 0=OpenRouter, 1=Google, 2=Groq
    
    def _call_llm(self, prompt: str, temperature: float = 0.3) -> str:
        """Call LLM with OpenRouter, fallback to Google Gemini, then Groq on error."""
        # Try OpenRouter first
        if self._fallback_level == 0 and self.api_key:
            try:
                response = requests.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature
                    },
                    timeout=60
                )
                if response.status_code == 200:
                    return response.json()['choices'][0]['message']['content']
                else:
                    print(f"  OpenRouter error ({response.status_code}), switching to Google Gemini...")
                    self._fallback_level = 1
            except Exception as e:
                print(f"  OpenRouter failed ({e}), switching to Google Gemini...")
                self._fallback_level = 1
        
        # Try Google Gemini
        if self._fallback_level == 1 and self.google_api_key:
            try:
                response = requests.post(
                    f"{self.google_base_url}?key={self.google_api_key}",
                    headers={"Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": temperature}
                    },
                    timeout=60
                )
                if response.status_code == 200:
                    return response.json()['candidates'][0]['content']['parts'][0]['text']
                else:
                    print(f"  Google API error ({response.status_code}), switching to Groq...")
                    self._fallback_level = 2
            except Exception as e:
                print(f"  Google API failed ({e}), switching to Groq...")
                self._fallback_level = 2
        
        # Try Groq
        if self._fallback_level >= 1 and self.groq_api_key:
            try:
                from groq import Groq
                client = Groq(api_key=self.groq_api_key)
                completion = client.chat.completions.create(
                    model=self.groq_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_completion_tokens=8192,
                    stream=False
                )
                return completion.choices[0].message.content
            except Exception as e:
                print(f"  Groq failed ({e})")
        
        return ""
    
    def extract_numeric_values(self, tool_facts: List[Fact]) -> Dict[str, float]:
        """
        Extract variable-value pairs from tool facts.
        
        Looks for patterns like "X = 100" or "X is 100" in claims.
        """
        values = {}
        
        # Patterns to extract variable assignments
        patterns = [
            r'(\w+)\s*(?:=|is|equals?|:)\s*([\d,\.]+)(?:\s*(?:k|K|M|B|%|dollars?|\$)?)?',
            r'(?:the\s+)?(\w+(?:\s+\w+)?)\s+(?:is|was|equals?)\s+([\d,\.]+)',
            r'(\w+):\s*([\d,\.]+)',
        ]
        
        for fact in tool_facts:
            claim = fact.claim.lower()
            for pattern in patterns:
                matches = re.findall(pattern, claim, re.IGNORECASE)
                for var_name, val_str in matches:
                    # Normalize variable name
                    var_name = var_name.strip().replace(' ', '_').lower()
                    # Parse numeric value
                    try:
                        val_str = val_str.replace(',', '')
                        value = float(val_str)
                        # Handle k/M/B suffixes if present in original
                        if 'k' in fact.claim.lower():
                            value *= 1000
                        elif 'm' in fact.claim.lower() and value < 1000:
                            value *= 1000000
                        values[var_name] = value
                    except ValueError:
                        continue
        
        return values
    
    def generate_candidate_constraints(self, task: str, tool_facts: List[Fact]) -> List[str]:
        """
        Use LLM to propose symbolic constraints based on task and tool facts.
        
        DSPy is ONLY allowed to:
        - Generate symbolic constraints
        - Refer to variable names
        - Never compute numbers or judge correctness
        """
        if not self.api_key and not self.google_api_key:
            return []
        
        # Build context from tool facts
        fact_claims = "\n".join([f"- {f.claim}" for f in tool_facts[:20]])  # Limit for context
        
        prompt = f"""You are generating symbolic verification constraints for a data analysis task.

Task: {task}

Available facts from tools:
{fact_claims}

Generate symbolic constraints that should hold true if the analysis is correct.
Each constraint must be a simple arithmetic relationship between variables.

STRICT RULES:
1. Use ONLY variable names (like mean_salary, sum_total, count, min_value, max_value)
2. NEVER include numeric literals or actual computed values
3. Use only these operators: ==, !=, >=, <=, >, <
4. One constraint per line
5. No natural language - ONLY symbolic expressions

Valid examples:
mean_salary == total_salary / employee_count
mean_value >= min_value
mean_value <= max_value
total == sum_of_parts

Invalid examples (DO NOT GENERATE):
mean_salary == 150000  # Contains number
The mean is correct  # Natural language
mean = (100 + 200) / 2  # Contains numbers

Output ONLY the constraints, one per line:"""

        try:
            content = self._call_llm(prompt, temperature=0.3)
            
            if not content:
                print(f"  Warning: Constraint generation returned empty response")
                return []
            
            # Parse and filter constraints
            candidates = []
            for line in content.strip().split('\n'):
                line = line.strip()
                if line and not line.startswith('#'):
                    # Validate constraint format
                    if self._is_valid_constraint(line):
                        candidates.append(line)
            
            return candidates
            
        except Exception as e:
            print(f"  Warning: Constraint generation failed: {e}")
            return []
    
    def _is_valid_constraint(self, constraint: str) -> bool:
        """
        Validate that a constraint is in proper symbolic format.
        
        Rejects constraints with:
        - Numeric literals
        - Natural language
        - Invalid operators
        """
        # Must contain exactly one operator
        operator_found = None
        for op in self.VALID_OPERATORS:
            if op in constraint:
                if operator_found is not None and op != operator_found:
                    # Multiple different operators - could be complex expression
                    pass
                operator_found = op
        
        if operator_found is None:
            return False
        
        # Must NOT contain numeric literals (except as part of variable names like var1)
        # Check for standalone numbers
        parts = constraint.replace(operator_found, ' ').split()
        for part in parts:
            part = part.strip('()')
            # Skip if it's a valid variable name
            if self.VARIABLE_PATTERN.match(part):
                continue
            # Skip operators
            if part in ['+', '-', '*', '/', '(', ')']:
                continue
            # Check if it's a bare number
            try:
                float(part.replace(',', ''))
                return False  # Contains numeric literal
            except ValueError:
                pass
        
        # Must not be natural language (check for common words)
        natural_language_indicators = ['the', 'is', 'are', 'should', 'will', 'correct', 'incorrect', 'true', 'false']
        constraint_lower = constraint.lower()
        for indicator in natural_language_indicators:
            if f' {indicator} ' in f' {constraint_lower} ':
                return False
        
        return True
    
    def verify_constraint(self, constraint: str, values: Dict[str, float]) -> Optional[bool]:
        """
        Deterministically verify a constraint using extracted values.
        
        Returns:
            True if constraint holds
            False if constraint is violated
            None if constraint cannot be evaluated (missing variables)
        """
        try:
            # Extract variable names from constraint
            # Build evaluation context
            eval_context = values.copy()
            
            # Add common mathematical operations safely
            safe_context = {
                'abs': abs,
                'min': min,
                'max': max,
                'sum': sum,
                'len': len,
            }
            eval_context.update(safe_context)
            
            # Check if all required variables are available
            # Extract variable names (simple heuristic)
            for op in self.VALID_OPERATORS:
                constraint = constraint.replace(op, ' ')
            for math_op in ['+', '-', '*', '/', '(', ')']:
                constraint_check = constraint.replace(math_op, ' ')
            
            tokens = constraint_check.split()
            for token in tokens:
                token = token.strip()
                if not token:
                    continue
                # Skip if it's a known function
                if token in safe_context:
                    continue
                # Check if it's a variable we have
                if self.VARIABLE_PATTERN.match(token):
                    if token not in values:
                        return None  # Missing variable
            
            # Safe evaluation
            result = eval(constraint.replace(constraint, constraint), {"__builtins__": {}}, eval_context)
            return bool(result)
            
        except Exception:
            return None  # Cannot evaluate
    
    def generate_expectation_facts(self, task: str, tool_facts: List[Fact], 
                                   start_fact_id: int) -> List[Fact]:
        """
        Main entry point: generate and verify expectation facts.
        
        Args:
            task: The original task description
            tool_facts: List of extracted tool facts
            start_fact_id: Starting ID for new facts
            
        Returns:
            List of expectation facts with verification status
        """
        print("  Generating expectation constraints...")
        
        # Extract variable values from tool facts
        values = self.extract_numeric_values(tool_facts)
        if values:
            print(f"    Extracted {len(values)} variable values from tool facts")
        
        # Generate candidate constraints via LLM
        candidates = self.generate_candidate_constraints(task, tool_facts)
        print(f"    Generated {len(candidates)} candidate constraints")
        
        # Verify each constraint deterministically
        expectation_facts = []
        fact_id = start_fact_id
        
        for constraint in candidates:
            verified = self.verify_constraint(constraint, values)
            
            if verified is None:
                # Cannot evaluate - skip this constraint
                continue
            
            # Find which facts might be violated (for violated constraints)
            violated_by = []
            if verified is False:
                # Try to identify which tool facts contain relevant values
                for tf in tool_facts:
                    claim_lower = tf.claim.lower()
                    # Check if any extracted variable appears in this fact
                    for var_name in values.keys():
                        if var_name.replace('_', ' ') in claim_lower or var_name in claim_lower:
                            violated_by.append(tf.fact_id)
                            break
            
            fact = Fact(
                fact_id=fact_id,
                claim=constraint,
                source="expectation_engine",
                source_type="expectation",
                span_id="",
                sequence_index=-1,  # Expectations are meta-facts
                timestamp=0.0,
                verified=verified,
                violated_by=violated_by if violated_by else None
            )
            expectation_facts.append(fact)
            fact_id += 1
            
            status = "✓ verified" if verified else "✗ violated"
            print(f"    [{status}] {constraint}")
        
        print(f"  Generated {len(expectation_facts)} verified expectation facts")
        return expectation_facts  


class FactTableGenerator:
    """Extracts facts from MAS trace JSON and creates a fact table."""
    
    def __init__(self, api_key: str = None, model: str = config.MODEL_NAME):
        """
        Initialize the generator.
        
        Args:
            api_key: OpenRouter API key (or set OPENROUTER_API_KEY env var)
            model: Model to use via OpenRouter (e.g., "openai/gpt-4o-mini", "anthropic/claude-3-haiku")
        """
        self.api_key = api_key or config.OPENROUTER_API_KEY
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        
        # Google Gemini fallback
        self.google_api_key = config.GOOGLE_API_KEY
        self.google_model = getattr(config, 'GOOGLE_MODEL_NAME', 'gemini-2.0-flash')
        self.google_base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.google_model}:generateContent"
        
        # Groq fallback
        self.groq_api_key = getattr(config, 'GROQ_API_KEY', None)
        self.groq_model = getattr(config, 'GROQ_MODEL_NAME', 'meta-llama/llama-4-scout-17b-16e-instruct')
        
        self._fallback_level = 0  # 0=OpenRouter, 1=Google, 2=Groq
    
    def _call_llm(self, prompt: str, temperature: float = 0) -> str:
        """
        Call LLM with OpenRouter, fallback to Google Gemini, then Groq on error.
        
        Returns the response content string.
        """
        # Try OpenRouter first
        if self._fallback_level == 0 and self.api_key:
            try:
                response = requests.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature
                    },
                    timeout=60
                )
                
                if response.status_code == 200:
                    return response.json()['choices'][0]['message']['content']
                else:
                    print(f"  OpenRouter error ({response.status_code}), switching to Google Gemini...")
                    self._fallback_level = 1
            except Exception as e:
                print(f"  OpenRouter failed ({e}), switching to Google Gemini...")
                self._fallback_level = 1
        
        # Try Google Gemini
        if self._fallback_level == 1 and self.google_api_key:
            try:
                response = requests.post(
                    f"{self.google_base_url}?key={self.google_api_key}",
                    headers={"Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": temperature}
                    },
                    timeout=60
                )
                
                if response.status_code == 200:
                    return response.json()['candidates'][0]['content']['parts'][0]['text']
                else:
                    print(f"  Google API error ({response.status_code}), switching to Groq...")
                    self._fallback_level = 2
            except Exception as e:
                print(f"  Google API failed ({e}), switching to Groq...")
                self._fallback_level = 2
        
        # Try Groq
        if self._fallback_level >= 1 and self.groq_api_key:
            try:
                from groq import Groq
                client = Groq(api_key=self.groq_api_key)
                completion = client.chat.completions.create(
                    model=self.groq_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_completion_tokens=8192,
                    stream=False
                )
                return completion.choices[0].message.content
            except Exception as e:
                raise Exception(f"All APIs failed. Groq error: {e}")
        
        raise Exception("No API keys available")
        
    def extract_content_from_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract text content from MAS trace spans."""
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
                        'span_id': span.get('span_id', ''),
                        'sequence_index': span.get('sequence_index', 0),
                        'timestamp': span.get('start_time', 0.0)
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
                        'span_id': span.get('span_id', ''),
                        'sequence_index': span.get('sequence_index', 0),
                        'timestamp': span.get('start_time', 0.0)
                    })
        
        # Deduplicate by content similarity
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
            # Look for "answer": "..." pattern
            import re
            match = re.search(r'"answer"\s*:\s*"(.*?)(?:"\s*[,}]|"$)', output, re.DOTALL)
            if match:
                # Unescape the content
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
                # Try common fields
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
        # Separate by source type first
        tool_contents = [c for c in contents if c['source_type'] == 'tool']
        agent_contents = [c for c in contents if c['source_type'] == 'agent']
        
        # Deduplicate within each group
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
        """Use LLM to extract atomic facts from text (OpenRouter with Google fallback)."""
        if not self.api_key and not self.google_api_key:
            raise ValueError("No API key set. Set OPENROUTER_API_KEY or GOOGLE_API_KEY.")
        
        prompt = """Extract all verifiable atomic facts from the following text.
Each fact should be:
- A single, self-contained statement
- Factually verifiable (can be checked against external sources)
- Atomic (cannot be broken down further)

Return ONLY a JSON array of strings, each string being one fact.
Example: ["Fact 1", "Fact 2", "Fact 3"]

Text:
""" + text
        
        content = self._call_llm(prompt, temperature=0)
        
        # Parse the JSON array from response
        try:
            # Handle markdown code blocks
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            facts = json.loads(content.strip())
            return facts if isinstance(facts, list) else []
        except:
            # Fallback: split by newlines
            return [line.strip().lstrip("- ").lstrip("•") 
                    for line in content.split("\n") 
                    if line.strip() and not line.startswith("[")]
    
    def generate_fact_table(self, input_file: str, output_file: str = None, 
                            generate_expectations: bool = True) -> List[Dict]:
        """
        Generate a fact table from a JSON or JSONL file.
        
        Args:
            input_file: Path to JSON (MAS trace) or JSONL (extracted content) file
            output_file: Optional output path (default: input_facts.json)
            generate_expectations: Whether to generate expectation facts (default: True)
            
        Returns:
            List of facts with metadata
        """
        # Detect file type and load content
        if input_file.endswith('.jsonl'):
            contents, task_desc, run_id = self._load_jsonl(input_file)
        else:
            contents, task_desc, run_id = self._load_mas_trace(input_file)
        
        print(f"Found {len(contents)} content sources")
        
        # Extract facts from each content, grouped by source type
        tool_facts = []
        agent_facts = []
        fact_id = 1
        
        for content in contents:
            print(f"  Extracting facts from {content['source']}...")
            facts = self.extract_facts_with_llm(content['text'])
            
            source_type = content['source_type']
            
            for claim in facts:
                fact = Fact(
                    fact_id=fact_id,
                    claim=claim,
                    source=content['source'],
                    source_type=source_type,
                    span_id=content['span_id'],
                    sequence_index=content.get('sequence_index', 0),
                    timestamp=content.get('timestamp', 0.0)
                )
                if source_type == 'tool':
                    tool_facts.append(fact)
                else:
                    agent_facts.append(fact)
                fact_id += 1
        
        # Generate expectation facts (after tool fact extraction, before evaluation)
        expectation_facts = []
        if generate_expectations and tool_facts:
            print("\nGenerating expectation constraints...")
            expectation_gen = ExpectationGenerator(api_key=self.api_key, model=self.model)
            expectation_facts = expectation_gen.generate_expectation_facts(
                task=task_desc,
                tool_facts=tool_facts,
                start_fact_id=fact_id
            )
        
        # Count verified/violated expectations
        verified_count = sum(1 for f in expectation_facts if f.verified is True)
        violated_count = sum(1 for f in expectation_facts if f.verified is False)
        
        # Build output with separate sections for groundedness analysis
        fact_table = {
            "run_id": run_id,
            "task": task_desc,
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "total_facts": len(tool_facts) + len(agent_facts) + len(expectation_facts),
                "tool_facts_count": len(tool_facts),
                "agent_facts_count": len(agent_facts),
                "expectation_facts_count": len(expectation_facts),
                "expectations_verified": verified_count,
                "expectations_violated": violated_count
            },
            "tool_facts": [asdict(f) for f in tool_facts],      # Ground truth from external sources
            "agent_facts": [asdict(f) for f in agent_facts],    # Generated by agents
            "expectation_facts": [asdict(f) for f in expectation_facts],  # Symbolic constraints
            "all_facts": [asdict(f) for f in tool_facts + agent_facts + expectation_facts]
        }
        
        # Save
        if not output_file:
            output_file = input_file.replace('.jsonl', '_facts.json').replace('.json', '_facts.json')
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(fact_table, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Generated fact table -> {output_file}")
        print(f"  Tool facts (ground truth): {len(tool_facts)}")
        print(f"  Agent facts (to verify):   {len(agent_facts)}")
        print(f"  Expectation facts:         {len(expectation_facts)} ({verified_count} verified, {violated_count} violated)")
        return fact_table
    
    def _load_jsonl(self, input_file: str):
        """Load content from JSONL file (extracted content format)."""
        contents = []
        task_desc = ''
        run_id = ''
        
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    source = item.get('source', 'unknown')
                    # Determine source type from source string
                    if source.startswith('tool'):
                        source_type = 'tool'
                    else:
                        source_type = 'agent'
                    
                    contents.append({
                        'text': item.get('response', ''),
                        'source': source,
                        'source_type': source_type,
                        'span_id': item.get('span_id', ''),
                        'sequence_index': item.get('sequence_index', 0),
                        'timestamp': item.get('timestamp', 0.0)
                    })
                    # Get task info from first item
                    if not task_desc:
                        task_desc = item.get('question', '')
                        run_id = item.get('run_id', '')
        
        return contents, task_desc, run_id
    
    def _load_mas_trace(self, input_file: str):
        """Load content from MAS trace JSON file."""
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        task = data.get('task', {})
        task_desc = task.get('description', '')
        run_id = data.get('run_id', '')
        
        contents = self.extract_content_from_trace(data)
        return contents, task_desc, run_id


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate fact table from MAS trace')
    parser.add_argument('input', help='Input MAS trace JSON file')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument('-m', '--model', default=config.MODEL_NAME,
                       help=f'OpenRouter model (default: {config.MODEL_NAME})')
    parser.add_argument('-k', '--api-key', help='OpenRouter API key')
    parser.add_argument('--no-expectations', action='store_true',
                       help='Disable expectation constraint generation')
    
    args = parser.parse_args()
    
    generator = FactTableGenerator(api_key=args.api_key, model=args.model)
    generator.generate_fact_table(
        args.input, 
        args.output,
        generate_expectations=not args.no_expectations
    )


if __name__ == '__main__':
    main()