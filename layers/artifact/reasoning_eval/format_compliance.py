"""
Format Compliance Metric Module
===============================

Validates that agent outputs comply with format directives
(JSON, XML, Controlled Vocabulary, Markdown, etc.) explicitly
stated in their system prompts.
"""

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional

from layers.common import write_json
from layers import config

@dataclass
class FormatDirective:
    agent: str
    schema_type: str
    constraint: str
    parsed_schema: dict
    source_text: str
    strictness: str

@dataclass
class FormatViolation:
    step: int
    agent: str
    directive: FormatDirective
    violation_type: str
    severity: str
    detail: str
    actual_output_snippet: str

@dataclass
class FormatComplianceResult:
    overall_compliance_rate: float
    per_agent_compliance: Dict[str, float]
    directives_found: int
    agents_with_directives: List[str]
    agents_without_directives: List[str]
    total_constrained_outputs: int
    compliant_outputs: int
    violations: List[FormatViolation]
    compliance_progressive: List[float]

class FormatComplianceMetric:
    def __init__(self, strict: bool = getattr(config, "FORMAT_COMPLIANCE_STRICT", True)):
        self.strict = strict
        
    def extract_directives(self, system_prompts: Dict[str, str], task_description: str) -> Dict[str, List[FormatDirective]]:
        directives = {}
        for agent, prompt in system_prompts.items():
            agent_dirs = self._mine_patterns(agent, prompt)
            if agent_dirs:
                directives[agent] = agent_dirs
        
        return directives
        
    def _mine_patterns(self, agent: str, text: str) -> List[FormatDirective]:
        directives = []
        
        # 1. JSON Schema with ONLY
        json_strict_match = re.search(r'Return\s+ONLY\s+a\s+JSON[^\{]*(\{.*?\})', text, re.IGNORECASE | re.DOTALL)
        if json_strict_match:
            example_str = self._extract_brace_balanced(json_strict_match.group(0), text[json_strict_match.start():])
            if example_str:
                schema = self._derive_json_schema(example_str)
                if schema:
                    directives.append(FormatDirective(
                        agent=agent,
                        schema_type='json_schema',
                        constraint='Return ONLY a JSON object',
                        parsed_schema=schema,
                        source_text=json_strict_match.group(0),
                        strictness='strict'
                    ))
        elif '{' in text and '}' in text:
            # Soft JSON example
            matches = re.finditer(r'\{[^{}]*\}', text)
            for m in matches:
                example_str = self._extract_brace_balanced(m.group(0), text[m.start():])
                if example_str:
                    schema = self._derive_json_schema(example_str)
                    if schema:
                        directives.append(FormatDirective(
                            agent=agent,
                            schema_type='json_example',
                            constraint='Inline JSON example',
                            parsed_schema=schema,
                            source_text=m.group(0),
                            strictness='soft'
                        ))
                        break

        # 2. Controlled vocabulary
        vocab_match = re.search(r'ONLY\s+one\s+word[^"\']*((?:["\'][^"\']+["\']\s*(?:or|and|,)?\s*)+)', text, re.IGNORECASE)
        if vocab_match:
            allowed = re.findall(r'["\']([^"\']+)["\']', vocab_match.group(1))
            if allowed:
                directives.append(FormatDirective(
                    agent=agent,
                    schema_type='controlled_vocabulary',
                    constraint='respond with ONLY one word',
                    parsed_schema={'allowed_values': allowed},
                    source_text=vocab_match.group(0),
                    strictness='strict'
                ))
                
        # 3. XML format
        xml_match = re.search(r'XML\s+format|(<[a-zA-Z0-9_]+>.*?</[a-zA-Z0-9_]+>)', text, re.IGNORECASE | re.DOTALL)
        if xml_match:
            tags = re.findall(r'<([a-zA-Z0-9_]+)>', text)
            directives.append(FormatDirective(
                agent=agent,
                schema_type='xml_schema',
                constraint='respond in XML format',
                parsed_schema={'required_tags': list(set(tags))},
                source_text=xml_match.group(0),
                strictness='strict' if 'ONLY' in text[max(0, xml_match.start()-20):xml_match.start()] else 'soft'
            ))

        # 4. Markdown format
        markdown_match = re.search(r'(?:output as markdown|use bullet points)', text, re.IGNORECASE)
        if markdown_match:
            directives.append(FormatDirective(
                agent=agent,
                schema_type='markdown_format',
                constraint=markdown_match.group(0),
                parsed_schema={'required_elements': []},
                source_text=markdown_match.group(0),
                strictness='soft'
            ))

        # 5. Negative constraint
        neg_match = re.search(r'Do\s+NOT\s+(?:output|use|include)\s+([^\.]+)', text, re.IGNORECASE)
        if neg_match:
            directives.append(FormatDirective(
                agent=agent,
                schema_type='negative_constraint',
                constraint=neg_match.group(0),
                parsed_schema={'forbidden': [neg_match.group(1).strip()]},
                source_text=neg_match.group(0),
                strictness='strict'
            ))

        return directives
        
    def _extract_brace_balanced(self, start_token: str, full_text: str) -> Optional[str]:
        start_idx = full_text.find('{')
        if start_idx == -1:
            return None
        
        count = 0
        for i in range(start_idx, len(full_text)):
            if full_text[i] == '{':
                count += 1
            elif full_text[i] == '}':
                count -= 1
                if count == 0:
                    return full_text[start_idx:i+1]
        return None
        
    def _derive_json_schema(self, example_str: str) -> Optional[Dict]:
        try:
            s = re.sub(r'"\.\.\."', '""', example_str)
            s = re.sub(r'\.\.\.', '""', s)
            data = json.loads(s)
            if not isinstance(data, dict):
                return None
                
            return {
                'required_keys': list(data.keys()),
                'key_types': {k: type(v).__name__ for k, v in data.items()},
                'example': data
            }
        except json.JSONDecodeError:
            return None

    def validate_output(self, step: int, agent: str, output: str, directives: List[FormatDirective]) -> List[FormatViolation]:
        violations = []
        for directive in directives:
            if directive.schema_type in ('json_schema', 'json_example'):
                v = self._validate_json(step, agent, output, directive)
                if v: violations.append(v)
            elif directive.schema_type == 'controlled_vocabulary':
                v = self._validate_vocab(step, agent, output, directive)
                if v: violations.append(v)
            elif directive.schema_type == 'xml_schema':
                v = self._validate_xml(step, agent, output, directive)
                if v: violations.append(v)
            elif directive.schema_type == 'markdown_format':
                v = self._validate_markdown(step, agent, output, directive)
                if v: violations.append(v)
            elif directive.schema_type == 'negative_constraint':
                v = self._validate_negative(step, agent, output, directive)
                if v: violations.append(v)
        return violations

    def _validate_json(self, step: int, agent: str, output: str, directive: FormatDirective) -> Optional[FormatViolation]:
        text = output.strip()
        has_fences = False
        if text.startswith('```') and text.endswith('```'):
            has_fences = True
            lines = text.split('\n')
            if len(lines) >= 2:
                text = '\n'.join(lines[1:-1]).strip()
                if text.startswith('json'):
                    text = text[4:].strip()
        
        if self.strict and has_fences and directive.strictness == 'strict':
            return FormatViolation(step, agent, directive, 'format_drift', 'warning', 'Markdown fences used despite ONLY instruction', output[:200])

        start_idx = text.find('{')
        if start_idx > 0 and directive.strictness == 'strict':
            return FormatViolation(step, agent, directive, 'preamble_violation', 'critical', 'Preamble before JSON', output[:200])
        
        if start_idx != -1:
            text = text[start_idx:]
            end_idx = text.rfind('}')
            if end_idx != -1:
                text = text[:end_idx+1]
        
        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                return FormatViolation(step, agent, directive, 'not_json', 'critical', 'Output is not a JSON object', output[:200])
            
            schema = directive.parsed_schema
            for k in schema.get('required_keys', []):
                if k not in data:
                    return FormatViolation(step, agent, directive, 'missing_key', 'critical', f'Missing required key: {k}', output[:200])
                
                expected_type = schema['key_types'].get(k)
                if expected_type:
                    val = data[k]
                    val_type = type(val).__name__
                    if expected_type == 'list' and not isinstance(val, list):
                        return FormatViolation(step, agent, directive, 'type_mismatch', 'critical', f'Key {k} should be list, got {val_type}', output[:200])
                    elif expected_type == 'dict' and not isinstance(val, dict):
                        return FormatViolation(step, agent, directive, 'type_mismatch', 'critical', f'Key {k} should be dict, got {val_type}', output[:200])
            
        except json.JSONDecodeError:
            return FormatViolation(step, agent, directive, 'not_json', 'critical', 'Failed to parse JSON', output[:200])
            
        return None

    def _validate_vocab(self, step: int, agent: str, output: str, directive: FormatDirective) -> Optional[FormatViolation]:
        text = output.strip().lower()
        allowed = [v.lower() for v in directive.parsed_schema.get('allowed_values', [])]
        
        text_clean = re.sub(r'[^\w\s]', '', text)
        if text_clean not in allowed:
            return FormatViolation(step, agent, directive, 'controlled_vocab_mismatch', 'critical', f'Output "{text_clean}" not in allowed values', output[:200])
        return None

    def _validate_xml(self, step: int, agent: str, output: str, directive: FormatDirective) -> Optional[FormatViolation]:
        try:
            root = ET.fromstring(output.strip())
            tags = {elem.tag for elem in root.iter()}
            for req in directive.parsed_schema.get('required_tags', []):
                if req not in tags:
                    return FormatViolation(step, agent, directive, 'missing_key', 'critical', f'Missing XML tag: {req}', output[:200])
        except ET.ParseError:
            return FormatViolation(step, agent, directive, 'schema_mismatch', 'critical', 'Failed to parse XML', output[:200])
        return None
        
    def _validate_markdown(self, step: int, agent: str, output: str, directive: FormatDirective) -> Optional[FormatViolation]:
        if 'bullet' in directive.constraint.lower() and not re.search(r'^\s*[-*+]\s', output, re.MULTILINE):
            return FormatViolation(step, agent, directive, 'schema_mismatch', 'warning', 'Missing bullet points', output[:200])
        return None

    def _validate_negative(self, step: int, agent: str, output: str, directive: FormatDirective) -> Optional[FormatViolation]:
        forbidden = directive.parsed_schema.get('forbidden', [])
        for f in forbidden:
            if f.lower() in output.lower():
                return FormatViolation(step, agent, directive, 'forbidden_content', 'critical', f'Found forbidden content: {f}', output[:200])
        return None

    def analyze(self, trace_path: str, output_path: str) -> Dict:
        with open(trace_path, 'r', encoding='utf-8') as f:
            traces = json.load(f)
            
        system_prompts = traces.get('system_prompts', {})
        task_description = traces.get('task_description', '')
        
        directives_map = self.extract_directives(system_prompts, task_description)
        
        agents_with_directives = list(directives_map.keys())
        agents_without_directives = [a for a in system_prompts.keys() if a not in directives_map]
        
        total_constrained_outputs = 0
        compliant_outputs = 0
        violations = []
        
        agent_stats = {a: {'total': 0, 'compliant': 0} for a in agents_with_directives}
        compliance_progressive = []
        
        directives_found = sum(len(d) for d in directives_map.values())
        
        for session in traces.get('sessions', []):
            for interaction in session.get('interactions', []):
                if interaction.get('interaction_type') == 'agent_response':
                    raw_source = interaction.get('source', '')
                    agent = raw_source
                    
                    if agent not in directives_map:
                        stripped = agent.replace('agent:', '')
                        if stripped in directives_map:
                            agent = stripped
                        elif f"{stripped}_agent" in directives_map:
                            agent = f"{stripped}_agent"

                    if agent in directives_map:
                        total_constrained_outputs += 1
                        agent_stats[agent]['total'] += 1
                        
                        output = interaction.get('output_text', '')
                        step = interaction.get('step', 0)
                        
                        step_violations = self.validate_output(step, agent, output, directives_map[agent])
                        
                        if not any(v.severity == 'critical' for v in step_violations):
                            compliant_outputs += 1
                            agent_stats[agent]['compliant'] += 1
                        
                        violations.extend(step_violations)
                        
                        compliance_progressive.append(compliant_outputs / total_constrained_outputs)
        
        overall_rate = compliant_outputs / total_constrained_outputs if total_constrained_outputs > 0 else 0.0
        per_agent = {a: (stats['compliant'] / stats['total'] if stats['total'] > 0 else 0.0) 
                     for a, stats in agent_stats.items()}
        
        result_dict = {
            "overall_compliance_rate": overall_rate,
            "per_agent_compliance": per_agent,
            "directives_found": directives_found,
            "agents_with_directives": agents_with_directives,
            "agents_without_directives": agents_without_directives,
            "total_constrained_outputs": total_constrained_outputs,
            "compliant_outputs": compliant_outputs,
            "violations": [asdict(v) for v in violations],
            "compliance_progressive": compliance_progressive
        }
        
        write_json(output_path, result_dict)
        return result_dict

    def print_report(self, result: Dict):
        print("\n" + "="*60)
        print("FORMAT COMPLIANCE REPORT")
        print("="*60)
        print(f"  Format Compliance Rate: {result['overall_compliance_rate']:.1%} ({result['compliant_outputs']}/{result['total_constrained_outputs']})")
        print(f"  Directives Found: {result['directives_found']}")
        if result['per_agent_compliance']:
            print("\n  --- Per-Agent Compliance ---")
            for a, rate in result['per_agent_compliance'].items():
                print(f"    - {a}: {rate:.1%}")
        
        critical = [v for v in result['violations'] if v['severity'] == 'critical']
        if critical:
            print(f"\n  --- Critical Violations ({len(critical)}) ---")
            for v in critical[:5]:
                print(f"    - Step {v['step']} ({v['agent']}): {v['violation_type']} - {v['detail']}")
        print("="*60 + "\n")
