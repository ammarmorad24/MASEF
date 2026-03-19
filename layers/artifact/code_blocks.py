"""
Code Block Detection and Extraction
====================================
Provides data structures and utilities for detecting, extracting,
and storing code blocks found in MAS trace interactions.

Code blocks are treated as a separate artifact from facts — they have
their own evaluation methodology (syntax, execution, quality) that
doesn't fit the fact/claim model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class CodeBlock:
    """Represents a single extracted code block from a trace interaction."""
    code_id: int
    fact_id: int                   # Links to the replacement fact in fact_table
    source: str
    source_type: str               # 'tool:{name}' or 'agent:{name}'
    description: str               # LLM-generated description of what the code does
    language: str                  # Detected or inferred language
    code: str                      # Raw code block
    context: str                   # Surrounding context from the trace

    def to_dict(self) -> dict:
        return asdict(self)


# Pattern to detect fenced code blocks: ```language ... ```
_FENCED_CODE_PATTERN = re.compile(
    r'```(\w*)\s*\n(.*?)```',
    re.DOTALL
)

# Pattern for indented code blocks (4+ spaces or 1+ tabs, multiple lines)
_INDENTED_CODE_PATTERN = re.compile(
    r'(?:^(?:    |\t).+\n?){3,}',
    re.MULTILINE
)

# Languages to recognize in fenced blocks
_KNOWN_LANGUAGES = {
    'python', 'py', 'javascript', 'js', 'typescript', 'ts',
    'java', 'c', 'cpp', 'c++', 'csharp', 'c#', 'go', 'rust',
    'ruby', 'php', 'swift', 'kotlin', 'scala', 'r', 'sql',
    'bash', 'sh', 'shell', 'html', 'css', 'json', 'yaml', 'xml',
    'markdown', 'md', 'lua', 'perl', 'haskell', 'ocaml',
}


def _normalize_language(lang: str) -> str:
    """Normalize a language identifier to a canonical form."""
    lang = lang.lower().strip()
    aliases = {
        'py': 'python',
        'js': 'javascript',
        'ts': 'typescript',
        'c++': 'cpp',
        'c#': 'csharp',
        'sh': 'bash',
        'shell': 'bash',
        'md': 'markdown',
    }
    return aliases.get(lang, lang)


def extract_code_blocks(text: str) -> list[dict]:
    """
    Extract all code blocks from a text string.

    Detects both fenced code blocks (```language ... ```)
    and indented code blocks (4+ spaces or tabs).

    Args:
        text: The text to search for code blocks

    Returns:
        List of dicts with 'language' and 'code' keys
    """
    blocks = []

    # Extract fenced code blocks
    for match in _FENCED_CODE_PATTERN.finditer(text):
        raw_lang = match.group(1).strip()
        code = match.group(2).strip()
        if not code:
            continue
        language = _normalize_language(raw_lang) if raw_lang else 'unknown'
        blocks.append({
            'language': language,
            'code': code,
        })

    # Extract indented code blocks (only if no fenced blocks found,
    # or if indented blocks are significantly different)
    if not blocks:
        for match in _INDENTED_CODE_PATTERN.finditer(text):
            code = match.group(0).strip()
            if not code:
                continue
            # Try to infer language from context
            blocks.append({
                'language': 'unknown',
                'code': code,
            })

    return blocks


def has_code_blocks(text: str) -> bool:
    """Check if text contains any code blocks."""
    if _FENCED_CODE_PATTERN.search(text):
        return True
    if _INDENTED_CODE_PATTERN.search(text):
        return True
    return False


def write_code_blocks_json(
    code_blocks: list[CodeBlock],
    output_path: str | Path,
) -> Path:
    """Write code blocks to a JSON file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [cb.to_dict() for cb in code_blocks]
    with target.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return target


def load_code_blocks_json(input_path: str | Path) -> list[CodeBlock]:
    """Load code blocks from a JSON file."""
    path = Path(input_path)
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    return [
        CodeBlock(
            code_id=item['code_id'],
            fact_id=item['fact_id'],
            source=item['source'],
            source_type=item['source_type'],
            description=item['description'],
            language=item['language'],
            code=item['code'],
            context=item.get('context', ''),
        )
        for item in data
    ]
