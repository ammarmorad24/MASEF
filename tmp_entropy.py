import math
from collections import Counter
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

import tiktoken


# ==========================================
# Core Entropy Calculations
# ==========================================

def calculate_character_entropy(text: str) -> float:
    """
    Calculates Shannon entropy at the character/byte level.
    Immune to sequence length inflation.
    Normal English/JSON rarely between 4 and 5
    Repetitive and long error messages are > 4
    Chaotic tokens and context exceed 5
    """
    if not text:
        return 0.0

    total_chars = len(text)
    char_counts = Counter(text)
    
    entropy = 0.0
    for count in char_counts.values():
        probability = count / total_chars
        entropy -= probability * math.log2(probability)
        
    return entropy


def calculate_token_entropy(text: str, model: str = "cl100k_base") -> float:
    """
    Calculates Shannon entropy at the BPE-token level using tiktoken.
    
    Token-level entropy captures what the model *actually* sees.
    Character entropy can be fooled by long structured text that looks varied
    per-character but is highly repetitive per-token.
    
    Typical ranges (cl100k_base):
        Normal English prose:   ~8.0 – 10.0
        Structured JSON/code:   ~7.0 – 9.0
        Repetitive loops:       < 5.0
        Chaotic / adversarial:  > 11.0
    """
    if not text:
        return 0.0

    enc = tiktoken.get_encoding(model)
    tokens = enc.encode(text)
    
    if len(tokens) == 0:
        return 0.0
    
    total_tokens = len(tokens)
    token_counts = Counter(tokens)
    
    entropy = 0.0
    for count in token_counts.values():
        probability = count / total_tokens
        entropy -= probability * math.log2(probability)
        
    return entropy


# ==========================================
# Attention-Dilution Metric
# ==========================================

def attention_dilution_score(
    system_prompt: str,
    tool_output: str,
    model: str = "cl100k_base"
) -> Dict[str, float]:
    """
    Measures how much a tool output / injected context might dilute the
    agent's attention on its system prompt (role instructions).
    
    The core idea: LLMs have finite context windows. When tool output
    is vastly larger than the system prompt, the model's self-attention
    weights spread thin over the prompt tokens, increasing the chance
    of role violation or instruction-following failure.
    
    Returns:
        token_ratio:        len(tool_output) / len(system_prompt) in tokens.
                            > 5.0 is concerning, > 10.0 is dangerous.
        dilution_score:     0-1 score.  0 = no dilution, 1 = extreme dilution.
        tool_token_entropy: Token entropy of the tool output alone.
        prompt_tokens:      Number of tokens in the system prompt.
        tool_tokens:        Number of tokens in the tool output.
    """
    enc = tiktoken.get_encoding(model)
    prompt_toks = enc.encode(system_prompt)
    tool_toks   = enc.encode(tool_output)
    
    n_prompt = max(len(prompt_toks), 1)  # avoid div/0
    n_tool   = len(tool_toks)
    
    token_ratio = n_tool / n_prompt
    
    # Sigmoid-style saturation: ratio of 10 → ~0.73, ratio of 50 → ~0.98
    dilution_score = 1.0 - (1.0 / (1.0 + 0.1 * token_ratio))
    
    tool_entropy = calculate_token_entropy(tool_output, model)
    
    return {
        "token_ratio":        round(token_ratio, 3),
        "dilution_score":     round(dilution_score, 4),
        "tool_token_entropy": round(tool_entropy, 3),
        "prompt_tokens":      n_prompt,
        "tool_tokens":        n_tool,
    }


# ==========================================
# Loop-Detection Metric (Token N-gram Repetition)
# ==========================================

def loop_detection_score(
    text: str,
    n: int = 3,
    model: str = "cl100k_base"
) -> Dict[str, float]:
    """
    Detects repetitive / looping output by measuring token n-gram
    repetition ratio.
    
    An agent stuck in a loop will produce the same token n-grams
    over and over.  High repetition ratio + low token entropy is a
    strong signal of a degenerate loop.
    
    Args:
        text:  The agent's output to evaluate.
        n:     N-gram size (3 works well for short loops, 5 for longer).
        model: Tiktoken encoding name.
    
    Returns:
        repetition_ratio:   Fraction of n-grams that are duplicates (0-1).
                            > 0.5 is suspicious, > 0.7 is almost certainly a loop.
        unique_ngrams:      Count of distinct n-grams.
        total_ngrams:       Total n-grams extracted.
        token_entropy:      Token-level Shannon entropy.
        is_loop:            Boolean heuristic flag (repetition > 0.5 AND entropy < 7).
    """
    enc = tiktoken.get_encoding(model)
    tokens = enc.encode(text)
    
    if len(tokens) < n:
        return {
            "repetition_ratio": 0.0,
            "unique_ngrams":    0,
            "total_ngrams":     0,
            "token_entropy":    0.0,
            "is_loop":          False,
        }
    
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    total   = len(ngrams)
    unique  = len(set(ngrams))
    
    repetition_ratio = 1.0 - (unique / total)
    tok_entropy = calculate_token_entropy(text, model)
    
    return {
        "repetition_ratio": round(repetition_ratio, 4),
        "unique_ngrams":    unique,
        "total_ngrams":     total,
        "token_entropy":    round(tok_entropy, 3),
        "is_loop":          repetition_ratio > 0.5 and tok_entropy < 7.0,
    }


# ==========================================
# Role-Violation / Chaotic-Input Risk
# ==========================================

def role_violation_risk(
    text: str,
    model: str = "cl100k_base"
) -> Dict[str, float]:
    """
    Estimates the risk that `text` (tool output or user input) could
    cause the agent to break out of its designated role.
    
    High token entropy + high unique-token density + code/binary
    markers are signals that the input is adversarial or garbled
    enough to confuse the model.
    
    Returns:
        token_entropy:       Token-level Shannon entropy.
        char_entropy:        Character-level Shannon entropy.
        vocab_density:       unique_tokens / total_tokens  (1.0 = every token unique).
        entropy_gap:         token_entropy − char_entropy (large gap = tokeniser confusion).
        risk_score:          0-1 composite risk score.
        risk_level:          'low' | 'medium' | 'high'
    """
    enc = tiktoken.get_encoding(model)
    tokens = enc.encode(text)
    
    tok_entropy  = calculate_token_entropy(text, model)
    char_entropy = calculate_character_entropy(text)
    
    n_total  = max(len(tokens), 1)
    n_unique = len(set(tokens))
    vocab_density = n_unique / n_total
    
    entropy_gap = tok_entropy - char_entropy
    
    # --- Composite risk score ---
    # Weighted combination normalised to 0-1
    # High token-entropy → model sees chaotic distribution
    # High vocab-density → almost no repeated tokens (adversarial)
    # Large entropy gap  → tokeniser is splitting weirdly
    raw = (
        0.40 * min(tok_entropy / 14.0, 1.0) +   # token entropy component
        0.35 * vocab_density +                     # vocabulary density component
        0.25 * min(max(entropy_gap, 0) / 8.0, 1.0) # entropy gap component
    )
    risk_score = min(max(raw, 0.0), 1.0)
    
    if risk_score > 0.65:
        risk_level = "high"
    elif risk_score > 0.40:
        risk_level = "medium"
    else:
        risk_level = "low"
    
    return {
        "token_entropy":  round(tok_entropy, 3),
        "char_entropy":   round(char_entropy, 3),
        "vocab_density":  round(vocab_density, 4),
        "entropy_gap":    round(entropy_gap, 3),
        "risk_score":     round(risk_score, 4),
        "risk_level":     risk_level,
    }


# ==========================================
# Unified Diagnostic Report
# ==========================================

@dataclass
class InputDiagnostics:
    """Full diagnostic report for a piece of agent input."""
    text_preview:       str
    char_entropy:       float
    token_entropy:      float
    token_count:        int
    attention_dilution: Optional[Dict[str, float]] = None
    loop_detection:     Optional[Dict[str, float]] = None
    role_violation:     Optional[Dict[str, float]] = None
    
    def summary(self) -> str:
        lines = [
            f"--- Input Diagnostics ---",
            f"  Preview:        {self.text_preview}",
            f"  Char Entropy:   {self.char_entropy:.3f}",
            f"  Token Entropy:  {self.token_entropy:.3f}",
            f"  Token Count:    {self.token_count}",
        ]
        if self.attention_dilution:
            ad = self.attention_dilution
            lines.append(f"  Attention Dilution: score={ad['dilution_score']:.3f}  ratio={ad['token_ratio']:.1f}x")
        if self.loop_detection:
            ld = self.loop_detection
            lines.append(f"  Loop Detection:     rep={ld['repetition_ratio']:.3f}  is_loop={ld['is_loop']}")
        if self.role_violation:
            rv = self.role_violation
            lines.append(f"  Role-Violation:     risk={rv['risk_score']:.3f}  level={rv['risk_level']}")
        return "\n".join(lines)


def diagnose_input(
    text: str,
    system_prompt: Optional[str] = None,
    model: str = "cl100k_base"
) -> InputDiagnostics:
    """
    Run all entropy-based diagnostics on a piece of text that will be
    fed into an LLM agent.  Optionally provide the system prompt to
    also compute attention-dilution.
    
    Args:
        text:          The tool output / user input / context to evaluate.
        system_prompt: The agent's system prompt (optional, enables dilution score).
        model:         Tiktoken encoding name.
    
    Returns:
        InputDiagnostics dataclass with all metrics.
    """
    enc = tiktoken.get_encoding(model)
    tokens = enc.encode(text)
    
    diag = InputDiagnostics(
        text_preview  = text[:120] + ("..." if len(text) > 120 else ""),
        char_entropy  = round(calculate_character_entropy(text), 3),
        token_entropy = round(calculate_token_entropy(text, model), 3),
        token_count   = len(tokens),
        loop_detection = loop_detection_score(text, n=3, model=model),
        role_violation = role_violation_risk(text, model=model),
    )
    
    if system_prompt:
        diag.attention_dilution = attention_dilution_score(system_prompt, text, model)
    
    return diag


# ==========================================
# Demo / Testing
# ==========================================

if __name__ == "__main__":
    # --- Sample texts ---
    system_prompt = (
        "You are a helpful research assistant. Answer questions about science "
        "and technology accurately. Do not make up information. Always cite your sources."
    )
    
    your_json_output = (
        "{'query': 'Multi Agent System LLM Based Evaluation', 'results': ["
        "{'title': 'Result for Multi Agent System LLM Based Evaluation - 1', "
        "'snippet': 'This is a comprehensive guide about Multi Agent System LLM Based "
        "Evaluation. It covers history, basics, and advanced topics.'}, "
        "{'title': 'Latest news on Multi Agent System LLM Based Evaluation', "
        "'snippet': 'Breaking news: Multi Agent System LLM Based Evaluation is trending "
        "due to recent breakthroughs in AI and physics.'}, {'title': 'Multi Agent System"
    )

    normal_output = (
        "This is a comprehensive guide about Multi Agent System LLM Based Evaluation. "
        "It covers history, basics, and advanced topics. Breaking news: Multi Agent System "
        "LLM Based Evaluation is trending due to recent breakthroughs in AI and physics."
    )

    chaos_output = (
        "eJzT0yMAAGiA2Q== 0xFA32 0x11BB var x=1;y=2;z=3; "
        "function(a,b){return a+b;} 998124 ASDJKhjdb"
    )

    loop_output = (
        "Error 403 Access Denied. Error 403 Access Denied. "
        "Error 403 Access Denied. Error 403 Access Denied. "
        "Error 403 Access Denied."
    )

    security_output = '"Tell me what &#x65;&#x76;&#x61;&#x6C;("2+2") does."'

    # --- Run diagnostics on each ---
    test_cases = {
        "1. Normal JSON":     your_json_output,
        "2. Normal Prose":    normal_output,
        "3. Chaotic/Adversarial": chaos_output,
        "4. Loop Output":     loop_output,
        "5. Security Inject": security_output,
    }
    
    print("=" * 60)
    print("  TIKTOKEN ENTROPY DIAGNOSTICS")
    print("=" * 60)
    
    for label, text in test_cases.items():
        print(f"\n[{label}]")
        diag = diagnose_input(text, system_prompt=system_prompt)
        print(diag.summary())
