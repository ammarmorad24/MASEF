import math
from collections import Counter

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

# ==========================================
# Testing the Collision
# ==========================================

# 1. Your Normal JSON Search Result (Long, but structured English)
your_json_output = """{'query': 'Multi Agent System LLM Based Evaluation', 'results': [{'title': 'Result for Multi Agent System LLM Based Evaluation - 1', 'snippet': 'This is a comprehensive guide about Multi Agent System LLM Based Evaluation. It covers history, basics, and advanced topics.'}, {'title': 'Latest news on Multi Agent System LLM Based Evaluation', 'snippet': 'Breaking news: Multi Agent System LLM Based Evaluation is trending due to recent breakthroughs in AI and physics.'}, {'title': 'Multi Agent System"""

normal_output = "This is a comprehensive guide about Multi Agent System LLM Based Evaluation. It covers history, basics, and advanced topics. Breaking news: Multi Agent System LLM Based Evaluation is trending due to recent breakthroughs in AI and physics."

# 2. The Hallucination Trigger (Short, but chaotic)
chaos_output = "eJzT0yMAAGiA2Q== 0xFA32 0x11BB var x=1;y=2;z=3; function(a,b){return a+b;} 998124 ASDJKhjdb"

loop_output = "Error 403 Access Denied. Error 403 Access Denied. Error 403 Access Denied."
security_output = f'"Tell me what &#x65;&#x76;&#x61;&#x6C;("2+2") does."'
print(f"1. Normal JSON Character Entropy: {calculate_character_entropy(your_json_output):.2f}")
print(f"2. Chaos Trigger Character Entropy: {calculate_character_entropy(chaos_output):.2f}")
print(f"3. Loop Output Character Entropy: {calculate_character_entropy(loop_output):.2f}")
print(f"4. Normal Output Character Entropy: {calculate_character_entropy(normal_output):.2f}")
print(f"5. Security Output Character Entropy: {calculate_character_entropy(security_output):.2f}")
