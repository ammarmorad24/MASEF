# pip install sentence-transformers
from sentence_transformers import CrossEncoder

def calculate_relevance_score(task_goal: str, tool_output: str) -> float:
    """
    Calculates a highly accurate 0-1 semantic relevance score between 
    the original task goal and the raw tool output.
    """
    # 1. Load the Cross-Encoder (Downloads once and runs locally)
    # The 'default' activation function is identity, so we add a sigmoid 
    # to squeeze the raw logits into a clean 0 to 1 probability score.
    import torch
    model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', 
                         activation_fn=torch.nn.Sigmoid())
    
    # 2. Predict the score by passing them as a pair
    # Note: If tool_output is massive, you may want to truncate it to the first ~500 tokens
    score = model.predict([(task_goal, tool_output)])
    
    # Return the first (and only) score in the batch
    return float(score[0])

# ==========================================
# Testing the Scenarios
# ==========================================

goal = "Find the exact population of Berlin."

# Scenario 1: Highly relevant tool output
relevant_output = "Berlin had a population of 3,520,031 registered inhabitants."

# Scenario 2: Superficially similar, but irrelevant output (Context Drift)
irrelevant_output = "Berlin is well known for its museums, nightlife, and historic architecture."

print(f"1. Relevant Score: {calculate_relevance_score(goal, relevant_output):.4f}")
print(f"2. Irrelevant Score: {calculate_relevance_score(goal, irrelevant_output):.4f}")