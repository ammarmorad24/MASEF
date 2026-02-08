# Hallucination Evaluation Framework

## Setup Instructions

### 1. Configure API Keys

This project requires API keys that should NOT be committed to Git.

1. Copy the example configuration file:
   ```bash
   cp config_example.py config.py
   ```

2. Edit `config.py` and replace `"your-api-key-here"` with your actual OpenRouter API key

3. The `config.py` file is already included in `.gitignore` and will not be tracked by Git

### 2. Get Your API Key

- Sign up at [OpenRouter](https://openrouter.ai/) to get your API key
- The key should start with `sk-or-v1-`

### Security Note

**NEVER** commit `config.py` to Git. Always use `config_example.py` as a template.
