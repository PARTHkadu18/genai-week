# Day 1 Chat — OpenRouter Terminal Chatbot

A lightweight terminal chatbot built with the OpenAI-compatible Python SDK targeting OpenRouter's free models (`base_url="https://openrouter.ai/api/v1"`).

## Features

- **OpenRouter Free Model Support**: Uses `openai.OpenAI` with `base_url="https://openrouter.ai/api/v1"` (defaults to `openrouter/free`, configurable via `--model` or `OPENROUTER_MODEL`).
- **Full Multi-Turn Context**: Maintains `system`, `user`, and `assistant` messages and sends the full trimmed list on every turn.
- **History Trimming (`history.py`)**: Keeps the most recent 10 turns by default (`--max-turns` to override) while always preserving the `system` message.
- **Per-Turn Token Estimation (`tiktoken`)**: Estimates prompt, reply, and total tokens each turn.
- **Slash Commands**:
  - `/system <text>` — Change the system prompt mid-session.
  - `/reset` — Clear conversation history while keeping the system prompt.
  - `/save <file>` — Save the conversation transcript (`system`, `user`, `assistant` messages) as JSON.
  - `/help` — Show available commands.
  - `/exit` / `/quit` — Exit the chat loop.
- **Resilient Retries**: Catches rate limits (`429`) and network/transient errors, prints a status message, and retries with backoff without crashing the chat loop.

## Token Estimation Note

> **Note on Tokenizers:** Per-turn token estimates are computed using OpenAI's `tiktoken` library (falling back to the `cl100k_base` encoding for non-OpenAI model IDs). Because OpenRouter free models (such as Llama, Qwen, Mistral, Gemma, or DeepSeek variants) use different model-specific tokenizers, the `tiktoken` numbers are approximations rather than exact token counts for those models.

## Setup

1. Activate your virtual environment (from the repo root):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r day1-chat\requirements.txt
   ```

3. Set your OpenRouter API key in `.env` (in the repo root or `day1-chat/`):

   ```env
   OPENROUTER_API_KEY=sk-or-v1-your-key-here
   ```

## Usage

```powershell
python day1-chat\chat.py
```

Optional flags:

```powershell
python day1-chat\chat.py --model "meta-llama/llama-3.3-70b-instruct:free" --system "You are a concise tutor." --max-turns 10
```

## Running Tests

```powershell
python -m unittest day1-chat\test_history.py -v
```
