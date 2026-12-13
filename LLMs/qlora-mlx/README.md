# Local QLoRA Telegram Bot (MLX)

Local 4-bit `Mistral-7B-Instruct` QLoRA fine-tuning on Apple Silicon ([MLX](https://github.com/ml-explore/mlx-examples/tree/main/lora)) paired with a Telegram reply bot that supports English + casual Hinglish, short-term conversation context, and relevance-gated long-term memory.

## What's Inside
- `data_telegram/build_dataset.py` — Generates `train.jsonl`, `valid.jsonl`, and `test.jsonl` for English + Hinglish replies.
- `scripts/lora.py` — QLoRA training & inference script (produces `telegram_adapters.npz`).
- `telegram_bot.py` — Telegram polling bot with LoRA adapters, heuristic temperature routing, short-term chat buffer, and JSON-backed long-term memory (`bot_memory.json`).
- `identity.md` — Persona and response/memory rules loaded into the bot's system prompt.

## Setup
Requires Apple Silicon (M-series), macOS >= 13.5, and Python >= 3.8.

```bash
python -m venv mlx-env
source mlx-env/bin/activate
pip install -r requirements.txt
```

Add your BotFather token to `.env`:
```env
TELEGRAM_BOT_TOKEN=your_token_here
```

## Run

1. **(Optional) Build dataset & train LoRA adapters:**
```bash
python data_telegram/build_dataset.py
python scripts/lora.py \
  --model mlx-community/Mistral-7B-Instruct-v0.2-4bit \
  --data data_telegram \
  --train \
  --adapter-file telegram_adapters.npz
```

2. **Start the Telegram bot:**
```bash
python telegram_bot.py
```

## Bot Commands
- `/remember <fact>` — Save a fact to long-term memory (`bot_memory.json`)
- `/memories` — List saved facts
- `/forget <number|all>` — Delete saved fact(s)
- `/reset` — Clear the short-term conversation buffer
