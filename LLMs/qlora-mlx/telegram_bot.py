"""Telegram polling bot powered by MLX + LoRA adapters.

Features:
- Loads the base 4-bit Mistral model and LoRA `.npz` adapters once at startup.
- Heuristic per-message temperature routing (`choose_temperature`).
- `top_p`, `min_p`, and repetition penalty via `mlx_lm.sample_utils` to avoid
  gibberish tokens while keeping replies natural.
- Short-term per-chat conversation memory (last N turns) with `/reset`.
- Persistent long-term memory (`bot_memory.json`) that automatically extracts
  and saves shared info, retrieves relevant facts for future replies, and
  supports `/remember`, `/memories`, and `/forget`.
"""

import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Deque, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm.sample_utils import make_logits_processors, make_sampler
import requests

# Reuse the repo's MLX LoRA loader from scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import utils as lora_utils  # noqa: E402
from models import LoRALinear  # noqa: E402

DEFAULT_IDENTITY_FILE = Path(__file__).resolve().parent / "identity.md"
SYSTEM_PROMPT = (
    "You are Ritul replying on Telegram. Match the sender's language "
    "(English or casual Hinglish) and keep replies natural, concise, and friendly."
)


def load_identity(identity_file: Optional[str]) -> str:
    """Load system instructions from identity.md, falling back to SYSTEM_PROMPT."""
    if identity_file:
        path = Path(identity_file)
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
    return SYSTEM_PROMPT

# Optional grounding facts so the bot doesn't dodge personal questions.
# Edit these to match your real preferences!
DEFAULT_FACTS = ""

FACTUAL_SIGNALS = (
    "?",
    " or ",
    " ya ",
    "when",
    "where",
    "what time",
    "which",
    "kitne",
    "kahan",
    "kab",
    "kaun",
    "kya scene",
    "car",
    "train",
)
CREATIVE_SIGNALS = ("suggest", "recommend", "idea", "joke", "bata koi", "plan")


def choose_temperature(message: str) -> float:
    """Pick sampling temperature heuristically based on the incoming message."""
    text = message.lower().strip()
    if any(sig in text for sig in FACTUAL_SIGNALS):
        return 0.15
    if any(sig in text for sig in CREATIVE_SIGNALS):
        return 0.55
    return 0.35


def load_lora_model(model_path: str, adapter_file: Optional[str]):
    """Load the base model and attach LoRA adapters from an `.npz` file."""
    print(f"Loading model: {model_path}")
    model, tokenizer, _ = lora_utils.load(model_path)
    lora_modules: List[LoRALinear] = []

    if adapter_file:
        adapter_path = Path(adapter_file)
        if not adapter_path.is_file():
            raise FileNotFoundError(
                f"Adapter file '{adapter_file}' not found. Train it first with scripts/lora.py."
            )

        adapters = list(mx.load(str(adapter_path)).items())
        q_loras = [(k, v) for k, v in adapters if "q_proj.lora_a" in k]
        lora_layers = len(q_loras)
        rank = q_loras[0][1].shape[1] if q_loras else 4

        model.freeze()
        for layer in model.model.layers[len(model.model.layers) - lora_layers :]:
            layer.self_attn.q_proj = LoRALinear.from_linear(
                layer.self_attn.q_proj, rank=rank
            )
            layer.self_attn.v_proj = LoRALinear.from_linear(
                layer.self_attn.v_proj, rank=rank
            )
            lora_modules.extend([layer.self_attn.q_proj, layer.self_attn.v_proj])
            if hasattr(layer, "block_sparse_moe"):
                layer.block_sparse_moe.gate = LoRALinear.from_linear(
                    layer.block_sparse_moe.gate
                )
                lora_modules.append(layer.block_sparse_moe.gate)

        model.load_weights(str(adapter_path), strict=False)
        print(f"Loaded LoRA adapters from {adapter_file} ({lora_layers} layers, rank={rank})")

    model.eval()
    return model, tokenizer, lora_modules


@contextmanager
def disable_lora(lora_modules: List[LoRALinear]):
    """Temporarily zero LoRA scale so the unmodified base model handles extraction."""
    saved_scales = [m.scale for m in lora_modules]
    for m in lora_modules:
        m.scale = 0.0
    try:
        yield
    finally:
        for m, s in zip(lora_modules, saved_scales):
            m.scale = s


STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "to",
    "of", "in", "on", "at", "for", "and", "or", "but", "so", "if", "do", "does",
    "did", "you", "your", "i", "my", "me", "we", "our", "it", "this", "that",
    "hi", "hii", "hello", "hey", "heyy", "good", "morning", "afternoon",
    "evening", "night", "gm", "gn", "ok", "okay", "sure", "yes", "no", "yeah",
    "yep", "nah", "thanks", "thank", "lol", "haha", "hmm", "bye",
    "hai", "hoon", "ho", "hain", "ko", "ke", "ka", "ki", "se", "mein", "pe",
    "bhai", "bro", "yaar", "haan", "nahi", "kya",
}
GREETING_MESSAGES = {
    "hi", "hii", "hello", "hey", "heyy", "hola", "namaste",
    "good morning", "gm", "good afternoon", "good evening", "good night", "gn",
    "whats up", "what's up", "wassup", "sup", "how are you", "how r u",
    "kya haal", "kaisa hai", "kaise ho", "ok", "okay", "sure", "thanks",
    "thank you", "lol", "haha", "cool", "nice", "bye",
}
MEMORY_QUERY_CUES = (
    "remember", "about me", "what do you know", "my facts", "who am i",
)


def _normalize_token(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _keywords(text: str) -> set:
    words = {
        _normalize_token(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in STOPWORDS
    }
    return {w for w in words if w not in STOPWORDS}


def should_retrieve_memory(text: str) -> bool:
    """Skip memory retrieval for greetings, short chatter, and acknowledgements."""
    cleaned = re.sub(r"[^\w\s?']", "", text.lower()).strip()
    if not cleaned or cleaned in GREETING_MESSAGES:
        return False
    if any(cue in cleaned for cue in MEMORY_QUERY_CUES):
        return True
    kw = _keywords(cleaned)
    return len(kw) >= 2 or ("?" in cleaned and len(kw) >= 1)


class LongTermMemory:
    """JSON-backed persistent memory store per chat_id."""

    def __init__(self, path: Path):
        self.path = path
        self.data: Dict[str, List[str]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = {
                        str(k): [str(x) for x in v]
                        for k, v in loaded.items()
                        if isinstance(v, list)
                    }
            except (json.JSONDecodeError, OSError):
                self.data = {}

    def _save(self) -> None:
        self.path.write_text(
            json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def list_facts(self, chat_id: int) -> List[str]:
        return list(self.data.get(str(chat_id), []))

    def add_fact(self, chat_id: int, fact: str) -> bool:
        cleaned = " ".join(fact.strip().split())
        if not cleaned:
            return False
        key = str(chat_id)
        facts = self.data.setdefault(key, [])
        if any(existing.lower() == cleaned.lower() for existing in facts):
            return False
        facts.append(cleaned)
        self._save()
        return True

    def remove_fact(self, chat_id: int, index_1based: int) -> Optional[str]:
        key = str(chat_id)
        facts = self.data.get(key, [])
        if 1 <= index_1based <= len(facts):
            removed = facts.pop(index_1based - 1)
            self._save()
            return removed
        return None

    def clear(self, chat_id: int) -> int:
        key = str(chat_id)
        count = len(self.data.get(key, []))
        if count:
            self.data[key] = []
            self._save()
        return count

    def retrieve_relevant(
        self, chat_id: int, query: str, top_k: int = 6
    ) -> List[str]:
        """Return top-k facts with actual keyword overlap (or recent on explicit recall)."""
        facts = self.data.get(str(chat_id), [])
        if not facts:
            return []

        lower = query.lower()
        if any(cue in lower for cue in MEMORY_QUERY_CUES):
            return facts[-top_k:]

        q_words = _keywords(query)
        if not q_words:
            return []

        scored = []
        for idx, fact in enumerate(facts):
            overlap = len(q_words & _keywords(fact))
            if overlap > 0:
                scored.append((overlap, idx, fact))

        # Highest keyword overlap first, ties broken by newest fact
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:top_k]]


INFO_CUES = (
    "i am ", "i'm ", "im ", "my ", "i live", "i work", "i stay", "i have ",
    "i own", "i drive", "i take ", "i prefer", "i usually", "i moved", "i got ",
    "remember", "mera ", "meri ", "mere ", "main ", "mujhe ", "hum ",
    "birthday", "office", "college", "car", "bike", "train", "thane", "mumbai",
)


def looks_like_personal_info(text: str) -> bool:
    """Quick heuristic check so short chatter ('hi', 'lol') skips extraction."""
    lower = text.lower().strip()
    if len(lower.split()) < 4:
        return False
    if lower.endswith("?") and "remember" not in lower:
        return False
    return any(cue in lower for cue in INFO_CUES)


def extract_fact(
    model,
    tokenizer,
    lora_modules: List[LoRALinear],
    sender_name: str,
    message: str,
) -> Optional[str]:
    """Use the base model (LoRA scale=0) to extract one durable fact, or None."""
    extraction_prompt = (
        "<s>[INST] Extract any permanent personal fact, preference, or plan shared "
        f"by {sender_name} in the message below. Write ONE short concise sentence "
        "(under 20 words, third-person starting with 'The sender', never 'I' or 'my'). "
        "If there is no durable personal info to remember, reply with exactly: NONE\n\n"
        f"Message: {message} [/INST]\n"
    )
    with disable_lora(lora_modules):
        raw = generate_reply(
            model,
            tokenizer,
            extraction_prompt,
            temp=0.0,
            max_tokens=35,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.05,
        )

    line = raw.splitlines()[0].strip(" -•\"'")
    if not line or line.upper().startswith("NONE") or len(line.split()) < 3:
        return None
    return line


def build_prompt(
    history: Deque[Tuple[str, str]],
    sender_name: str,
    incoming_text: str,
    facts: str = "",
    remembered_facts: Optional[List[str]] = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Format conversation history, saved memory, and latest message into [INST]."""
    lines: List[str] = []
    for role_name, text in history:
        lines.append(f"{role_name}: {text}")

    if history:
        lines.append(f"{sender_name}: {incoming_text}")
        chat_block = "\n".join(lines)
    else:
        # Single-turn matches the exact format used in data_telegram/train.jsonl
        chat_block = incoming_text

    context_parts: List[str] = []
    if facts.strip():
        context_parts.append(facts.strip())
    if remembered_facts:
        context_parts.extend(remembered_facts)

    system_block = system_prompt
    if context_parts:
        bullet_facts = "\n".join(f"- {f}" for f in context_parts)
        system_block = (
            f"{system_block}\n"
            "Saved facts about the sender (use ONLY if directly relevant to their message; "
            "do NOT bring them up unprompted or claim them as your own):\n"
            f"{bullet_facts}"
        )

    return f"<s>[INST] {system_block}\n\n{chat_block} [/INST]\n"


def generate_reply(
    model,
    tokenizer,
    prompt: str,
    temp: float,
    max_tokens: int = 80,
    top_p: float = 0.9,
    min_p: float = 0.05,
    repetition_penalty: float = 1.1,
) -> str:
    """Generate a single reply using filtered sampling (top_p + min_p) and KV cache."""
    prompt_tokens = tokenizer.encode(prompt)
    y = mx.array(prompt_tokens)
    sampler = make_sampler(temp=temp, top_p=top_p, min_p=min_p)
    logits_processors = make_logits_processors(repetition_penalty=repetition_penalty)

    generated: List[int] = []
    cache = None

    for _ in range(max_tokens):
        logits, cache = model(y[None], cache=cache)
        logits = logits[:, -1, :]

        for processor in logits_processors:
            logits = processor(mx.array(prompt_tokens + generated), logits)

        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        next_token = sampler(logprobs)
        mx.eval(next_token)

        token_id = next_token.item()
        if token_id == tokenizer.eos_token_id:
            break

        generated.append(token_id)
        y = next_token

    reply = tokenizer.decode(generated).strip()
    # Clean up accidental role prefixes if the model emits "Ritul: ..."
    if reply.startswith("Ritul:"):
        reply = reply[len("Ritul:") :].strip()
    return reply or "..."


class TelegramAPI:
    """Minimal wrapper around Telegram's Bot REST API."""

    def __init__(self, token: str):
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.session = requests.Session()

    def get_updates(self, offset: Optional[int] = None, timeout: int = 30) -> list:
        params = {"timeout": timeout, "allowed_updates": ["message"]}
        if offset is not None:
            params["offset"] = offset
        resp = self.session.get(
            f"{self.base_url}/getUpdates", params=params, timeout=timeout + 10
        )
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram API error: {data}")
        return data.get("result", [])

    def send_typing(self, chat_id: int) -> None:
        try:
            self.session.post(
                f"{self.base_url}/sendChatAction",
                json={"chat_id": chat_id, "action": "typing"},
                timeout=5,
            )
        except requests.RequestException:
            pass

    def send_message(
        self, chat_id: int, text: str, reply_to_message_id: Optional[int] = None
    ) -> None:
        payload = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        resp = self.session.post(
            f"{self.base_url}/sendMessage", json=payload, timeout=15
        )
        resp.raise_for_status()


def handle_command(
    text: str,
    chat_id: int,
    msg_id: int,
    api: TelegramAPI,
    short_memory: Deque[Tuple[str, str]],
    lt_memory: LongTermMemory,
) -> bool:
    """Handle slash commands. Returns True if message was a command."""
    if text == "/start":
        api.send_message(
            chat_id,
            (
                "Hey! Bot is online. Text me in English or Hinglish.\n"
                "Commands:\n"
                "/remember <fact> - save a fact to long-term memory\n"
                "/memories - list saved facts\n"
                "/forget <number|all> - remove saved fact(s)\n"
                "/reset - clear short-term chat buffer"
            ),
            reply_to_message_id=msg_id,
        )
        return True

    if text in ("/reset", "/clear"):
        short_memory.clear()
        api.send_message(
            chat_id,
            "Short-term chat memory cleared (saved facts in /memories kept).",
            reply_to_message_id=msg_id,
        )
        return True

    if text.startswith("/remember"):
        fact = text[len("/remember") :].strip()
        if not fact:
            api.send_message(
                chat_id,
                "Usage: /remember I usually take the train to Thane",
                reply_to_message_id=msg_id,
            )
            return True
        added = lt_memory.add_fact(chat_id, fact)
        reply = (
            f"Saved to memory: {fact}"
            if added
            else "Already had that in memory."
        )
        api.send_message(chat_id, reply, reply_to_message_id=msg_id)
        return True

    if text == "/memories":
        facts = lt_memory.list_facts(chat_id)
        if not facts:
            msg_out = "No saved facts yet. Share info naturally or use /remember <fact>."
        else:
            lines = [f"{i}. {f}" for i, f in enumerate(facts, start=1)]
            msg_out = "Saved memories:\n" + "\n".join(lines)
        api.send_message(chat_id, msg_out, reply_to_message_id=msg_id)
        return True

    if text.startswith("/forget"):
        arg = text[len("/forget") :].strip().lower()
        if arg == "all":
            n = lt_memory.clear(chat_id)
            api.send_message(
                chat_id, f"Cleared {n} saved fact(s).", reply_to_message_id=msg_id
            )
            return True
        if arg.isdigit():
            removed = lt_memory.remove_fact(chat_id, int(arg))
            reply = (
                f"Forgot: {removed}"
                if removed
                else "Invalid memory number. Check /memories."
            )
            api.send_message(chat_id, reply, reply_to_message_id=msg_id)
            return True
        api.send_message(
            chat_id,
            "Usage: /forget 1  or  /forget all",
            reply_to_message_id=msg_id,
        )
        return True

    return False


def load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a local .env file if present."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def run_bot(args) -> None:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    token = args.token or os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit(
            "Missing Telegram bot token. Set TELEGRAM_BOT_TOKEN in .env, export it, or pass --token."
        )

    model, tokenizer, lora_modules = load_lora_model(args.model, args.adapter_file)
    system_prompt = load_identity(args.identity_file)
    api = TelegramAPI(token)
    lt_memory = LongTermMemory(Path(args.memory_file))

    # Stores (speaker_name, text) for the last N turns per chat_id
    memories: Dict[int, Deque[Tuple[str, str]]] = defaultdict(
        lambda: deque(maxlen=args.history_turns * 2)
    )

    # Flush old unread updates on startup so we don't spam stale chats
    offset: Optional[int] = None
    if args.skip_old:
        old_updates = api.get_updates(timeout=0)
        if old_updates:
            offset = old_updates[-1]["update_id"] + 1
            print(f"Skipped {len(old_updates)} old update(s).")

    print(
        f"Telegram bot is live and polling! Long-term memory file: {args.memory_file}. Press Ctrl+C to stop."
    )
    while True:
        try:
            updates = api.get_updates(offset=offset, timeout=30)
            for update in updates:
                offset = update["update_id"] + 1
                msg = update.get("message")
                if not msg or not msg.get("text"):
                    continue

                chat_id = msg["chat"]["id"]
                msg_id = msg["message_id"]
                text = msg["text"].strip()
                sender = (msg.get("from") or {}).get("first_name") or "User"

                if handle_command(
                    text, chat_id, msg_id, api, memories[chat_id], lt_memory
                ):
                    continue

                api.send_typing(chat_id)

                # Automatically extract & persist durable info when shared
                if args.auto_memory and looks_like_personal_info(text):
                    extracted = extract_fact(
                        model, tokenizer, lora_modules, sender, text
                    )
                    if extracted and lt_memory.add_fact(chat_id, extracted):
                        print(f"[chat={chat_id}] [memory saved] {extracted}")

                relevant_facts = (
                    lt_memory.retrieve_relevant(chat_id, text, top_k=args.memory_k)
                    if should_retrieve_memory(text)
                    else []
                )
                temp = choose_temperature(text)
                prompt = build_prompt(
                    memories[chat_id],
                    sender,
                    text,
                    facts=args.facts,
                    remembered_facts=relevant_facts,
                    system_prompt=system_prompt,
                )

                t0 = time.perf_counter()
                reply = generate_reply(
                    model,
                    tokenizer,
                    prompt,
                    temp=temp,
                    max_tokens=args.max_tokens,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    repetition_penalty=args.repetition_penalty,
                )
                elapsed = time.perf_counter() - t0

                memories[chat_id].append((sender, text))
                memories[chat_id].append(("Ritul", reply))

                print(
                    f"[chat={chat_id}] {sender}: {text!r}\n"
                    f"  -> [temp={temp:.2f}, facts={len(relevant_facts)}, {elapsed:.2f}s] {reply!r}"
                )
                api.send_message(chat_id, reply, reply_to_message_id=msg_id)

        except KeyboardInterrupt:
            print("\nStopping bot.")
            break
        except Exception as err:
            print(f"[ERROR] {err}")
            time.sleep(3)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MLX LoRA Telegram reply bot.")
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Telegram BotFather token (or set TELEGRAM_BOT_TOKEN env var).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mlx-community/Mistral-7B-Instruct-v0.2-4bit",
        help="Base MLX model path or Hugging Face repo.",
    )
    parser.add_argument(
        "--adapter-file",
        type=str,
        default="telegram_adapters.npz",
        help="LoRA adapter .npz path (pass empty string '' to run base model).",
    )
    parser.add_argument(
        "--identity-file",
        type=str,
        default=str(DEFAULT_IDENTITY_FILE),
        help="Markdown/text file with bot identity & response rules.",
    )
    parser.add_argument(
        "--facts",
        type=str,
        default=DEFAULT_FACTS,
        help="Optional personal context added to the system prompt.",
    )
    parser.add_argument(
        "--memory-file",
        type=str,
        default="bot_memory.json",
        help="JSON file for persistent long-term memory across restarts.",
    )
    parser.add_argument(
        "--memory-k",
        type=int,
        default=6,
        help="Max saved facts injected into each prompt.",
    )
    parser.add_argument(
        "--auto-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically extract and save facts shared in conversation.",
    )
    parser.add_argument(
        "--history-turns",
        type=int,
        default=3,
        help="Number of recent user+bot turns to keep per chat.",
    )
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument(
        "--skip-old",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip unread messages queued before the bot started.",
    )
    return parser


if __name__ == "__main__":
    run_bot(build_parser().parse_args())
