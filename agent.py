"""
Shop Order Helper Agent
=======================
A small AI agent that handles WhatsApp orders for a grocery shop.

The loop is written from scratch (no agent framework):
    THINK   -> the LLM (Groq) reads the conversation and picks ONE tool as JSON
    ACT     -> our code runs that Python function (after human approval if risky)
    OBSERVE -> the result is sent back to the LLM, and the loop repeats
until the LLM says "finish" or the step limit is reached.
"""
from __future__ import annotations

import csv
import difflib
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")  # API key lives in .env, never in code


def _load_key_from_streamlit_secrets() -> None:
    """On Streamlit Cloud there is no .env file: read GROQ_API_KEY from Settings > Secrets."""
    if os.getenv("GROQ_API_KEY"):
        return
    try:
        import streamlit as st
        key = st.secrets["GROQ_API_KEY"]
        if key:
            os.environ["GROQ_API_KEY"] = str(key)
    except Exception:
        pass


_load_key_from_streamlit_secrets()

DATA = BASE / "data"
LOGS = BASE / "logs"
STOCK_CSV = DATA / "stock.csv"
STOCK_SEED = DATA / "stock_seed.csv"
FAQ_TXT = DATA / "faq.txt"
ORDERS_CSV = DATA / "orders.csv"
DRAFTS_CSV = DATA / "drafts.csv"
OUTBOX_CSV = DATA / "outbox.csv"
SAMPLES_JSON = DATA / "sample_messages.json"
RUN_LOG = LOGS / "run_log.jsonl"

SHOP_NAME = "Bismillah General Store"
FREE_DELIVERY_OVER = 2000
DELIVERY_FEE = 150

STOCK_FIELDS = ["item", "price", "stock", "unit"]
ORDER_FIELDS = ["order_id", "timestamp", "customer", "phone", "address",
                "items", "subtotal", "delivery_fee", "total", "status"]
DRAFT_FIELDS = ["draft_id", "timestamp", "customer", "message"]
OUTBOX_FIELDS = ["sent_at", "draft_id", "customer", "message", "channel"]


# --------------------------------------------------------------------------
# Built-in copy of the data files, so the app still works if the data/ folder
# was not uploaded to GitHub. Existing files are never overwritten.
# --------------------------------------------------------------------------
_SEED_STOCK = """item,price,stock,unit
Basmati Rice 5kg,1450,20,bag
Cooking Oil 1L,520,35,bottle
Sugar 1kg,160,50,pack
Tea Packet 190g,410,25,pack
Fresh Milk 1L,290,40,carton
Eggs Dozen,380,15,dozen
Wheat Flour 10kg,1250,12,bag
Masoor Daal 1kg,340,18,pack
Surf Excel 1kg,560,0,pack
Biscuits Family Pack,120,60,pack
"""

_FAQ = """Delivery timings: We deliver every day from 10 AM to 9 PM. Orders placed before 6 PM are delivered the same day.
Delivery charges: Delivery is free for orders of Rs 2000 or more. Below that a flat Rs 150 delivery fee applies.
Delivery area: We deliver within Rawalpindi and Islamabad (Satellite Town, Bahria Town, Chaklala, Saddar, F-6 to G-11).
Payment methods: Cash on delivery is available. JazzCash and Easypaisa are accepted too, the owner shares account details after the order is confirmed.
Shop timings: The shop is open 9 AM to 10 PM, Monday to Sunday. On Friday we close 1 PM to 2:30 PM for prayer.
Returns and refunds: Unopened items can be returned within 24 hours. Fresh items such as milk and eggs are only replaced if damaged.
Minimum order: There is no minimum order, but orders below Rs 2000 pay the delivery fee.
Contact: For complaints or large orders call the owner on 0300-0000000.
"""

_SAMPLES = [
    {"title": "1. Normal order", "message": "Assalamualaikum, I am Ahmed Raza. Please send 2 Basmati Rice 5kg, 1 Cooking Oil 1L and 3 Sugar 1kg. Address: House 12, Street 4, Satellite Town, Rawalpindi. Cash on delivery. Phone 0300-1234567."},
    {"title": "2. Item out of stock", "message": "Hi, this is Sara. I want 1 Surf Excel 1kg, 2 Fresh Milk 1L and 1 dozen eggs. Deliver to Flat 5, Block B, Bahria Town Phase 4. Thanks"},
    {"title": "3. FAQ question", "message": "Salam, what are your delivery timings and do you charge for delivery? Also do you accept JazzCash?"},
    {"title": "4. Missing address", "message": "I need 2 packets of tea and 1 atta bag. - Bilal"},
    {"title": "5. Too many units", "message": "Hello, Usman here. I need 30 Eggs Dozen. Address: House 8, Street 2, Chaklala Scheme 3, Rawalpindi."},
]


def ensure_data() -> None:
    """Create any missing data file from the built-in copy (never overwrites)."""
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        LOGS.mkdir(parents=True, exist_ok=True)
        if not STOCK_SEED.exists():
            STOCK_SEED.write_text(_SEED_STOCK, encoding="utf-8")
        if not FAQ_TXT.exists():
            FAQ_TXT.write_text(_FAQ, encoding="utf-8")
        if not SAMPLES_JSON.exists():
            SAMPLES_JSON.write_text(json.dumps(_SAMPLES, indent=2), encoding="utf-8")
    except Exception:
        pass


ensure_data()


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_csv(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows, fields) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _append_csv(path, fields, row) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = (not path.exists()) or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def _to_int(value, default=0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _money(x):
    x = float(x)
    return int(x) if x == int(x) else round(x, 2)


def _tokens(text) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()


def _find_item(query, rows):
    """Fuzzy-match a customer's product wording to a stock row."""
    q = " ".join(_tokens(query))
    if not q:
        return None
    qt = set(q.split())
    best, best_score = None, 0.0
    for r in rows:
        name = " ".join(_tokens(r["item"]))
        nt = set(name.split())
        score = difflib.SequenceMatcher(None, q, name).ratio()
        if q == name:
            score = 2.0
        elif qt <= nt:
            score += 0.6
        elif q in name or name in q:
            score += 0.4
        if score > best_score:
            best, best_score = r, score
    return best if best_score >= 0.55 else None


def reset_data() -> None:
    """Restore stock from the seed file and empty orders / drafts / outbox."""
    DATA.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    ensure_data()
    shutil.copy(STOCK_SEED, STOCK_CSV)
    _write_csv(ORDERS_CSV, [], ORDER_FIELDS)
    _write_csv(DRAFTS_CSV, [], DRAFT_FIELDS)
    _write_csv(OUTBOX_CSV, [], OUTBOX_FIELDS)


def load_samples() -> list[dict]:
    ensure_data()
    try:
        with open(SAMPLES_JSON, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return _SAMPLES


def read_table(path):
    import pandas as pd
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


# --------------------------------------------------------------------------
# TOOLS (plain Python functions written by me)
# --------------------------------------------------------------------------
def check_stock(item: str, qty: int = 1) -> dict:
    """Look up one product in stock.csv: price, units left, and whether qty is available."""
    rows = _read_csv(STOCK_CSV)
    row = _find_item(item, rows)
    if row is None:
        return {"found": False,
                "message": f"No product matching '{item}'.",
                "available_products": [r["item"] for r in rows]}
    qty = _to_int(qty, 1)
    available = _to_int(row["stock"])
    price = float(row["price"])
    return {"found": True, "item": row["item"], "price_per_unit": _money(price),
            "requested_qty": qty, "units_in_stock": available,
            "enough_stock": available >= qty, "line_total": _money(price * qty)}


_STOP = {"the", "a", "an", "do", "you", "your", "i", "we", "is", "are", "what", "how", "can",
         "to", "of", "for", "and", "or", "in", "on", "at", "it", "my", "me", "have", "does",
         "any", "also", "please", "hi", "hello", "salam", "there", "will", "if", "be", "with"}


def _stems(text) -> set[str]:
    return {w[:5] for w in _tokens(text) if w not in _STOP and len(w) > 1}


def search_faq(question: str) -> dict:
    """Search data/faq.txt (shop timings, delivery, payment, returns) for the best matches."""
    if not FAQ_TXT.exists():
        return {"matches": [], "message": "FAQ file missing."}
    q = _stems(question)
    scored = []
    for line in FAQ_TXT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        score = len(q & _stems(line))
        if score > 0:
            scored.append((score, line.strip()))
    scored.sort(key=lambda s: -s[0])
    if not scored:
        return {"matches": [], "message": "No FAQ match. Tell the customer the owner will reply personally."}
    return {"matches": [line for _, line in scored[:3]]}


def save_order(customer_name: str, address: str, items: list, phone: str = "") -> dict:
    """Save a confirmed order to orders.csv and reduce stock. items = [{"item": "...", "qty": 2}]."""
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except Exception:
            return {"saved": False, "error": 'items must be a list like [{"item": "Sugar 1kg", "qty": 2}]'}
    if not isinstance(items, list) or not items:
        return {"saved": False, "error": "items must be a non-empty list of {item, qty}"}
    customer_name, address = str(customer_name or "").strip(), str(address or "").strip()
    if not customer_name or not address:
        return {"saved": False, "error": "customer_name and address are both required"}

    rows = _read_csv(STOCK_CSV)
    want: dict[str, int] = {}
    problems = []
    for it in items:
        if not isinstance(it, dict):
            problems.append(f"bad item entry: {it!r}")
            continue
        row = _find_item(it.get("item", ""), rows)
        qty = _to_int(it.get("qty"), 0)
        if row is None:
            problems.append(f"'{it.get('item')}' not found in stock list")
        elif qty < 1:
            problems.append(f"'{it.get('item')}' has invalid qty")
        else:
            want[row["item"]] = want.get(row["item"], 0) + qty
    for name, qty in want.items():
        row = next(r for r in rows if r["item"] == name)
        if _to_int(row["stock"]) < qty:
            problems.append(f"{name}: only {row['stock']} left, requested {qty}")
    if problems:
        return {"saved": False, "error": "; ".join(problems)}

    lines, subtotal = [], 0.0
    for name, qty in want.items():
        row = next(r for r in rows if r["item"] == name)
        line_total = float(row["price"]) * qty
        subtotal += line_total
        lines.append({"item": name, "qty": qty, "line_total": _money(line_total)})
        row["stock"] = str(_to_int(row["stock"]) - qty)
    fee = 0 if subtotal >= FREE_DELIVERY_OVER else DELIVERY_FEE
    total = subtotal + fee
    order_id = f"ORD-{len(_read_csv(ORDERS_CSV)) + 1:03d}"

    _write_csv(STOCK_CSV, rows, STOCK_FIELDS)
    _append_csv(ORDERS_CSV, ORDER_FIELDS, {
        "order_id": order_id, "timestamp": _now(), "customer": customer_name,
        "phone": str(phone or ""), "address": address,
        "items": "; ".join(f"{l['qty']} x {l['item']}" for l in lines),
        "subtotal": _money(subtotal), "delivery_fee": fee, "total": _money(total),
        "status": "confirmed (cash on delivery)"})
    return {"saved": True, "order_id": order_id, "items": lines, "subtotal": _money(subtotal),
            "delivery_fee": fee, "total": _money(total), "status": "confirmed (cash on delivery)"}


def draft_reply(customer_name: str, message: str) -> dict:
    """Save a WhatsApp reply as a DRAFT (nothing is sent). Returns a draft_id."""
    message = str(message or "").strip()
    if not message:
        return {"saved": False, "error": "message is empty"}
    draft_id = f"DR-{len(_read_csv(DRAFTS_CSV)) + 1:03d}"
    _append_csv(DRAFTS_CSV, DRAFT_FIELDS, {"draft_id": draft_id, "timestamp": _now(),
                                           "customer": str(customer_name or "Customer"),
                                           "message": message})
    return {"saved": True, "draft_id": draft_id, "message": message}


def send_reply(draft_id: str) -> dict:
    """Send a saved draft to the customer on WhatsApp (simulated: writes to outbox.csv)."""
    draft = next((d for d in _read_csv(DRAFTS_CSV) if d["draft_id"] == str(draft_id)), None)
    if draft is None:
        ids = [d["draft_id"] for d in _read_csv(DRAFTS_CSV)]
        return {"sent": False, "error": f"draft '{draft_id}' not found. Existing drafts: {ids}"}
    if any(o["draft_id"] == draft["draft_id"] for o in _read_csv(OUTBOX_CSV)):
        return {"sent": False, "error": "this draft was already sent"}
    _append_csv(OUTBOX_CSV, OUTBOX_FIELDS, {"sent_at": _now(), "draft_id": draft["draft_id"],
                                            "customer": draft["customer"],
                                            "message": draft["message"],
                                            "channel": "WhatsApp (simulated)"})
    return {"sent": True, "to": draft["customer"], "channel": "WhatsApp (simulated)"}


# name -> function, how to call it, whether a human must approve it first
TOOLS = {
    "check_stock": {"fn": check_stock, "risky": False,
                    "sig": '{"item": "product name", "qty": 1}',
                    "desc": "Price and stock of ONE product, and whether the quantity is available."},
    "search_faq": {"fn": search_faq, "risky": False,
                   "sig": '{"question": "customer question"}',
                   "desc": "Search the shop FAQ (timings, delivery, payment, returns)."},
    "save_order": {"fn": save_order, "risky": True,
                   "sig": '{"customer_name": "...", "address": "...", "items": [{"item": "...", "qty": 1}], "phone": "optional"}',
                   "desc": "Save the order and reduce stock. Totals and delivery fee are calculated by the tool."},
    "draft_reply": {"fn": draft_reply, "risky": False,
                    "sig": '{"customer_name": "...", "message": "reply text"}',
                    "desc": "Save a WhatsApp reply as a draft. Nothing is sent yet."},
    "send_reply": {"fn": send_reply, "risky": True,
                   "sig": '{"draft_id": "DR-001"}',
                   "desc": "Send a saved draft to the customer on WhatsApp."},
}


def needs_approval(decision: dict) -> bool:
    return (not decision.get("error")) and decision.get("action") in TOOLS \
        and TOOLS[decision["action"]]["risky"]


def describe_action(name: str, args) -> str:
    """Human-readable preview of a risky action, shown at the approval step."""
    args = args if isinstance(args, dict) else {}
    if name == "save_order":
        items = args.get("items")
        if isinstance(items, list):
            shown = "\n".join(f"   - {i.get('qty')} x {i.get('item')}" if isinstance(i, dict) else f"   - {i}"
                              for i in items)
        else:
            shown = f"   {items}"
        return (f"SAVE ORDER  (writes orders.csv and reduces stock)\n"
                f"Customer: {args.get('customer_name')}\nPhone: {args.get('phone', '')}\n"
                f"Address : {args.get('address')}\nItems:\n{shown}")
    if name == "send_reply":
        draft = next((d for d in _read_csv(DRAFTS_CSV) if d["draft_id"] == str(args.get("draft_id"))), None)
        if draft is None:
            return f"SEND REPLY  (draft {args.get('draft_id')} not found)"
        return f"SEND WhatsApp reply to {draft['customer']}:\n----\n{draft['message']}\n----"
    return f"{name}({json.dumps(args, ensure_ascii=False)})"


# --------------------------------------------------------------------------
# LLM brain (Groq)
# --------------------------------------------------------------------------
class GroqLLM:
    DEFAULT_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]

    def __init__(self, api_key: str | None = None, model: str | None = None):
        from groq import Groq
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not found. Put it in the .env file: GROQ_API_KEY=your_key")
        self.client = Groq(api_key=key)
        first = model or os.getenv("GROQ_MODEL")
        self.models = ([first] if first else []) + [m for m in self.DEFAULT_MODELS if m != first]
        self.last_model = None

    def chat(self, messages: list[dict]) -> str:
        """Ask Groq. Tries JSON mode first, then plain mode (parse_decision handles the text)."""
        errors = []
        for model in self.models:
            for use_json in (True, False):
                for attempt in range(3):
                    try:
                        kwargs = dict(model=model, messages=messages, temperature=0, max_tokens=1500)
                        if use_json:
                            kwargs["response_format"] = {"type": "json_object"}
                        r = self.client.chat.completions.create(**kwargs)
                        text = r.choices[0].message.content or ""
                        if not text.strip():
                            errors.append(f"{model} (json_mode={use_json}): empty reply")
                            break
                        self.last_model = model
                        return text
                    except Exception as e:  # network / rate limit / model problems
                        msg = str(e).lower()
                        if "401" in msg or "invalid api key" in msg:
                            raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY.") from e
                        if "429" in msg or "rate limit" in msg:
                            time.sleep(4 * (attempt + 1))
                            continue
                        errors.append(f"{model} (json_mode={use_json}): {str(e)[:160]}")
                        break
        raise RuntimeError("Groq call failed on all models. " + " | ".join(errors[-4:]))


# --------------------------------------------------------------------------
# Prompt + parsing
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an AI agent working for {shop}, a small grocery shop that takes orders on WhatsApp.
Your job: read ONE customer message and handle it using tools.

You work in a loop. Each turn you THINK, then ACT by choosing exactly ONE tool. The system runs it and
gives you an OBSERVATION. Then you continue, until the job is done.

Reply with ONE JSON object and nothing else (valid JSON):
{"thought": "short reasoning", "action": "<tool name or finish>", "args": { ... }}
When everything is done: {"thought": "...", "action": "finish", "args": {"summary": "what you did, in 1-3 sentences"}}

TOOLS:
{tools}

RULES:
1. Never guess prices, stock or shop policy. Use the tools. Delivery fee and totals are calculated by save_order.
2. Order message: call check_stock for EVERY product. Order only the products that are available (enough_stock true).
   If a product is missing or short, leave it out and tell the customer clearly (suggest what is available).
3. If name or delivery address is missing, do NOT save an order. Draft a reply asking for the missing details.
4. Then: save_order (only if at least one product is available) -> draft_reply -> send_reply -> finish.
5. Question only (timings, delivery, payment...): search_faq -> draft_reply -> send_reply -> finish.
6. save_order and send_reply need HUMAN APPROVAL. If a human denies, the action did NOT happen. Read the human's
   note, do not repeat the same action unchanged: fix it (for example redraft the message) or finish and explain.
7. The confirmation reply must include: order id, items with quantities, delivery fee, total, and say payment is cash on delivery.
8. Be polite and short. Reply to the customer in the same language style they used (English or Roman Urdu).
9. One tool per turn. Use the draft_id exactly as returned by draft_reply. Finish as soon as the job is done.
"""


def build_system_prompt() -> str:
    lines = []
    for name, spec in TOOLS.items():
        tag = "  [NEEDS HUMAN APPROVAL]" if spec["risky"] else ""
        lines.append(f"- {name}  args: {spec['sig']}{tag}\n    {spec['desc']}")
    return (SYSTEM_PROMPT.replace("{shop}", SHOP_NAME).replace("{tools}", "\n".join(lines)))


def parse_decision(raw: str) -> dict:
    """Turn the LLM's text into {thought, action, args, error}. Never raises."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return {"thought": "", "action": None, "args": {},
                "error": 'Your reply was not a valid JSON object. Reply with ONLY: {"thought": "...", "action": "...", "args": {...}}'}
    action, args, thought = obj.get("action"), obj.get("args"), str(obj.get("thought", ""))
    if args is None:
        args = {}
    error = None
    if action != "finish" and action not in TOOLS:
        error = f"Unknown action {action!r}. Valid actions: {list(TOOLS) + ['finish']}"
    elif not isinstance(args, dict):
        error, args = "args must be a JSON object", {}
    return {"thought": thought, "action": action, "args": args, "error": error}


# --------------------------------------------------------------------------
# The agent loop: THINK -> ACT -> OBSERVE
# --------------------------------------------------------------------------
class ShopAgent:
    def __init__(self, llm=None, max_steps: int = 10, log=print, log_file: bool = True):
        self.llm = llm or GroqLLM()
        self.max_steps = max_steps          # hard step limit: the agent can never run forever
        self.log = log
        self.log_file = log_file
        self.messages: list[dict] = []
        self.trace: list[dict] = []
        self.step = 0
        self.done = False
        self.final: str | None = None

    # ---- setup -----------------------------------------------------------
    def start(self, customer_message: str) -> None:
        self.messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": "CUSTOMER MESSAGE (WhatsApp):\n" + customer_message.strip()},
        ]
        self.trace, self.step, self.done, self.final = [], 0, False, None
        self.log("=" * 70)
        self.log(f"NEW RUN  | step limit = {self.max_steps}")
        self.log("CUSTOMER: " + customer_message.strip())
        self.log("=" * 70)
        self._save({"event": "start", "customer_message": customer_message})

    # ---- THINK -----------------------------------------------------------
    def think(self):
        """Ask the LLM for the next decision. Returns None when the step limit is hit."""
        if self.step >= self.max_steps:
            self.done = True
            self.final = (f"STOPPED: step limit ({self.max_steps}) reached before the task finished. "
                          "A human should review this order.")
            self.log("\n!! " + self.final)
            self._save({"event": "step_limit"})
            return None
        self.step += 1
        raw = self.llm.chat(self.messages)
        decision = parse_decision(raw)
        self.messages.append({"role": "assistant", "content": raw})
        self.log(f"\n---- STEP {self.step}/{self.max_steps} ----")
        self.log(f"THINK  : {decision['thought']}")
        self.log(f"ACT    : {decision['action']}({json.dumps(decision['args'], ensure_ascii=False)})")
        return decision

    # ---- ACT + OBSERVE ---------------------------------------------------
    def act(self, decision: dict, approved: bool = False, note: str = "") -> dict:
        """Run the chosen tool. Risky tools only run when approved=True."""
        name, args = decision["action"], decision["args"]
        approval, obs = None, None
        if decision.get("error"):
            obs = {"error": decision["error"]}
        elif name == "finish":
            self.done = True
            self.final = str(args.get("summary") or "Done.")
            obs = {"finished": True}
        else:
            spec = TOOLS[name]
            if spec["risky"]:
                if approved:
                    approval = "approved"
                else:
                    approval = "denied"
                    obs = {"denied_by_human": True,
                           "message": "The human DENIED this action. It was NOT executed."
                                      + (f" Human note: {note}" if note else "")}
            if obs is None:
                try:
                    obs = spec["fn"](**args)
                except TypeError as e:
                    obs = {"error": f"Bad arguments for {name}: {e}. Expected args: {spec['sig']}"}
                except Exception as e:
                    obs = {"error": f"{type(e).__name__}: {e}"}
        if approval:
            self.log(f"HUMAN  : {approval}" + (f" (note: {note})" if note and approval == 'denied' else ""))
        obs_text = json.dumps(obs, ensure_ascii=False, default=str)
        shown = obs_text if len(obs_text) < 1200 else obs_text[:1200] + " ...[truncated]"
        self.log(f"OBSERVE: {shown}")
        entry = {"step": self.step, "thought": decision["thought"], "action": name,
                 "args": args, "approval": approval, "observation": obs}
        self.trace.append(entry)
        self._save({"event": "step", **entry})
        if self.done:
            self.log("\nFINAL  : " + str(self.final))
            self._save({"event": "final", "summary": self.final})
        else:
            self.messages.append({"role": "user", "content": "OBSERVATION: " + obs_text})
        return entry

    # ---- full loop for the console / notebook ------------------------------
    def run(self, customer_message: str, approve_fn=None) -> str:
        approve_fn = approve_fn or cli_approve
        self.start(customer_message)
        try:
            while not self.done:
                decision = self.think()
                if decision is None:
                    break
                approved, note = False, ""
                if needs_approval(decision):
                    approved, note = approve_fn(decision["action"], decision["args"],
                                                describe_action(decision["action"], decision["args"]))
                self.act(decision, approved, note)
        except Exception as e:
            self.done = True
            self.final = f"STOPPED: {e}"
            self.log("\n!! " + self.final)
        return self.final

    def _save(self, record: dict) -> None:
        if not self.log_file:
            return
        try:
            LOGS.mkdir(parents=True, exist_ok=True)
            with open(RUN_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": _now(), **record}, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass


# --------------------------------------------------------------------------
# Human approval helpers
# --------------------------------------------------------------------------
def cli_approve(name: str, args: dict, preview: str):
    """Console approval. Returns (approved: bool, note: str)."""
    print("\n" + "=" * 62)
    print("HUMAN APPROVAL NEEDED")
    print(preview)
    print("=" * 62)
    ans = input("Type 'y' to approve, or type a reason to deny (Enter = deny): ").strip()
    if ans.lower() in ("y", "yes"):
        return True, ""
    return False, ("" if ans.lower() in ("", "n", "no") else ans)


def auto_approve(name: str, args: dict, preview: str):
    """Only for automated tests."""
    return True, ""


if __name__ == "__main__":
    reset_data()
    msg = input("Customer message: ") if os.isatty(0) else load_samples()[0]["message"]
    ShopAgent().run(msg)
