# Shop Order Helper - AI Agent (think, act, observe)

A small AI agent for **Bismillah General Store**, a grocery shop that takes orders on WhatsApp.
It reads a customer message, checks stock in a CSV, saves the order, drafts a confirmation reply and
sends it - but **a human must approve every action that changes something**.

The agent loop is written from scratch in Python (no agent framework). The LLM brain is **Groq**.

## How it works

```
customer message
      |
      v
  THINK  -> Groq LLM returns JSON: {"thought", "action", "args"}
  ACT    -> my code runs the chosen Python tool
            (save_order and send_reply wait for HUMAN approval)
  OBSERVE-> the tool result goes back to the LLM
      |
      +--- repeat until action = "finish" or the step limit is reached
```

## Tools (Python functions in `agent.py`)

| Tool | What it does | Human approval |
|---|---|---|
| `check_stock` | Price and stock of one product from `data/stock.csv` | no (read only) |
| `search_faq` | Searches `data/faq.txt` (timings, delivery, payment, returns) | no (read only) |
| `draft_reply` | Saves a WhatsApp reply as a draft in `data/drafts.csv` | no (nothing is sent) |
| `save_order` | Writes `data/orders.csv` and reduces stock | **YES** |
| `send_reply` | Sends a saved draft (simulated, writes `data/outbox.csv`) | **YES** |

## Safety / human control

- **Approval step:** `save_order` and `send_reply` never run unless a human approves (console `y` or Streamlit button).
  If denied, the agent receives the human's note and must adjust (for example redraft a shorter message).
- **Step limit:** `max_steps` (default 10) - the loop can never run forever.
- **Validation in code:** stock, totals and delivery fee are calculated by the tools, not by the LLM.
- **Step log:** every step prints THINK / ACT / OBSERVE and is saved to `logs/run_log.jsonl`.
- **API key:** stored in `.env` only (git-ignored), never in code.

## Run in Google Colab

1. Open the notebook, run all cells from the top.
2. Paste your Groq key when asked (get one at https://console.groq.com/keys). It is saved to `.env`.
3. Run the demo cell (console agent) and/or the Streamlit cell (web app link).

## Run on your computer

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your key inside .env
python agent.py             # console version (needs data/ files)
streamlit run app.py        # web version
```

## Files

```
agent.py            agent loop, tools, Groq client, approval helpers
app.py              Streamlit web app
requirements.txt    dependencies
.env.example        template for the API key (real key goes in .env)
data/
  stock_seed.csv    original stock (reset_data() restores stock.csv from it)
  faq.txt           shop FAQ
  sample_messages.json   test WhatsApp messages
  stock.csv, orders.csv, drafts.csv, outbox.csv   created while running
logs/run_log.jsonl  step log of every run
```

## Sample messages included

1. Normal order  2. Item out of stock  3. FAQ question  4. Missing address  5. Too many units

## Troubleshooting

- `GROQ_API_KEY not found`: check the `.env` file in the same folder as `agent.py`.
- `Groq rejected the API key`: create a new key in the Groq console.
- Rate limit (429): the client waits and retries, then falls back to another model.

##Streamlit Deployment
URL: https://shoporderapperagent-cef39mc67stf9e9ybagdh4.streamlit.app/
