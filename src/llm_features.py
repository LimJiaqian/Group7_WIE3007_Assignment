"""Generate the customer_note text column and extract LLM features (Person B).

Runs a small open-source model LOCALLY through Hugging Face (no API key, no cost).

Setup (once):
    pip install transformers torch accelerate pandas

Usage (from the repo root):
    python src/llm_features.py generate --limit 20     # quick test: time it, read the notes
    python src/llm_features.py generate                # all rows (safe to stop and resume)
    python src/llm_features.py extract                 # sentiment, risk category, financial stress
    python src/llm_features.py generate --stub         # plumbing test, no model download

Outputs:
    data/processed/bnpl_notes.csv                  customer_id, customer_note
    data/processed/bnpl_with_text_features.csv     full dataset + customer_note + LLM features
    docs/ai_usage_log.csv                          one row per run, for the AI usage disclosure

Weaker laptop? Use a smaller model:  set LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct

Design notes
------------
* The model sees a short customer profile and a TONE hint. It never sees the late_payment label,
  so the text cannot leak the answer.
* The tone hint is derived from the profile (history of late payments, debt burden, employment,
  income) with 15% random flips, because small models do not reliably infer tone from raw numbers.
* Sentiment comes from a dedicated small sentiment model (continuous score); risk category and
  financial stress come from the instruct LLM, judged from the text only.
"""
import argparse
import datetime as dt
import os
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

SEED = 42
DATA_IN = Path("data/raw/bnpl_simulated.csv")
NOTES_OUT = Path("data/processed/bnpl_notes.csv")
FINAL_OUT = Path("data/processed/bnpl_with_text_features.csv")
AI_LOG = Path("docs/ai_usage_log.csv")

LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
SENT_MODEL = os.getenv("SENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest")
PROVIDERS = ["SPayLater", "Atome", "Grab PayLater"]

SYSTEM = "You write short, realistic customer messages for a Buy-Now-Pay-Later app in Malaysia."

NOTE_PROMPT = """Write ONE short message (1-2 sentences, max 35 words) that this customer might type at checkout or to customer support.

Customer: age {age}, {employment}, buying {item}.
Tone: {tone}.
{provider_rule}

Examples of the style for this tone (write something different, do not copy):
{examples}

Rules:
- The message must be about this purchase or about repaying in instalments, written at checkout or to support.
- Make the tone clear but natural. Casual wording, a few Manglish or small typos are fine.
- Do NOT use emojis. Do NOT end with "Thanks" every time.
- Do NOT mention delivery, shipping, or an order that has already arrived.
- Do NOT mention payment method or number of instalments. Do NOT give any numbers about their finances.
- Do NOT say they will pay late, early, now, or on time. Do NOT say it is their first time.
- Output ONLY the message text, no quotes, no explanation."""

TONE_TEXT = {
    "stressed": "stressed and hesitant about money; may ask for flexibility or an extension",
    "neutral": "neutral and practical, just asking something simple about the purchase",
    "calm": "calm, confident and cheerful",
}

TONE_EXAMPLES = {
    "stressed": [
        "Honestly, my budget is already stretched. Is there any way to get a bit more breathing room on my repayments?",
        "Ugh, groceries again and money has been stretched thin lately. Would it be possible to get a little more time if I need it?",
    ],
    "neutral": [
        "Planning a big trip. Could you give me a clear view of what's due and when before I confirm?",
        "Just picking up a few things for the house, can you explain how the reminders work?",
    ],
    "calm": [
        "Really happy with this one, been eyeing it for weeks. The checkout was super smooth!",
        "Finally redoing the living room! Business has been good, so I'm in a great mood about this purchase.",
    ],
}

RISK_PROMPT = """Classify this Buy-Now-Pay-Later customer message.

Rules:
- risk High: asks for an extension or flexibility, says the budget is tight, stretched or struggling, is worried about money, or cannot afford it.
- risk Low: sounds happy, relaxed or confident, with nothing about money trouble.
- risk Medium: a neutral, practical question with no clear money worry and no clear confidence.
- stress yes: the message shows money pressure, as in High. Otherwise no.

Examples:
Message: "Honestly, my budget is already stretched. Is there any way to get a bit more breathing room?"
risk: High
stress: yes

Message: "Really happy with this one, been eyeing it for weeks. Checkout was smooth!"
risk: Low
stress: no

Message: "Can you explain how the reminders work before I confirm?"
risk: Medium
stress: no

Answer for the message below in exactly the same format (two lines, nothing else).
Message: "{note}"
"""

BAD_NOTE = re.compile(
    r"(pay(ing)? (it |you |this )?(late|early|now|off)|on[- ]time|first[- ]time|\bRM ?\d|instalment|installment"
    r"|deliver|shipping|[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50])", re.I)


# --------------------------------------------------------------------------- profile -> tone
def income_band(x):
    return "low" if x < 3000 else "middle" if x < 6000 else "high"


def dti_band(x):
    return "low" if x < 0.15 else "moderate" if x < 0.3 else "very high"


def pick_tone(r, rng):
    late_share = r.prior_late_payments / max(r.prior_orders, 1)
    pts = ((late_share >= 0.3) + (dti_band(r.debt_to_income) == "very high") + (r.active_bnpl_loans >= 3)
           + (r.employment_status in ("Unemployed", "Student")) + (income_band(r.monthly_income) == "low"))
    level = 2 if pts >= 2 else 1 if pts == 1 else 0          # 2 = stressed, 0 = calm
    if rng.random() < 0.15:                                   # realism: tone does not follow profile perfectly
        level = min(2, max(0, level + rng.choice([-1, 1])))
    return ["calm", "neutral", "stressed"][level]


def build_note_prompt(r, rng):
    mention = rng.random() < 0.2
    provider_rule = (f"You may mention the app name {r.bnpl_provider} once, naturally."
                     if mention and r.bnpl_provider in PROVIDERS else "Do NOT mention any app or provider name.")
    tone = pick_tone(r, rng)
    examples = "\n".join(f"- {e}" for e in TONE_EXAMPLES[tone])
    return NOTE_PROMPT.format(age=int(r.age), employment=r.employment_status, item=r.merchant_category.lower(),
                              tone=TONE_TEXT[tone], provider_rule=provider_rule, examples=examples)


# --------------------------------------------------------------------------- models
class LocalLLM:
    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {name} (first run downloads it, then it is cached) ...")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        # bf16 is very slow on most laptop CPUs, so use float32 on CPU and float16 on an NVIDIA GPU.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device)
        self.model.eval()
        torch.manual_seed(SEED)
        print(f"Model ready on {self.device}")

    def chat_batch(self, prompts, max_new_tokens, temperature=None):
        texts = [self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature else dict(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.eos_token_id, **kw)
        n = enc["input_ids"].shape[1]
        return [self.tok.decode(o[n:], skip_special_tokens=True).strip() for o in out]


class StubLLM:
    """No download. Only for testing the pipeline; the text it makes is NOT real LLM output."""
    def chat_batch(self, prompts, max_new_tokens, temperature=None):
        outs = []
        for p in prompts:
            if p.startswith("Classify this"):
                note = p.rsplit('Message: "', 1)[1].lower()
                stressed = any(w in note for w in ("tight", "stretched", "extension", "worried", "flexib"))
                outs.append("risk: High\nstress: yes" if stressed else "risk: Low\nstress: no")
            elif "stressed" in p:
                outs.append("Money is tight this month, can I get some flexibility on the schedule?")
            elif "cheerful" in p:
                outs.append("Really happy with this one, thanks for the easy checkout!")
            else:
                outs.append("Just a quick purchase, can you confirm how reminders work?")
        return outs


def load_sentiment(stub):
    if stub:
        def fake(texts):
            neg = ("tight", "stretched", "worried", "flexib", "extension")
            return [-0.6 if any(w in t.lower() for w in neg) else 0.5 for t in texts]
        return fake
    from transformers import pipeline
    pipe = pipeline("sentiment-analysis", model=SENT_MODEL, top_k=None, truncation=True)

    def score(texts):
        res = pipe(list(texts), batch_size=32)
        out = []
        for r in res:
            p = {d["label"].lower(): d["score"] for d in r}
            out.append(round(p.get("positive", 0) - p.get("negative", 0), 3))
        return out
    return score


# --------------------------------------------------------------------------- helpers
def log_ai(purpose, model, template, n_rows, tool="Hugging Face transformers (local)"):
    row = pd.DataFrame([{
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "member": "B", "tool": tool,
        "model": model, "purpose": purpose, "prompt_chars": len(template),
        "prompt": template[:2000], "output_preview": f"{n_rows} rows processed"}])
    AI_LOG.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(AI_LOG, mode="a", header=not AI_LOG.exists(), index=False)


def clean_note(text):
    t = text.strip().split("\n")[0].strip().strip('"').strip("'").strip()
    return re.sub(r"\s+", " ", t)


def ok_note(t):
    return 20 <= len(t) <= 300 and not BAD_NOTE.search(t)


# --------------------------------------------------------------------------- stages
def stage_generate(args):
    df = pd.read_csv(DATA_IN)
    done = pd.read_csv(NOTES_OUT) if NOTES_OUT.exists() else pd.DataFrame(columns=["customer_id", "customer_note"])
    todo = df[~df.customer_id.isin(done.customer_id)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(done)} notes already done, {len(todo)} to generate")
    if todo.empty:
        return
    llm = StubLLM() if args.stub else LocalLLM(LLM_MODEL)
    rng = random.Random(SEED + len(done))
    NOTES_OUT.parent.mkdir(parents=True, exist_ok=True)
    first = not NOTES_OUT.exists()
    rows = list(todo.itertuples())
    t0 = time.time()
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        prompts = [build_note_prompt(r, rng) for r in chunk]
        notes = [clean_note(t) for t in llm.chat_batch(prompts, 60, temperature=0.9)]
        for k, (r, p) in enumerate(zip(chunk, prompts)):          # retry bad notes up to 3 times
            tries = 0
            while not ok_note(notes[k]) and tries < 3:
                notes[k] = clean_note(llm.chat_batch([p], 60, temperature=1.0)[0])
                tries += 1
        pd.DataFrame({"customer_id": [r.customer_id for r in chunk], "customer_note": notes}).to_csv(
            NOTES_OUT, mode="a", header=first, index=False)
        first = False
        d = min(i + args.batch, len(rows))
        el = time.time() - t0
        print(f"  {d}/{len(rows)} done | {el/60:.1f} min elapsed | about {el/d*(len(rows)-d)/60:.0f} min left", flush=True)
    log_ai("Generate customer_note text", "stub" if args.stub else LLM_MODEL, NOTE_PROMPT, len(rows),
           tool="stub (testing only)" if args.stub else "Hugging Face transformers (local)")
    print("Saved", NOTES_OUT)


def stage_extract(args):
    df = pd.read_csv(DATA_IN).merge(pd.read_csv(NOTES_OUT), on="customer_id", how="inner")
    if args.limit:
        df = df.head(args.limit)
    print(f"Extracting features for {len(df)} notes")
    llm = StubLLM() if args.stub else LocalLLM(LLM_MODEL)
    sentiment = load_sentiment(args.stub)
    notes = df.customer_note.tolist()
    df["sentiment_score"] = sentiment(notes)
    risk, stress, bad_risk, bad_stress = [], [], 0, 0
    for i in range(0, len(notes), args.batch):
        prompts = [RISK_PROMPT.format(note=n) for n in notes[i:i + args.batch]]
        for out in llm.chat_batch(prompts, 20):
            m_r = re.search(r"risk:\s*(low|medium|high)", out, re.I)
            m_s = re.search(r"stress:\s*(yes|no)", out, re.I)
            bad_risk += not m_r
            bad_stress += not m_s
            r_val = m_r.group(1).capitalize() if m_r else "Medium"
            risk.append(r_val)
            stress.append(int(m_s.group(1).lower() == "yes") if m_s else int(r_val == "High"))
        print(f"  {min(i + args.batch, len(notes))}/{len(notes)} done", flush=True)
    df["risk_category"], df["financial_stress"] = risk, stress
    FINAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FINAL_OUT, index=False)
    print(f"Saved {FINAL_OUT} {df.shape}. Unreadable answers, defaulted: risk {bad_risk}, stress {bad_stress}")
    print(df.risk_category.value_counts().to_dict())
    print(df.groupby("risk_category").late_payment.agg(["mean", "count"]).round(3))
    log_ai("Extract sentiment / risk category / financial stress", "stub" if args.stub else f"{LLM_MODEL} + {SENT_MODEL}",
           RISK_PROMPT, len(df), tool="stub (testing only)" if args.stub else "Hugging Face transformers (local)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "extract"])
    ap.add_argument("--limit", type=int, default=0, help="only process this many rows (testing)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--stub", action="store_true", help="fake model, for testing the pipeline only")
    a = ap.parse_args()
    if not DATA_IN.exists():
        sys.exit(f"{DATA_IN} not found. Run from the repo root after pulling main.")
    stage_generate(a) if a.stage == "generate" else stage_extract(a)
