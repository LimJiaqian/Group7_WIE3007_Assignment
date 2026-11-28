import json
import os
from pathlib import Path

import pandas as pd

DATA_IN = Path("data/raw/bnpl_simulated.csv")
OUT = Path("data/processed/sample_text_20.csv")
MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")

GEN_PROMPT = """You are simulating realistic customers of a Buy-Now-Pay-Later (BNPL) app in Malaysia.
For EACH profile below write ONE short message (1-2 sentences, max 35 words) the customer might type at checkout
or to customer support. Make the emotional tone and financial situation reflect the profile: customers with many
earlier late payments, many active plans or a heavy debt burden should sound stressed, hesitant or ask for
flexibility or extensions; stable, low-debt customers should sound calm, confident or even cheerful. Include a mix
of positive, neutral and anxious messages. Vary how messages start (don't begin most with "Hi" or "Hello"). Do NOT
mention the payment method or the exact number of instalments, do NOT state profile numbers, and do NOT say they
will pay late or on time. Every customer has ordered before, so never claim to be a first-time user. You may occasionally mention the BNPL provider
by name (SPayLater, Atome, Grab PayLater) when natural, but most messages should not.
Return ONLY a JSON list: [{{"customer_id": "<id string>", "note": "<text>"}}, ...]

Profiles:
{profiles}"""


def income_band(x):
    return "low" if x < 3000 else "middle" if x < 6000 else "high"


def dti_band(x):
    return "low" if x < 0.15 else "moderate" if x < 0.3 else "very high"


def profile_line(r):
    hist = ("no previous orders" if r.prior_orders == 0
            else f"{int(r.prior_late_payments)} of {int(r.prior_orders)} earlier orders paid late")
    return (f"id={r.customer_id}; age {int(r.age)}; {r.employment_status}; income {income_band(r.monthly_income)}; "
            f"{int(r.active_bnpl_loans)} active BNPL plans; debt burden {dti_band(r.debt_to_income)}; {hist}; "
            f"buying {r.merchant_category} for RM{r.order_value:.0f} over {int(r.num_instalments)} instalments "
            f"via {r.payment_method} on {r.bnpl_provider}")


def call_llm(prompt):
    import anthropic  # pip install anthropic
    msg = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=3000, messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text


def main():
    df = pd.read_csv(DATA_IN).sample(20, random_state=42)
    prompt = GEN_PROMPT.format(profiles="\n".join(profile_line(r) for r in df.itertuples()))
    reply = Path("data/processed/sample_reply.json")
    if os.getenv("ANTHROPIC_API_KEY"):
        out = call_llm(prompt)
    elif reply.exists():
        out = reply.read_text(encoding="utf-8")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        Path("data/processed/sample_prompt.txt").write_text(prompt, encoding="utf-8")
        print("No API key. Prompt saved to data/processed/sample_prompt.txt.\n"
              "Paste it into a chatbot, save the JSON reply as data/processed/sample_reply.json, then rerun.")
        return
    items = json.loads(out[out.find("["): out.rfind("]") + 1])
    notes = pd.DataFrame(items).rename(columns={"note": "customer_note"})
    sample = df[["customer_id"]].merge(notes, on="customer_id", how="left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT, index=False)
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
