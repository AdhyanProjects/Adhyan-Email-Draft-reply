"""
Email Reply Draft Assistant
Paste an email, pick an intent (Accept / Reject / Ask for Clarification / Follow-up),
get a drafted reply — powered by Groq's free API (Llama 3.3 70B).

Setup:
    pip install -r requirements.txt
    cp .env.example .env   # then put your free key from https://console.groq.com inside
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import json
import re
from flask import Flask, request, jsonify, send_from_directory
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL = "llama-3.3-70b-versatile"
_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your free "
                "key from https://console.groq.com"
            )
        _client = Groq(api_key=api_key)
    return _client

INTENT_LABELS = {
    "accept": "ACCEPT",
    "reject": "DECLINE",
    "clarify": "CLARIFY",
    "followup": "FOLLOW-UP",
}

INTENT_INSTRUCTIONS = {
    "accept": "Write a warm, professional reply that ACCEPTS the request/proposal/invitation in the email.",
    "reject": "Write a polite, professional reply that DECLINES the request/proposal/invitation in the email, with a brief courteous reason.",
    "clarify": "Write a reply that ASKS FOR CLARIFICATION on unclear points in the email, listing specific questions.",
    "followup": "Write a brief, professional FOLLOW-UP reply, checking on status/progress and gently requesting an update.",
}


@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(force=True)
    email_text = (data.get("email_text") or "").strip()
    intent = data.get("intent", "accept")
    extra_notes = (data.get("notes") or "").strip()

    if not email_text:
        return jsonify({"error": "Paste the email you're replying to first."}), 400

    instruction = INTENT_INSTRUCTIONS.get(intent, INTENT_INSTRUCTIONS["accept"])

    prompt = f"""You are an assistant that drafts professional email replies and briefly explains the drafting choices.

Original email:
\"\"\"
{email_text}
\"\"\"

Task: {instruction}
{f"Additional notes from the user to incorporate: {extra_notes}" if extra_notes else ""}

Rules for the reply:
- Keep it concise and natural, like a real person wrote it.
- Match a professional but friendly tone.
- Do not invent specific facts, dates, or names not present in the original email or notes.

Respond with ONLY valid JSON, no markdown fences, in exactly this shape:
{{
  "reply": "the full reply email, no subject line",
  "tone": "one or two words describing the tone used, e.g. 'Warm, direct'",
  "rationale": "one short sentence on why this draft fits the situation",
  "watch_for": "one short sentence flagging anything the user should double-check or personalize before sending (a placeholder, an assumption, a missing detail) — or 'Nothing flagged' if there is nothing"
}}"""

    try:
        client = get_client()
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
            max_tokens=600,
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content.strip()
        parsed = json.loads(raw)

        reply = parsed.get("reply", "").strip()
        word_count = len(re.findall(r"\b\w+\b", reply))

        return jsonify({
            "reply": reply,
            "tone": parsed.get("tone", "—"),
            "rationale": parsed.get("rationale", "—"),
            "watch_for": parsed.get("watch_for", "Nothing flagged"),
            "word_count": word_count,
            "intent_label": INTENT_LABELS.get(intent, intent.upper()),
        })
    except json.JSONDecodeError:
        return jsonify({"error": "The model returned a response that couldn't be parsed. Try again."}), 500
    except Exception as e:
        return jsonify({"error": f"Generation failed: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
