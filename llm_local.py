# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Shared helper for the two Gen AI steps (2b_llm_eda.py and 3_llm_explain.py)
#
#   ask_local_llm()  sends a system + user prompt to a local model on Ollama.
#                    Returns None if Ollama is not running, so each step can
#                    fall back to a note built from the facts without AI.
#   number_check()   lists every number in the AI text that is not in the facts.
# =============================================================================

import json
import re
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"


def ask_local_llm(model, system, user, temperature=0, num_ctx=4096, timeout=900):
    request = urllib.request.Request(
        OLLAMA_URL, headers={"Content-Type": "application/json"},
        data=json.dumps({"model": model, "stream": False, "think": False,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}],
                         "options": {"temperature": temperature, "num_ctx": num_ctx}}).encode())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            text = json.load(answer)["message"]["content"].strip()
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        print(f"Ollama not reachable ({e}). Writing the note from the facts instead.")
        return None
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _numbers(text):
    return {n.replace(",", "").lstrip("+-") for n in re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", text)}


def number_check(note, facts):
    unknown = sorted(_numbers(note) - _numbers(facts), key=float)
    return ("PASS: every number in the note is in the facts." if not unknown
            else "CHECK: these numbers are NOT in the facts: " + ", ".join(unknown))
