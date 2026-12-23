import requests
import time

URL = "http://localhost:1234/v1/chat/completions"

MODELS = [
    "qwen/qwen3.5-9b"
]

prompt = """
A fictional patient has:
- Penicillin allergy (rash)
- Metformin 500 mg twice daily
- HbA1c: 8.1%

Extract the information and return valid JSON.
Do not invent missing medical information.
Return ONLY the JSON. No explanations.
"""

for model in MODELS:
    start = time.time()

    try:
        response = requests.post(URL, json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": 2000
        }, timeout=300)

        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]

        print("\n" + "=" * 60)
        print("MODEL:", model)
        print("TIME:", round(time.time() - start, 2), "seconds")
        print("FINISH REASON:", choice.get("finish_reason"))

        result = message.get("content", "")

        if result.strip():
            print("\nMODEL OUTPUT:\n", result)
        else:
            print("\nCONTENT IS EMPTY")
            print("REASONING OUTPUT:\n", message.get("reasoning_content", "No reasoning returned"))

    except Exception as e:
        print(f"\n{model} FAILED")

        if getattr(e, "response", None) is not None:
            print("STATUS:", e.response.status_code)
            print("DETAIL:", e.response.text)
        else:
            print("ERROR:", str(e))