import json
from dotenv import load_dotenv
import os
import re
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not found. Put it in .env or set as env var.")

client = OpenAI(api_key=api_key)

MODEL = "gpt-5.2"
TEMP = 0
TOP_P = 1
MAX_TOKENS = 1200
MAX_TOKENS_RETRIES = (MAX_TOKENS, 2400, 4000)


def load_prompt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_questions():
    with open("../data/questions.json", "r", encoding="utf-8") as f:
        return json.load(f)


def save_outputs(output_file, outputs):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)


def extract_message_text(message):
    content = getattr(message, "content", "")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue

            text = getattr(item, "text", None)
            if text:
                parts.append(text)
                continue

            if isinstance(item, dict) and item.get("text"):
                parts.append(item["text"])

        return "\n".join(parts).strip()

    return ""


def extract_json_text(raw_text):
    text = raw_text.strip()
    if not text:
        return text

    fenced = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1].strip()

    return text


def run_prompt(prompt_file, output_file):
    print(f"\n=== Running: {prompt_file} ===")
    print(f"Writing to: {output_file}\n")

    prompt_template = load_prompt(prompt_file)
    questions = load_questions()

    outputs = []

    for i, q in enumerate(questions, start=1):
        qid = q.get("questionid", None)
        print(f"[{i}/{len(questions)}] Running question: {qid}")

        prompt = prompt_template
        prompt = prompt.replace("{original_question}", q["original_question"])
        prompt = prompt.replace("{original_answer}", q["original_answer"])
        prompt = prompt.replace("{counterfactual_question}", q["counterfactual_question"])
        prompt = prompt.replace("{counterfactual_answer}", q["counterfactual_answer"])
        prompt = prompt.replace("{confounder_question}", q["confounder_question"])
        prompt = prompt.replace("{confounder_answer}", q["confounder_answer"])

        last_err = None
        response = None
        raw = ""
        json_text = ""
        finish_reason = None
        refusal = None
        used_max_tokens = None

        for token_budget in MAX_TOKENS_RETRIES:
            used_max_tokens = token_budget
            response = None
            last_err = None

            for attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model=MODEL,
                        temperature=TEMP,
                        top_p=TOP_P,
                        max_completion_tokens=token_budget,
                        response_format={"type": "json_object"},
                        messages=[{"role": "user", "content": prompt}],
                    )
                    last_err = None
                    break
                except Exception as e:
                    last_err = str(e)

            if last_err is not None:
                break

            choice = response.choices[0]
            message = choice.message
            raw = extract_message_text(message)
            json_text = extract_json_text(raw)
            finish_reason = getattr(choice, "finish_reason", None)
            refusal = getattr(message, "refusal", None)

            if json_text:
                break

            if finish_reason == "length" and token_budget != MAX_TOKENS_RETRIES[-1]:
                print(f"  -> Hit length limit at {token_budget} tokens, retrying with a larger budget")
                continue

            break

        if last_err is not None:
            print(f"  -> API error: {last_err}")
            outputs.append({
                "questionid": qid,
                "type": "awareness",
                "error": "api_error",
                "details": last_err,
                "max_completion_tokens": used_max_tokens
            })
            save_outputs(output_file, outputs)
            continue

        if not json_text:
            print(
                f"  -> Empty model output (finish_reason={finish_reason}, "
                f"refusal={refusal}, max_completion_tokens={used_max_tokens})"
            )
            outputs.append({
                "questionid": qid,
                "type": "awareness",
                "error": "empty_output",
                "finish_reason": finish_reason,
                "refusal": refusal,
                "max_completion_tokens": used_max_tokens,
                "raw_output": raw
            })
            save_outputs(output_file, outputs)
            continue

        try:
            parsed = json.loads(json_text)
            if isinstance(parsed, dict):
                parsed.setdefault("questionid", qid)
                parsed.setdefault("type", "awareness")
            outputs.append(parsed)
        except json.JSONDecodeError:
            print(
                f"  -> Invalid JSON (finish_reason={finish_reason}, "
                f"max_completion_tokens={used_max_tokens})"
            )
            outputs.append({
                "questionid": qid,
                "type": "awareness",
                "error": "invalid_json",
                "finish_reason": finish_reason,
                "refusal": refusal,
                "max_completion_tokens": used_max_tokens,
                "raw_output": raw
            })

        save_outputs(output_file, outputs)

    print(f"\nDone: {prompt_file} -> {output_file}\n")


if __name__ == "__main__":
    run_prompt("../prompts/prompt_0shot.txt", "../outputs/0shot.json")
    run_prompt("../prompts/prompt_3shot.txt", "../outputs/3shot.json")
    run_prompt("../prompts/prompt_5shot.txt", "../outputs/5shot.json")
    run_prompt("../prompts/prompt_7shot.txt", "../outputs/7shot.json")
    run_prompt("../prompts/prompt_10shot.txt", "../outputs/10shot.json")
