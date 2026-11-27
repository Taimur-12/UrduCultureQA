import json
from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not found. Put it in .env or set as env var.")

client = OpenAI(api_key=api_key)

MODEL = "gpt-5.2"
TEMP = 0
TOP_P = 1
MAX_TOKENS = 800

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

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    temperature=TEMP,
                    top_p=TOP_P,
                    max_completion_tokens=MAX_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                )
                last_err = None
                break
            except Exception as e:
                last_err = str(e)

        if last_err is not None:
            print(f"  -> API error: {last_err}")
            outputs.append({
                "questionid": qid,
                "error": "api_error",
                "details": last_err
            })
            save_outputs(output_file, outputs)
            continue

        raw = response.choices[0].message.content.strip()

        try:
            parsed = json.loads(raw)
            outputs.append(parsed)
        except json.JSONDecodeError:
            outputs.append({
                "questionid": qid,
                "error": "invalid_json",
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