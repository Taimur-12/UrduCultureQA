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
MAX_TOKENS = 2500

# ==========================================
# 🛑 BATCH CONFIGURATION (Change these for each run!)
# ==========================================
START_INDEX = 300
END_INDEX = 900
OUTPUT_FILE = "../outputs/awareness_adapted_batch_300_900.json"
# ==========================================

def load_prompt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_questions():
    with open("../../inter_annotator_agreement/results/awareness_unadapted_final.json", "r", encoding="utf-8") as f:
        return json.load(f)

def save_outputs(output_file, outputs):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)

def run_final_generation(prompt_file, output_file):
    print(f"\n=== Running Final Generation: {prompt_file} ===")
    print(f"Processing Questions from index {START_INDEX} to {END_INDEX}")
    print(f"Writing to: {output_file}\n")

    prompt_template = load_prompt(prompt_file)

    all_questions = load_questions()
    questions = all_questions[START_INDEX:END_INDEX]

    outputs = []

    for i, q in enumerate(questions, start=1):
        qid = q.get("questionid", None)

        print(f"[{i}/{len(questions)}] Running question ID: {qid}")

        prompt = prompt_template.replace("{original_question}", q.get("original_question", ""))
        prompt = prompt.replace("{original_answer}", q.get("original_answer", ""))
        prompt = prompt.replace("{counterfactual_question}", q.get("counterfactual_question", ""))
        prompt = prompt.replace("{counterfactual_answer}", q.get("counterfactual_answer", ""))
        prompt = prompt.replace("{confounder_question}", q.get("confounder_question", ""))
        prompt = prompt.replace("{confounder_answer}", q.get("confounder_answer", ""))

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


        if raw.startswith("```json"):
            raw = raw[7:]
        elif raw.startswith("```"):
            raw = raw[3:]

        if raw.endswith("```"):
            raw = raw[:-3]

        raw = raw.strip()

        try:
            parsed = json.loads(raw)


            if isinstance(parsed, dict):
                outputs.append(parsed)
            else:
                print(f"  -> Invalid JSON structure for ID {qid}: expected object, got {type(parsed).__name__}")
                outputs.append({
                    "questionid": qid,
                    "error": "invalid_structure",
                    "raw_output": raw
                })

        except json.JSONDecodeError:
            print(f"  -> JSON Decode Error for ID {qid}")
            outputs.append({
                "questionid": qid,
                "error": "invalid_json",
                "raw_output": raw
            })

        save_outputs(output_file, outputs)

    print(f"\nDone: Batch completed and saved to -> {output_file}\n")

if __name__ == "__main__":
    run_final_generation("../prompts/prompt_7shot.txt", OUTPUT_FILE)
