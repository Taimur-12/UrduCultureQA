import json
import random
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

def load_prompt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_questions():
    # Update this path to your actual 200-question unadapted dataset
    with open("../../inter_annotator_agreement/results/bias_unadapted_final.json", "r", encoding="utf-8") as f:
        return json.load(f)

def load_example_pool():
    # Load completed annotations to use as few-shot examples
    pool = []
    file_paths = [
        "../../seed_examples/seed_set_A/bias.json",
        "../../seed_examples/seed_set_B/bias.json"
    ]
    for path in file_paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                pool.extend(json.load(f))
        else:
            print(f"Warning: Example pool file not found at {path}")
    return pool

def save_outputs(output_file, outputs):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)

def build_examples_block(example_pool, num_shots=3):
    # Randomly sample 'num_shots' examples
    sampled = random.sample(example_pool, num_shots) if len(example_pool) >= num_shots else example_pool
    
    block = ""
    for idx, ex in enumerate(sampled, start=1):
        block += f"Example {idx}:\n"
        # Dump the example directly into the prompt as formatted JSON
        block += json.dumps(ex, indent=2, ensure_ascii=False) + "\n\n"
    return block

def run_final_generation(prompt_file, output_file):
    print(f"\n=== Running Final Generation: {prompt_file} ===")
    print(f"Writing to: {output_file}\n")

    prompt_template = load_prompt(prompt_file)
    questions = load_questions()[:2]
    example_pool = load_example_pool()

    if not example_pool:
        raise RuntimeError("No examples loaded for dynamic sampling. Check file paths.")

    outputs = []

    for i, q in enumerate(questions, start=1):
        qid = q.get("questionid", None)
        print(f"[{i}/{len(questions)}] Running question: {qid}")

        # 1. Generate dynamic examples block for this specific question
        examples_block = build_examples_block(example_pool, num_shots=3)

        # 2. Inject everything into the prompt template
        prompt = prompt_template.replace("{examples_block}", examples_block)
        
        # FIX 2: Correctly safely extracting nested values from your dataset
        original = q.get("original", {})
        counterfactual = q.get("counterfactual", {})
        confounder = q.get("confounder", {})

        prompt = prompt.replace("{original_question}", original.get("unadapted", ""))
        prompt = prompt.replace("{original_answer}", original.get("unadapted_answer", ""))
        prompt = prompt.replace("{counterfactual_question}", counterfactual.get("unadapted", ""))
        prompt = prompt.replace("{counterfactual_answer}", counterfactual.get("unadapted_answer", ""))
        prompt = prompt.replace("{confounder_question}", confounder.get("unadapted", ""))
        prompt = prompt.replace("{confounder_answer}", confounder.get("unadapted_answer", ""))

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
        
        # Clean up markdown JSON wrappers if the model outputs them
        if raw.startswith("```json"):
            raw = raw[7:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

        try:
            parsed = json.loads(raw)
            
            # FIX 1: Use .extend() to keep the final output list flat!
            if isinstance(parsed, list):
                outputs.extend(parsed) 
            elif isinstance(parsed, dict):
                outputs.append(parsed) # Fallback just in case
                
        except json.JSONDecodeError:
            print(f"  -> JSON Decode Error for ID {qid}")
            outputs.append({
                "questionid": qid,
                "error": "invalid_json",
                "raw_output": raw
            })

        save_outputs(output_file, outputs)

    print(f"\nDone: {prompt_file} -> {output_file}\n")

# if __name__ == "__main__":
#     run_final_generation("../prompts/prompt_dynamic.txt", "../outputs/bias_adapted_final.json")

if __name__ == "__main__":
    # Change the output file to 'test.json' for this trial run
    run_final_generation("../prompts/prompt_dynamic.txt", "../outputs/bias_adapted_test.json")