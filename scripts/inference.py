from pathlib import Path
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "models" / "sql-slm"

device = torch.device("mps")
print(f"Using: {device}")

print("Loading base SLM...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(device)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))

print("Loading tokeniser...")
tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_PATH))

def build_prompt(schema: str, question: str) -> str:
    return f"""### Instruction:
Convert the question to SQL based on the schema.

### Input:
Schema:
{schema}

Question:
{question}

### Response:
"""

def generate_sql(schema: str, question: str):
    prompt = build_prompt(schema, question)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.0,     # deterministic
        do_sample=False
    )
    
    results = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return results.split("### Response:")[-1].strip()


def main():
    print("\nSQL SLM Ready (type 'exit' to quit)\n")

    # Example schema (you can replace dynamically later)
    schema = """Table students(id, name, age)
Table courses(id, student_id, course_name)"""

    while True:
        question = input("Enter question: ")

        if question.lower() == "exit":
            break

        sql = generate_sql(schema, question)

        print("\nGenerated SQL:")
        print(sql)
        print("-" * 50)


if __name__ == "__main__":
    main()
