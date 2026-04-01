import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from pathlib import Path
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "train" / "train.jsonl"
OUTPUT_DIR = ROOT / "models" / "sql-slm"

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using: {device}")
    
    dataset = load_dataset("json", data_files=str(DATA_PATH))
    
    dataset["train"] = dataset["train"].select(range(500))
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=512
        )
                         
    
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.to(device)
    
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=1,      # IMPORTANT (memory safe)
        gradient_accumulation_steps=8,      # simulate batch size 8
        num_train_epochs=2,                 # start small
        learning_rate=2e-4,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        report_to="none",                   # no wandb issues
        dataloader_pin_memory=False         # important for MPS
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    
    trainer.train()
    
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

if __name__ == "__main__":
    main()