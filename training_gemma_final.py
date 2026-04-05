import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
import os

HF_TOKEN    = ""
MODEL_ID    = "google/gemma-2-2b-it"
DATA_FILE   = "news_train_data.jsonl"
OUTPUT_DIR  = "./gemma_summarizer_adapter"

def train():
    print(f"📦 Loading Tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN,
        use_fast=True,
        legacy=False
    )
    tokenizer.pad_token = tokenizer.eos_token

    print("🧠 Loading Gemma 2 on CPU (32GB RAM mode)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN,
        device_map="cpu",
        # FIX 4: bfloat16 cuts RAM usage ~50% vs float32 and is natively
        # supported by modern CPUs (AVX-512). On 32GB this is safe and
        # lets you run more gradient accumulation steps without OOM.
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    # FIX 5: Added lora_dropout=0.05 — without it the model memorises the
    # 20-step training set instead of learning the summarisation pattern.
    # r=16 gives the adapter more capacity than r=8 at minimal RAM cost.
    peft_config = LoraConfig(
        r=10,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "v_proj", "k_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    if not os.path.exists(DATA_FILE):
        print(f"❌ Error: {DATA_FILE} not found. Run prepare_data.py first.")
        return

    dataset = load_dataset("json", data_files=DATA_FILE, split="train")

    training_args = SFTConfig(
        output_dir="./gemma_checkpoints",
        dataset_text_field="text",
        max_seq_length=128,
        per_device_train_batch_size=1,
        max_steps=60,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        save_steps=100,
        use_cpu=True,
        bf16=False,  
        fp16=False,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer
    )

    print("🚀 Starting Fine-Tuning (CPU, 32GB RAM)...")
    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Adapter saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    train()