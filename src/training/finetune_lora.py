"""Fine-Tuning Pipeline — LoRA adapter for mental health conversation style.

Trains a lightweight LoRA adapter on therapeutic conversation datasets.
The adapter teaches the LLM:
  - How therapists actually talk (not textbook style)
  - Emotional tone matching
  - Crisis de-escalation patterns
  - Natural friend-like delivery of mental health knowledge
  - Humor, warmth, and directness calibration

Run on free Google Colab (T4 GPU, ~1-2 hours):
    python src/training/finetune_lora.py --dataset all --epochs 3

Or CPU (slow but works for small datasets):
    python src/training/finetune_lora.py --dataset counselchat --epochs 1 --cpu
"""

import os
import json
import logging
import argparse
from typing import List, Dict
from datetime import datetime

logger = logging.getLogger(__name__)

# ─── Dataset Definitions ───────────────────────────────────

DATASETS = {
    "counselchat": {
        "source": "nbertagnolli/counsel-chat",
        "description": "Real therapist Q&A pairs (~3K)",
        "format": "question_answer",
        "teaches": "How therapists actually respond to real problems",
    },
    "empathetic_dialogues": {
        "source": "empathetic_dialogues",
        "description": "Conversations labeled with emotions (~25K)",
        "format": "dialogue",
        "teaches": "Matching and mirroring emotional tone",
    },
    "esconv": {
        "source": "thu-coai/esconv",
        "description": "Emotional support conversations (~1K)",
        "format": "dialogue",
        "teaches": "Support strategies and emotional validation",
    },
    "daily_dialog": {
        "source": "daily_dialog",
        "description": "Natural casual conversations (~13K)",
        "format": "dialogue",
        "teaches": "Sounding human and natural, not clinical",
    },
}


def load_dataset_counselchat() -> List[Dict]:
    """Load and format CounselChat dataset."""
    try:
        from datasets import load_dataset
        ds = load_dataset("nbertagnolli/counsel-chat", split="train")
        
        formatted = []
        for item in ds:
            title = item.get("questionTitle") or ""
            text = item.get("questionText") or ""
            answer = item.get("answerText") or ""
            question = (title + " " + text).strip()
            
            if not question or not answer.strip():
                continue
            
            # Convert clinical style to friend style in the training prompt
            formatted.append({
                "instruction": (
                    "You are the user's close friend who has deep knowledge of mental health. "
                    "Respond warmly, naturally, and conversationally — like a wise friend, "
                    "not a therapist. Use their language style, be direct when needed, "
                    "and never sound clinical."
                ),
                "input": question.strip(),
                "output": answer.strip(),
            })
        
        logger.info(f"CounselChat loaded: {len(formatted)} examples")
        return formatted
    except Exception as e:
        logger.warning(f"CounselChat load failed: {e}")
        return []


def load_dataset_empathetic() -> List[Dict]:
    """Load EmpatheticDialogues dataset."""
    try:
        from datasets import load_dataset
        ds = load_dataset("facebook/empathetic_dialogues", split="train", trust_remote_code=True)
        
        formatted = []
        current_conv = []
        current_id = None
        
        for item in ds:
            conv_id = item.get("conv_id")
            utterance = item.get("utterance", "").strip()
            
            if conv_id != current_id:
                if len(current_conv) >= 2:
                    # Use pairs of utterances
                    for i in range(0, len(current_conv) - 1, 2):
                        formatted.append({
                            "instruction": "Respond empathetically as a caring friend.",
                            "input": current_conv[i],
                            "output": current_conv[i + 1] if i + 1 < len(current_conv) else "",
                        })
                current_conv = []
                current_id = conv_id
            
            if utterance:
                current_conv.append(utterance)
        
        logger.info(f"EmpatheticDialogues loaded: {len(formatted)} examples")
        return formatted[:10000]  # Cap to avoid too large
    except Exception as e:
        logger.warning(f"EmpatheticDialogues load failed: {e}")
        return []


def load_dataset_esconv() -> List[Dict]:
    """Load ESConv emotional support dataset."""
    try:
        import json as _json
        from datasets import load_dataset
        ds = load_dataset("thu-coai/esconv", split="train")
        
        formatted = []
        for item in ds:
            try:
                data = _json.loads(item.get("text", "{}"))
            except Exception:
                continue
            
            dialog = data.get("dialog", [])
            if len(dialog) < 2:
                continue
            
            for i in range(0, len(dialog) - 1):
                turn = dialog[i]
                next_turn = dialog[i + 1]
                
                if turn.get("speaker") == "usr" and next_turn.get("speaker") == "sys":
                    user_text = turn.get("text", "").strip()
                    support_text = next_turn.get("text", "").strip()
                    
                    if user_text and support_text:
                        formatted.append({
                            "instruction": "Provide emotional support as a caring friend.",
                            "input": user_text,
                            "output": support_text,
                        })
        
        logger.info(f"ESConv loaded: {len(formatted)} examples")
        return formatted
    except Exception as e:
        logger.warning(f"ESConv load failed: {e}")
        return []


def prepare_training_data(datasets: List[str] = None) -> List[Dict]:
    """Load and combine all selected datasets."""
    if datasets is None or "all" in datasets:
        datasets = list(DATASETS.keys())
    
    all_data = []
    
    loaders = {
        "counselchat": load_dataset_counselchat,
        "empathetic_dialogues": load_dataset_empathetic,
        "esconv": load_dataset_esconv,
    }
    
    for ds_name in datasets:
        loader = loaders.get(ds_name)
        if loader:
            data = loader()
            all_data.extend(data)
            logger.info(f"  {ds_name}: {len(data)} examples")
    
    logger.info(f"Total training examples: {len(all_data)}")
    return all_data


def format_for_training(examples: List[Dict]) -> List[str]:
    """Format examples into prompt-completion pairs for LoRA training."""
    formatted = []
    
    for ex in examples:
        prompt = f"""<|system|>
{ex['instruction']}
<|end|>

<|user|>
{ex['input']}
<|end|>

<|assistant|>
{ex['output']}
<|end|>"""
        formatted.append(prompt)
    
    return formatted


def train_lora(
    model_name: str = "./data/models/deepseek-r1-7b-hf",
    datasets: List[str] = None,
    output_dir: str = "./data/models/lora_adapter",
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    use_cpu: bool = False,
    quantize_4bit: bool = True,
):
    """Train LoRA adapter on therapeutic conversation data.
    
    This adds a tiny adapter (~50-100MB) on top of the base model
    that specializes it for mental health conversation style.
    
    The base model weights are NEVER modified.
    """
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer
    
    os.makedirs(output_dir, exist_ok=True)
    
    # ─── Load Data ─────────────────────────────────────────
    logger.info("Loading training data...")
    raw_data = prepare_training_data(datasets)
    
    if not raw_data:
        logger.error("No training data available. Install datasets: pip install datasets")
        return
    
    train_texts = format_for_training(raw_data)
    logger.info(f"Formatted {len(train_texts)} training examples")
    
    # ─── Load Model ────────────────────────────────────────
    logger.info(f"Loading base model: {model_name}")
    
    device_map = "cpu" if use_cpu else "auto"
    
    quant_config = None
    if quantize_4bit and not use_cpu:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map={"": 0},
        trust_remote_code=True,
        torch_dtype=torch.float32 if use_cpu else torch.float16,
    )
    
    # ─── Configure LoRA ────────────────────────────────────
    logger.info(f"Configuring LoRA (rank={lora_rank}, alpha={lora_alpha})")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    # ─── Create Dataset ────────────────────────────────────
    from datasets import Dataset
    
    train_dataset = Dataset.from_dict({"text": train_texts})
    
    # ─── Training Arguments ────────────────────────────────
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=learning_rate,
        warmup_steps=100,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=not use_cpu and torch.cuda.is_available(),
        report_to="none",
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
    )
    
    # ─── Train ─────────────────────────────────────────────
    logger.info("Starting LoRA training...")
    start_time = datetime.now()
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        max_seq_length=512,
        dataset_text_field="text",
    )
    
    trainer.train()
    
    duration = datetime.now() - start_time
    logger.info(f"Training complete in {duration}")
    
    # ─── Save Adapter ──────────────────────────────────────
    adapter_path = os.path.join(output_dir, "nova_therapeutic_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    
    # Save training metadata
    meta = {
        "base_model": model_name,
        "datasets": datasets or ["all"],
        "training_examples": len(train_texts),
        "epochs": epochs,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "trainable_params": trainable,
        "total_params": total,
        "duration_seconds": duration.total_seconds(),
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(adapter_path, "training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    adapter_size = sum(
        os.path.getsize(os.path.join(adapter_path, f))
        for f in os.listdir(adapter_path) if f.endswith(".safetensors") or f.endswith(".bin")
    )
    
    logger.info(f"Adapter saved to: {adapter_path}")
    logger.info(f"Adapter size: {adapter_size / (1024*1024):.1f} MB")
    logger.info(f"To use: set models.reasoning.lora_adapter in config/config.yaml")
    
    return adapter_path


def merge_lora_to_gguf(
    base_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    adapter_path: str = "./data/models/lora_adapter/nova_therapeutic_adapter",
    output_path: str = "./data/models/nova-therapeutic-Q4_K_M.gguf",
    quantization: str = "Q4_K_M",
):
    """Merge LoRA adapter into base model and export as GGUF.
    
    This creates a single GGUF file that includes the fine-tuning,
    ready for llama.cpp with TurboQuant.
    """
    logger.info("Merging LoRA adapter into base model...")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        import torch
        
        # Load base + adapter
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float16,
            device_map="cpu", trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, adapter_path)
        model = model.merge_and_unload()
        
        # Save merged model
        merged_path = adapter_path + "_merged"
        model.save_pretrained(merged_path)
        tokenizer.save_pretrained(merged_path)
        
        logger.info(f"Merged model saved to: {merged_path}")
        logger.info(f"Convert to GGUF using llama.cpp:")
        logger.info(f"  python llama.cpp/convert_hf_to_gguf.py {merged_path} --outtype {quantization.lower()} --outfile {output_path}")
        
        return merged_path
    
    except Exception as e:
        logger.error(f"Merge failed: {e}")
        return None


# ─── CLI ───────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nova LoRA Fine-Tuning")
    parser.add_argument("--dataset", nargs="+", default=["all"],
                       choices=["all", "counselchat", "empathetic_dialogues", "esconv", "daily_dialog"],
                       help="Datasets to train on")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--output", default="./data/models/lora_adapter")
    parser.add_argument("--merge", action="store_true", help="Merge adapter into GGUF after training")
    parser.add_argument("--list-datasets", action="store_true")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    
    if args.list_datasets:
        print("\nAvailable datasets:")
        for name, info in DATASETS.items():
            print(f"  {name:25s} {info['description']}")
            print(f"  {'':25s} Teaches: {info['teaches']}")
            print()
        exit(0)
    
    print("\n" + "=" * 60)
    print("  🧠 Nova — LoRA Fine-Tuning")
    print(f"  Datasets: {', '.join(args.dataset)}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Device: {'CPU' if args.cpu else 'GPU (auto)'}")
    print("=" * 60 + "\n")
    
    adapter_path = train_lora(
        datasets=args.dataset,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        use_cpu=args.cpu,
    )
    
    if args.merge and adapter_path:
        merge_lora_to_gguf(adapter_path=adapter_path)
