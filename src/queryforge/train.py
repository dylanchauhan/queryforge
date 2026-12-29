"""Completion-only LoRA. Heavy libraries are imported on the training host."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

from .prompt import prompt
from .validate import CLEAN, read


def encode(example, tokenizer, cfg):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False)

    text, truncated = prompt(example, lambda s: len(ids(s)), limit=cfg["prompt"])
    prefix = ids(text)
    answer = ids(example.sql.strip()) + [tokenizer.eos_token_id]
    if len(answer) > cfg["completion"]:
        raise ValueError(f"SQL exceeds completion budget: {example.id}")
    return dict(input_ids=prefix + answer, labels=[-100]*len(prefix) + answer,
                attention_mask=[1]*(len(prefix) + len(answer))), truncated


def estimate(times, n, cfg, rate):
    steps = math.ceil(n / (cfg["batch"] * cfg["accumulate"])) * cfg["epochs"]
    seconds = statistics.mean(times[1:]) * steps
    return dict(step_seconds=times, mean_seconds=statistics.mean(times),
                steady_seconds=statistics.mean(times[1:]), full_steps=steps,
                training_hours=seconds/3600, training_usd=rate*seconds/3600,
                hourly_usd=rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["timing", "sft"])
    parser.add_argument("--hourly", required=True, type=float)
    parser.add_argument("--config", type=Path, default=Path("configs/sft.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    if not 0 < args.hourly < math.inf or (args.resume and args.job == "timing"):
        parser.error("Specify a positive GPU rate. Resume is only for SFT.")
    cfg = json.loads(args.config.read_text())
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              TrainerCallback, set_seed)
    from trl import SFTConfig, SFTTrainer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16-capable CUDA GPU")
    set_seed(cfg["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    timing = args.job == "timing"
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = read(CLEAN / "sft.jsonl")
    encoded = [encode(e, tokenizer, cfg) for e in rows]
    print("Truncated schemas", sum(t for _, t in encoded), flush=True)
    dataset = Dataset.from_list([r for r, _ in encoded])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa")
    model.config.use_cache = False
    lora = LoraConfig(task_type="CAUSAL_LM", r=cfg["rank"], lora_alpha=cfg["alpha"],
                      target_modules=cfg["targets"], lora_dropout=cfg["dropout"])
    settings = SFTConfig(
        output_dir=str(args.output), logging_dir=str(args.output / "events"),
        report_to=["tensorboard"], logging_steps=1, seed=cfg["seed"], bf16=True,
        max_length=cfg["prompt"]+cfg["completion"], dataset_kwargs={"skip_prepare_dataset": True},
        per_device_train_batch_size=cfg["batch"], gradient_accumulation_steps=cfg["accumulate"],
        learning_rate=cfg["learning_rate"], num_train_epochs=cfg["epochs"],
        max_steps=10 if timing else -1, warmup_ratio=0.03, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="steps",
        save_steps=10 if timing else cfg["save_steps"], save_total_limit=2,
        optim="adamw_torch", save_safetensors=True)
    times = []

    class Clock(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.start = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            times.append(time.perf_counter() - self.start)

    trainer = SFTTrainer(model=model, args=settings, processing_class=tokenizer,
                         train_dataset=dataset, peft_config=lora, callbacks=[Clock()],
                         data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8))
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=args.resume)
    if timing and len(times) != 10:
        raise RuntimeError("Incomplete timing sample")
    stats = estimate(times, len(rows), cfg, args.hourly) if len(times) > 1 else {}
    stats.update(gpu=torch.cuda.get_device_name(), peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                 run_seconds=time.perf_counter()-started, revision=model.config._commit_hash,
                 config=cfg)
    if not timing:
        trainer.save_model(str(args.output / "adapter"))
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
