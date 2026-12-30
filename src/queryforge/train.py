"""Completion-only LoRA. Heavy libraries are imported on the training host."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

from .prompt import prompt
from .preflight import VARIANTS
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


def projection(times, n, cfg, rate, remaining, evaluation):
    stats = estimate(times, n, cfg, rate)
    left = max(0, stats["full_steps"] - len(times))
    forecast = 1.5 * (left * stats["steady_seconds"] + evaluation) + 90
    stats.update(remaining_seconds=remaining, projected_remaining_s=forecast,
                 projected_remaining_usd=forecast * rate / 3600, proceed=forecast <= remaining)
    return stats


def train(cfg, job, output, hourly, deadline=None, cpu=False):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import DataCollatorForSeq2Seq, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from .backend import load, TransformersWorker

    set_seed(cfg["seed"])
    output.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(cfg, cpu)
    rows = read(CLEAN / "sft.jsonl")
    encoded = [encode(e, tokenizer, cfg) for e in rows]
    dataset = Dataset.from_list([r for r, _ in encoded])
    eval_seconds = 0
    if job == "combined":
        # Probe a short and a long validation prompt before committing to a full run.
        worker = TransformersWorker(model, tokenizer)
        val = sorted(read(CLEAN / "validation.jsonl"), key=lambda e: len(e.schema))
        durations = []
        # Exclude the cold CUDA initialization from the per-question forecast.
        worker.request(prompt(val[0], lambda s: worker.request(s)[0])[0], 1)
        for e in (val[0], val[-1]):
            text, _ = prompt(e, lambda s: worker.request(s)[0])
            start = time.perf_counter()
            _, tokens, _ = worker.request(text, cfg["completion"])
            durations.append((time.perf_counter()-start)*max(1, 64/max(1, tokens)))
        eval_seconds = max(durations)*len(val)*len(VARIANTS)
    model.config.use_cache = False
    lora = LoraConfig(task_type="CAUSAL_LM", r=cfg["rank"], lora_alpha=cfg["alpha"],
                      target_modules=cfg["targets"], lora_dropout=cfg["dropout"])
    settings = SFTConfig(
        output_dir=str(output), logging_dir=str(output / "events"),
        report_to=["tensorboard"], logging_steps=1, seed=cfg["seed"], bf16=not cpu, use_cpu=cpu,
        max_length=cfg["prompt"]+cfg["completion"], dataset_kwargs={"skip_prepare_dataset": True},
        per_device_train_batch_size=cfg["batch"], gradient_accumulation_steps=cfg["accumulate"],
        learning_rate=cfg["learning_rate"], num_train_epochs=cfg["epochs"],
        max_steps=10 if job == "timing" else -1, warmup_ratio=0.03, gradient_checkpointing=not cpu,
        gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="steps",
        save_steps=cfg["save_steps"], save_total_limit=1,
        optim="adamw_torch", save_safetensors=True)
    times = []
    gate = {}

    def peak():
        if cpu:
            return {}
        return dict(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)

    class Clock(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if not cpu:
                torch.cuda.synchronize()
            self.start = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            if not cpu:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - self.start)
            if state.global_step == 10:
                left = deadline-time.time() if deadline else 0
                gate.update(projection(times.copy(), len(rows), cfg, hourly, left, eval_seconds))
                if job == "combined":
                    gate.update(validation_rows=len(val), predictions=len(val)*len(VARIANTS))
                gate.update(peak(), eval_estimate_s=eval_seconds, revision=model.config._commit_hash)
                (output / "timing.json").write_text(json.dumps(gate, indent=2))
                print(json.dumps(gate), flush=True)
                control.should_save = True
                if job == "combined" and not gate["proceed"]:
                    control.should_training_stop = True

    trainer = SFTTrainer(model=model, args=settings, processing_class=tokenizer,
                         train_dataset=dataset, peft_config=lora, callbacks=[Clock()],
                         data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8))
    started = time.perf_counter()
    if not cpu:
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    if job in ("timing", "combined") and not gate:
        raise RuntimeError("Incomplete timing check")
    complete = job != "timing" and (job != "combined" or gate["proceed"])
    stats = dict(steps=len(times), run_seconds=time.perf_counter()-started,
                 gpu=None if cpu else torch.cuda.get_device_name(), config=cfg,
                 complete=complete, revision=model.config._commit_hash, **peak())
    if complete:
        trainer.save_model(str(output / "adapter"))
    (output / "stats.json").write_text(json.dumps(stats, indent=2))
    return complete


def main():
    import gc
    import torch
    from .backend import compare
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["timing", "sft", "combined"])
    p.add_argument("--hourly", required=True, type=float)
    p.add_argument("--config", type=Path, default=Path("configs/sft.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deadline", type=float)
    args = p.parse_args()
    if not 0 < args.hourly <= 20 or (args.job == "combined" and not args.deadline):
        p.error("Expected valid price and a deadline for combined jobs")
    cfg = json.loads(args.config.read_text())
    complete = train(cfg, args.job, args.output, args.hourly, args.deadline)
    if args.job == "combined" and complete:
        gc.collect()
        torch.cuda.empty_cache()
        cfg["revision"] = json.loads((args.output / "stats.json").read_text())["revision"]
        compare(cfg, args.output / "validation", args.output / "adapter")


if __name__ == "__main__":
    main()
