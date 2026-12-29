"""Single-GPU SQL GRPO from a merged SFT model and a fresh policy adapter."""
import argparse
import json
import random
from pathlib import Path

from .backend import attach, load
from .evaluate import extract
from .grader import grade
from .prompt import prompt
from .validate import CLEAN, RAW, read

SYNTH = Path("data/prepared/synthetic")


def candidates(size, seed):
    rng = random.Random(seed)
    spider = read(CLEAN / "grpo.jsonl")
    synthetic = read(SYNTH / "grpo.jsonl")
    pool = rng.sample(spider, size - size//3) + rng.sample(synthetic, size//3)
    rng.shuffle(pool)
    return pool


def paths(e):
    root = RAW if e.source == "spider" else SYNTH
    if e.source == "synthetic" and len(set(e.databases)) != 2:
        raise ValueError("Both synthetic populations required")
    return [root / p for p in e.databases]


def scores(e, completions):
    return [grade(extract(c), e.sql, paths(e)) for c in completions]


def mixed(results):
    return 0 < sum(g.status == "correct" for g in results) < len(results)


def select(model, tokenizer, pool, cfg, rl, output):
    import torch
    model.eval()
    chosen = []
    with (output / "screen.jsonl").open("x") as log, torch.inference_mode():
        for e in pool:
            text, _ = prompt(e, lambda s: len(tokenizer.encode(s, add_special_tokens=False)),
                             limit=cfg["prompt"])
            x = tokenizer(text, add_special_tokens=False, return_token_type_ids=False, return_tensors="pt").to(model.device)
            generated = model.generate(**x, do_sample=True, temperature=rl["temperature"],
                                       num_return_sequences=4, top_p=1., top_k=0,
                                       max_new_tokens=cfg["completion"],
                                       pad_token_id=tokenizer.pad_token_id)
            raw = tokenizer.batch_decode(generated[:, x.input_ids.size(1):], skip_special_tokens=True)
            results = scores(e, raw)
            print(json.dumps(dict(id=e.id, raw=raw, rewards=[g.reward for g in results])),
                  file=log, flush=True)
            if mixed(results):
                chosen.append(dict(prompt=text, example_id=e.id))
    return chosen


def optimize(model, tokenizer, pool, selected, cfg, rl, output, steps, cpu=False):
    from datasets import Dataset
    from peft import LoraConfig
    from torch.utils.tensorboard import SummaryWriter
    from trl import GRPOConfig, GRPOTrainer
    if not selected:
        raise ValueError("No mixed-success prompts. Inspect screen.jsonl before expanding.")
    lookup = {e.id: e for e in pool}
    model.config.use_cache = False
    args = GRPOConfig(
        output_dir=str(output), logging_dir=str(output / "events"), seed=rl["seed"],
        report_to=["tensorboard"], logging_steps=1, remove_unused_columns=False,
        max_steps=steps, num_generations=4, per_device_train_batch_size=4,
        gradient_accumulation_steps=1, max_prompt_length=cfg["prompt"],
        max_completion_length=cfg["completion"], temperature=rl["temperature"],
        learning_rate=rl["learning_rate"], beta=rl["beta"], epsilon=rl["epsilon"],
        loss_type="grpo", scale_rewards="group", importance_sampling_level="token",
        save_steps=10, save_total_limit=1, use_cpu=cpu, bf16=not cpu,
        gradient_checkpointing=not cpu, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", dataloader_num_workers=0)
    lora = LoraConfig(task_type="CAUSAL_LM", r=cfg["rank"], lora_alpha=cfg["alpha"],
                      lora_dropout=0., target_modules=cfg["targets"])
    with SummaryWriter(str(output / "events")) as writer, (output / "samples.jsonl").open("x") as log:
        def sql_reward(completions, example_id, trainer_state, **kwargs):
            results = []
            step = trainer_state.global_step + 1
            for uid, raw in zip(example_id, completions, strict=True):
                e = lookup[uid]
                result = scores(e, [raw])[0]
                results.append(result)
                print(json.dumps(dict(step=step, id=uid, question=e.question, raw=raw,
                                      status=result.status, reward=result.reward)), file=log, flush=True)
            valid = sum(r.status in ("correct", "wrong") for r in results)/len(results)
            writer.add_scalar("sql/valid_rate", valid, step)
            writer.add_scalar("sql/reward", sum(r.reward for r in results)/len(results), step)
            writer.flush()
            return [r.reward for r in results]

        trainer = GRPOTrainer(model=model, args=args, reward_funcs=sql_reward,
                              processing_class=tokenizer, peft_config=lora,
                              train_dataset=Dataset.from_list(selected))
        trainer.train()
        trainer.save_model(str(output / "adapter"))
        return trainer


def main():
    from transformers import set_seed
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["pilot", "grpo"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sft", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(Path("configs/sft.json").read_text())
    rl = json.loads(Path("configs/grpo.json").read_text())
    set_seed(rl["seed"])
    phase = "pilot" if args.job == "pilot" else "full"
    pool = read(Path("pool.jsonl"))
    cfg["revision"] = json.loads((args.sft.parent / "stats.json").read_text())["revision"]
    model, tokenizer = load(cfg)
    model = attach(model, args.sft)
    args.output.mkdir(exist_ok=True, parents=True)
    selected = select(model, tokenizer, pool, cfg, rl, args.output)
    (args.output / "selection.json").write_text(json.dumps(selected, indent=2))
    optimize(model, tokenizer, pool, selected, cfg, rl, args.output, rl[phase + "_steps"])


if __name__ == "__main__":
    main()
