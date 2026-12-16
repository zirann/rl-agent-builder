"""LoRA SFT of the student on verified teacher trajectories (runs on the GPU pod).

One example per assistant turn. The prompt is the conversation before that turn, rendered exactly as the serving
stack renders it at inference (chat template, tools, add_generation_prompt=True, enable_thinking=False). The target
is the turn as the template renders an assistant message (text plus tool calls in the model's own format), ending
at <|im_end|>. Loss is on target tokens only. This keeps training and serving byte-identical even though the
template renders history differently from the generation prefix (the empty think block), at the cost of
re-processing shared prefixes.

    python train_lora.py --data sft.jsonl --model Qwen/Qwen3.5-4B --out runs/student-lora
"""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

TURN_OPEN = "<|im_start|>assistant\n"
TURN_CLOSE = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def normalize(messages):
    """OpenAI-format history -> template-ready: tool-call arguments as objects, as the server does."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None}
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": c["id"], "type": "function",
                                "function": {"name": c["function"]["name"],
                                             "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


def render(tok, messages, tools, generation_prompt):
    return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=generation_prompt,
                                   enable_thinking=False)


def turn_examples(tok, row, max_len, stats, targets="all"):
    """targets="skip-after-solved" drops, as learning targets, turns that continue working right after a solved
    development experiment instead of submitting; they stay in later examples' context (exploratory run E5b)."""
    messages, tools = normalize(row["messages"]), row["tools"]
    for t, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        if (targets == "skip-after-solved" and t > 0 and messages[t - 1]["role"] == "tool"
                and "Solved: yes" in str(messages[t - 1].get("content", ""))
                and not any(c["function"]["name"] == "submit" for c in m.get("tool_calls", []))):
            stats["skipped_after_solved"] = stats.get("skipped_after_solved", 0) + 1
            continue
        prompt = render(tok, messages[:t], tools, True)
        full = render(tok, messages[:t + 1], tools, False)
        start = full.rfind(TURN_OPEN)
        target = full[start + len(TURN_OPEN):]
        end = target.find(TURN_CLOSE)
        if start < 0 or end < 0:
            raise ValueError("could not locate the assistant turn in the rendered conversation")
        target = target[:end + len(TURN_CLOSE)]
        if prompt.endswith(EMPTY_THINK) and target.startswith(EMPTY_THINK):
            target = target[len(EMPTY_THINK):]  # the generation prefix already contains it
        # Invariant: training text differs from the template's own rendering only in where the empty think
        # block sits. Anything else means the template changed and the split would train the wrong thing.
        if not full.replace(EMPTY_THINK, "").startswith((prompt + target).replace(EMPTY_THINK, "")):
            raise ValueError(f"training text diverges from the chat template at assistant turn {t}")
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tok(target, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) + len(target_ids) > max_len:
            stats["skipped_long"] += 1
            continue
        stats["examples"] += 1
        stats["target_tokens"] += len(target_ids)
        stats["prompt_tokens"] += len(prompt_ids)
        yield prompt_ids, target_ids


def resolve_model(name):
    """Use one local source for the tokenizer, weights and processor files."""
    if Path(name).is_dir():
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", choices=("all", "skip-after-solved"), default="all")
    ap.add_argument("--dry-run", action="store_true", help="build examples and print stats only")
    args = ap.parse_args()
    import shutil

    import torch  # imported here so the data path above can be checked without torch (cloud/check_render.py)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = args.model if args.dry_run else resolve_model(args.model)
    tok = AutoTokenizer.from_pretrained(source)
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    stats = {"trajectories": len(rows), "examples": 0, "skipped_long": 0, "target_tokens": 0, "prompt_tokens": 0,
             "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest()}
    examples = [ex for row in rows for ex in turn_examples(tok, row, args.max_len, stats, args.targets)]
    print(json.dumps(stats), flush=True)
    if args.dry_run:
        p, t = examples[0]
        print("FIRST TARGET:", repr(tok.decode(t))[:600])
        return

    # The checkpoint is the multimodal layout (model.language_model.*, model.visual.*). Load it with the class that
    # matches it exactly; a text-only class would silently re-initialize unmatched weights.
    model, info = AutoModelForImageTextToText.from_pretrained(source, dtype=torch.bfloat16, device_map="cuda",
                                                              output_loading_info=True)
    missing = [k for k in info["missing_keys"] if not k.startswith("mtp.")]
    if missing or info["mismatched_keys"]:
        raise SystemExit(f"checkpoint does not match the model class: missing {missing[:5]}, "
                         f"mismatched {info['mismatched_keys'][:5]}")
    model.config.use_cache = False

    def turn_loss(prompt_ids, target_ids):
        """Mean cross-entropy on the target tokens. Only the last len(target)+1 positions get logits: full-sequence
        fp32 logits over a 248k vocabulary cost ~12 GiB for a 13k-token example (the first OOM)."""
        ids = torch.tensor([prompt_ids + target_ids], device="cuda")
        n = len(target_ids)
        logits = model(input_ids=ids, logits_to_keep=n + 1).logits[0, :-1].float()
        return torch.nn.functional.cross_entropy(logits, ids[0, -n:])

    def target_loss(n=8):
        model.eval()
        total = count = 0.0
        with torch.no_grad():
            for prompt_ids, target_ids in examples[:n]:
                total += turn_loss(prompt_ids, target_ids).item() * len(target_ids)
                count += len(target_ids)
        model.train()
        return total / count

    before = target_loss()
    print(json.dumps({"pretrain_target_loss": round(before, 4)}), flush=True)
    if before > 6:  # ln(vocab) is about 12.4: a loss this high means the weights did not load
        raise SystemExit(f"base model loss {before:.2f} on teacher turns: weights look uninitialized")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=r".*\.language_model\.layers\.\d+\.(linear_attn|self_attn|mlp)\.\w+_proj\w*$")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(examples) * args.epochs / args.accum)
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    log = open(Path(args.out).with_suffix(".log.jsonl"), "w")
    order, step, seen, start = [], 0, 0, time.time()
    n_items = int(len(examples) * args.epochs)
    model.train()
    accum_loss, accum_tokens = 0.0, 0
    for i in range(n_items):
        if not order:
            order = list(range(len(examples)))
            random.shuffle(order)
        prompt_ids, target_ids = examples[order.pop()]
        loss = turn_loss(prompt_ids, target_ids)
        # Token-weighted across the accumulation window: scale each example's mean loss by its target length.
        (loss * len(target_ids) / 4096).backward()
        accum_loss += loss.item() * len(target_ids)
        accum_tokens += len(target_ids)
        seen += len(prompt_ids) + len(target_ids)
        if (i + 1) % args.accum == 0 or i + 1 == n_items:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(4096 / max(1, accum_tokens))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            entry = {"step": step, "of": total_steps, "loss": round(accum_loss / max(1, accum_tokens), 4),
                     "lr": sched.get_last_lr()[0], "tokens_seen": seen, "elapsed_s": round(time.time() - start, 1)}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            accum_loss, accum_tokens = 0.0, 0
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    after = target_loss()
    stats.update(pretrain_target_loss=round(before, 4), first8_target_loss_after=round(after, 4))
    Path(args.out, "train_stats.json").write_text(json.dumps({**stats, "steps": step, "args": vars(args),
                                                               "seconds": round(time.time() - start, 1)}, indent=1))
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out + "-merged", safe_serialization=True)
    tok.save_pretrained(args.out + "-merged")
    for f in Path(source).iterdir():  # processor, chat template, etc.: serve both models identically
        dest = Path(args.out + "-merged") / f.name
        if f.is_file() and f.name.endswith(("_config.json", ".jinja", "chat_template.json")) and not dest.exists():
            shutil.copy(f, dest)
    print("saved", args.out, args.out + "-merged", flush=True)


if __name__ == "__main__":
    main()
