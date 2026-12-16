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
import re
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


# The environment's verdict line in a run_experiment result (rlab.environment); the program's output comes after it.
VERDICT = re.compile(r"^Score: \S+ \(lower of the two runs\)\. Solved: (yes|no)\b", re.M)


def experiment_verdict(messages, i):
    """"yes" or "no" if message i is a run_experiment result with a verdict, else None. The tool is identified by its
    call id and the verdict read from the environment's own line, before the program's output: a read_file of source
    or a log that contains "Solved: yes" is not a solve (Codex, public review)."""
    m = messages[i]
    if m["role"] != "tool":
        return None
    # Results follow the calls in order. IDs may repeat across or even within turns.
    j = i - 1
    while j >= 0 and messages[j]["role"] == "tool":
        j -= 1
    if j < 0 or messages[j]["role"] != "assistant":
        return None
    calls = messages[j].get("tool_calls") or []
    k = i - j - 1
    if (k >= len(calls) or calls[k].get("id") != m.get("tool_call_id")
            or calls[k]["function"]["name"] != "run_experiment"):
        return None
    found = VERDICT.findall(str(m.get("content", "")).split("\nOutput of the standard run", 1)[0])
    return found[-1] if found else None


def first_solve(messages):
    """Cut a trajectory right after its first solved development experiment, keeping the next assistant turn only if
    it submits. 31% of the original trained turns and 56% of target tokens came after the teacher had already seen
    "Solved: yes" (fine-tuning diagnosis); the student rarely reaches those states and they teach it to keep going."""
    for i, m in enumerate(messages):
        if experiment_verdict(messages, i) == "yes":
            cut = messages[:i + 1]
            nxt = next((j for j in range(i + 1, len(messages)) if messages[j]["role"] == "assistant"), None)
            if nxt is not None and any(c["function"]["name"] == "submit" for c in messages[nxt].get("tool_calls", [])):
                cut = messages[:nxt + 1]
            return cut
    return messages


def previous_experiment(messages, t):
    """Use the last experiment verdict in the previous turn, even if a read followed it."""
    for i in range(t - 1, -1, -1):
        if messages[i]["role"] != "tool":
            break
        verdict = experiment_verdict(messages, i)
        if verdict is not None:
            return verdict
    return None


def recovering(messages, t) -> bool:
    """The turn answers an experiment that crashed or stayed below the threshold."""
    return previous_experiment(messages, t) == "no"


def turn_examples(tok, row, max_len, stats, targets="all", recovery_weight=1.0):
    """One (prompt, target, weight) per trained assistant turn.

    targets="skip-after-solved" drops, as learning targets, turns that continue working right after a solved
    development experiment instead of submitting; they stay in later examples' context (exploratory run E5b).
    targets="first-solve" cuts each trajectory at its first solved experiment (see first_solve). A row may list its
    own "targets" (assistant message indices): single-step rows train only the step they were selected for.
    Turns that answer a failed experiment get `recovery_weight`."""
    messages, tools = normalize(row["messages"]), row["tools"]
    if targets == "first-solve" and "targets" not in row:
        messages = first_solve(messages)
    chosen = set(row["targets"]) if "targets" in row else None
    for t, m in enumerate(messages):
        if m["role"] != "assistant" or (chosen is not None and t not in chosen):
            continue
        if (targets == "skip-after-solved" and previous_experiment(messages, t) == "yes"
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
        weight = recovery_weight if recovering(messages, t) else 1.0
        stats["examples"] += 1
        stats["target_tokens"] += len(target_ids)
        stats["prompt_tokens"] += len(prompt_ids)
        stats["recovery_turns"] = stats.get("recovery_turns", 0) + (weight != 1.0 or recovering(messages, t))
        yield prompt_ids, target_ids, weight


def resolve_model(name):
    """Use one local source for the tokenizer, weights and processor files."""
    if Path(name).is_dir():
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=name)

def valid_recovery_weight(weight):
    return 1e-9 <= weight <= 1e9


def training_items(examples: int, steps: int | None, accum: int, epochs: float) -> int:
    """Examples drawn for training: steps x accum, or a share of an epoch. Zero items would mean no optimizer step and,
    in the scheduler, a division by zero after the model had loaded (Codex: one example with --epochs 0.5)."""
    items = steps * accum if steps is not None else int(examples * epochs)
    if items < 1:
        raise SystemExit(f"--epochs {epochs} gives no training item for {examples} examples")
    return items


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
    ap.add_argument("--targets", choices=("all", "skip-after-solved", "first-solve"), default="all")
    ap.add_argument("--loss", choices=("token", "turn"), default="token",
                    help="token: every target token weighs the same (long code turns dominate); turn: every trained "
                         "turn weighs the same, so decisions are not 8%% of the gradient")
    ap.add_argument("--recovery-weight", type=float, default=1.0, help="weight of turns that answer a failed experiment")
    ap.add_argument("--steps", type=int, help="optimizer steps; overrides --epochs, so arms can share one budget")
    ap.add_argument("--dry-run", action="store_true", help="build examples and print stats only")
    args = ap.parse_args()
    if args.steps is not None and args.steps < 1:  # 0 used to fall through to --epochs: a full run (Codex, public review)
        ap.error("--steps must be a positive integer")
    if not math.isfinite(args.lr) or args.lr <= 0:
        ap.error("--lr must be finite and positive")
    if args.rank < 1:
        ap.error("--rank must be a positive integer")
    if args.max_len < 1:
        ap.error("--max-len must be a positive integer")
    if not valid_recovery_weight(args.recovery_weight):
        ap.error("--recovery-weight must be between 1e-9 and 1e9")
    if args.accum < 1:  # -1 gave a negative item count and saved an untrained adapter; 0 divided by zero (Codex)
        ap.error("--accum must be a positive integer")
    if args.steps is None and not (math.isfinite(args.epochs) and args.epochs > 0):
        ap.error("--epochs must be a finite number > 0")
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
    examples = [ex for row in rows
                for ex in turn_examples(tok, row, args.max_len, stats, args.targets, args.recovery_weight)]
    if not examples:
        raise SystemExit(f"no trainable examples: {json.dumps(stats)}")
    n_items = training_items(len(examples), args.steps, args.accum, args.epochs)
    stats.update(items=n_items, epochs_equivalent=round(n_items / len(examples), 3), loss=args.loss,
                 targets=args.targets, recovery_weight=args.recovery_weight)
    print(json.dumps(stats), flush=True)
    if args.dry_run:
        p, t, w = examples[0]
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
            for prompt_ids, target_ids, _ in examples[:n]:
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
    total_steps = math.ceil(n_items / args.accum)
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    log = open(Path(args.out).with_suffix(".log.jsonl"), "w")
    order, step, seen, start = [], 0, 0, time.time()
    model.train()
    accum_loss, accum_weight = 0.0, 0.0
    for i in range(n_items):
        if not order:
            order = list(range(len(examples)))
            random.shuffle(order)
        prompt_ids, target_ids, turn_weight = examples[order.pop()]
        loss = turn_loss(prompt_ids, target_ids)
        # The window's loss is a weighted mean of each example's mean token loss. "token": weight = target length,
        # the original token-weighted mean. "turn": weight = 1 (times the recovery weight), every turn counts alike.
        weight = (len(target_ids) if args.loss == "token" else 1.0) * turn_weight
        (loss * weight / 4096).backward()
        accum_loss += loss.item() * weight
        accum_weight += weight
        seen += len(prompt_ids) + len(target_ids)
        if (i + 1) % args.accum == 0 or i + 1 == n_items:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(4096 / accum_weight)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            entry = {"step": step, "of": total_steps, "loss": round(accum_loss / accum_weight, 4),
                     "lr": sched.get_last_lr()[0], "tokens_seen": seen, "elapsed_s": round(time.time() - start, 1)}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            accum_loss, accum_weight = 0.0, 0.0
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
