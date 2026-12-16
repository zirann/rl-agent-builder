"""Local pre-flight for train_lora.py: render real trajectories with the student's chat template (no torch).

    python cloud/check_render.py TOKENIZER_DIR runs/sft.jsonl [MAX_LEN] [TARGETS] [RECOVERY_WEIGHT]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train_lora  # noqa: E402

max_len = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
targets = sys.argv[4] if len(sys.argv) > 4 else "all"
weight = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
if max_len < 1:
    raise SystemExit("MAX_LEN must be a positive integer")
if targets not in ("all", "skip-after-solved", "first-solve") or not train_lora.valid_recovery_weight(weight):
    raise SystemExit("TARGETS is all, skip-after-solved or first-solve; RECOVERY_WEIGHT between 1e-9 and 1e9, "
                     "as train_lora.py accepts")  # a pre-flight must not pass what training refuses (Codex)
tr = __import__("transformers")

tok = tr.AutoTokenizer.from_pretrained(sys.argv[1])
rows = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
stats = {"examples": 0, "skipped_long": 0, "target_tokens": 0, "prompt_tokens": 0}
examples = [ex for row in rows for ex in train_lora.turn_examples(tok, row, max_len, stats, targets, weight)]
print(json.dumps(stats))
if not examples:
    raise SystemExit("no trainable examples: every row was filtered or longer than MAX_LEN")
for p, t, _ in examples[:3]:
    print("PROMPT TAIL:", repr(tok.decode(p[-60:])))
    print("TARGET:", repr(tok.decode(t))[:400])
    print("---")
lengths = sorted(len(p) + len(t) for p, t, _ in examples)
print("example lengths: min", lengths[0], "median", lengths[len(lengths) // 2], "max", lengths[-1], "sum", sum(lengths))
