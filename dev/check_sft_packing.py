"""Diagnose SFT bestfit packing starvation at max_seq_len=512."""
import numpy as np
from nanochat.tokenizer import get_tokenizer
from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk

tokenizer = get_tokenizer()
train_tasks = [
    SmolTalk(split="train"),
    *[MMLU(subset="all", split="auxiliary_train") for _ in range(3)],
    *[GSM8K(subset="main", split="train") for _ in range(4)],
]
ds = TaskMixture(train_tasks)

row_capacity = 512 + 1
lengths = []
for i in range(2000):
    ids, mask = tokenizer.render_conversation(ds[i])
    lengths.append(len(ids))
lengths = np.array(lengths)
too_long = (lengths > row_capacity).mean()
print(f"n=2000 conversations: mean len {lengths.mean():.0f}, p50 {np.percentile(lengths,50):.0f}, "
      f"p90 {np.percentile(lengths,90):.0f}, max {lengths.max()}")
print(f"fraction longer than row_capacity({row_capacity}): {too_long:.3f}")

# simulate the buffer: best-fit consumption with buffer_size=100
buffer = []
cursor = 0
starved_rows = 0
total_rows = 0
for step in range(50):  # 50 steps x 32 rows
    for _ in range(32):
        row_len = 0
        total_rows += 1
        consumed_any = False
        while row_len < row_capacity:
            while len(buffer) < 100 and cursor < len(lengths):
                buffer.append(int(lengths[cursor])); cursor += 1
            if cursor >= len(lengths):  # ran out of pre-tokenized sample, refill from start
                cursor = 0
            remaining = row_capacity - row_len
            fits = [l for l in buffer if l <= remaining]
            if fits:
                best = max(fits)
                buffer.remove(best)
                row_len += best
                consumed_any = True
            else:
                break  # pad remainder
        if not consumed_any:
            starved_rows += 1
    if step in (0, 4, 9, 19, 49):
        n_long = sum(1 for l in buffer if l > row_capacity)
        print(f"step {step:3d}: buffer has {n_long}/100 conversations longer than capacity; "
              f"fully-padded rows so far: {starved_rows}/{total_rows}")
