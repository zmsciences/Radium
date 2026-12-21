# Radium

## rules (read these first)

small PRs, one piece at a time (tokenizer, then attention, then training loop). no 2000 line dumps
every PR explains what it does and why, with tensor shapes in the comments
nothing gets merged until one of you can explain it back without asking the agent
no nn.Transformer or huggingface shortcuts, build attention from the basic torch ops so you can see it

the agent stops after each PR and waits for me

- "me" = whoever is running the agent right now (twin or mason). stop and wait for that person.
- "one of you" = twin or mason. the point of the project is that both humans understand every line.

## what this is

a tiny decoder-only transformer (GPT-style), built from basic torch ops and trained from scratch on TinyStories. it's a learning project: understanding how it works mechanically matters more than speed or score.

expectations: v1 will sound like a toddler reading a script badly, and that's fine. the long-term goal is to keep improving it over time (more data, bigger config, better tokenizer, eventually finetuning) until it can sort of hold a conversation. no deadline on that.

## contributors

- twin: main pc is void linux with an RTX 4060 Ti 16GB, used for development and short test runs. full training runs happen on RunPod (see below).
- mason (he/him): currently uses Codex, not Claude, so don't assume any Claude-specific tooling (CLAUDE.md, MCP servers, memory) on his side. hardware unknown (laptop or pc), assume no GPU.
- this file is the shared context for every agent on the project (Claude Code, Codex, whatever), so keep it up to date (see "keeping this file current").

## repo

- remote: https://github.com/zmsciences/Radium (in mason's org, twin and mason are both org owners).
- default branch is `master` (decided, don't rename it to `main`). PR branches merge into `master`.

## decided plan

- dataset: TinyStories, raw .txt pulled with curl (not the `datasets` lib). develop on a ~10MB slice, full set only for the final run
- target config: vocab 4096 (own byte-level BPE), ctx 256, d_model 256, 8 heads, 6 layers, about 6-7M params
- allowed "basic ops": nn.Linear, nn.Embedding, F.cross_entropy, normal torch tensor ops. not allowed: nn.Transformer, nn.MultiheadAttention, F.scaled_dot_product_attention, anything from huggingface. if unsure, ask before using it
- everything through PR 6 must run on CPU with the 10MB dev slice, so mason can test without a GPU. device is picked automatically: cuda, then mps, then cpu. never hardcode `.cuda()`
- rough memory: weights are ~26MB in fp32, but training (grads + AdamW state + activations + torch itself) needs a few hundred MB to ~1-2GB of RAM depending on batch size. fine on any normal laptop, just slow on CPU

## where training runs (2026-12-20)

- big runs happen on a rented RunPod GPU. Radium's full run (PR 8) is small enough to also do on the 4060 Ti. pick: 1x RTX 4090 (24GB), $0.89/hr on runpod.io/pricing on 2026-12-20. one GPU only, the model is far too small to need more
- everything before that (dev slice, debugging) runs locally, so we don't pay for a server while fixing bugs
- code must not assume twin's machine: no hardcoded paths, install from requirements.txt, start from a fresh clone
- pods can disappear. save checkpoints to a persistent volume, make training resumable, copy the final checkpoint off, then shut the pod down so it stops billing
- never commit API keys, SSH keys or anything else from RunPod

## training data + pipeline

source: https://huggingface.co/datasets/roneneldan/TinyStories (download URLs are `.../resolve/main/<file>`)

- use `TinyStoriesV2-GPT4-train.txt` (2.23GB) and `TinyStoriesV2-GPT4-valid.txt` (22.5MB). V2 is GPT-4 stories only. V1 (`TinyStories-train.txt`) mixes in lower quality GPT-3.5 stories, don't use it
- stories are separated by `<|endoftext|>` on its own line. it becomes ONE special token id, never 13 separate chars
- dev slice: first ~10MB of train (cut at a story boundary) + ~1MB of valid. full files only for the final run
- val split = the official valid file, never train on it

pipeline (shapes: B = batch, T = context, C = d_model, V = vocab):

```
1. curl -> data/raw/*.txt                       gitignored, never committed
2. tokenize once -> data/train.bin, data/val.bin
   flat uint16 array on disk (vocab 4096 < 65536)
3. np.memmap the .bin                           no loading GBs into RAM
4. get_batch(split): B random offsets i
     x = data[i   : i+T]     (B, T) int64
     y = data[i+1 : i+T+1]   (B, T) int64       y is x shifted left by one
5. model: x (B,T) -> tok emb + pos emb (B,T,C) -> blocks (B,T,C) -> LayerNorm -> Linear -> logits (B,T,V)
6. loss = F.cross_entropy(logits.view(B*T, V), y.view(B*T))  -> scalar
7. backward, clip grad norm 1.0, AdamW step, lr warmup then cosine decay
8. every N steps: val loss on a few batches under no_grad, log it, save checkpoint
   (model + optimizer + config + step + tokenizer)
9. sampling: prompt -> logits at last position -> softmax(logits / temp) -> top-k -> sample
   -> append -> repeat until <|endoftext|> or max length
```

notes:
- windows can cross story boundaries on purpose. the model learns that `<|endoftext|>` means "new story", which is also how sampling knows when to stop
- sanity check: loss at init should be about ln(V) (~8.3 for V=4096). if not, something is broken
- the dev slice will overfit fast. that's expected and proves the loop works
- BPE: merges are learned from the first 10 MiB of train (5 seconds). we planned a 50MB sample, but going from 5 to 10 MiB only saved 0.2% of the tokens. dev and full use the same 10 MiB, so they get the same tokenizer
- ids: 0 = `<|endoftext|>`, 1 = unknown (only the char tokenizer uses it), 2 to 257 = raw bytes, 258 to 4095 = merges
- scale: full V2 is 563,281,991 tokens at vocab 4096 (1.1GB as uint16) and 2,717,699 stories. ~20 tokens/param means 7M params wants ~140M tokens, so one pass is plenty. `python train.py --full` does exactly one pass, 34,380 steps, about 1h40 on the 4060 Ti with bf16 (18% faster than fp32, same loss)
- tried and skipped: computing all heads in one matrix (only 6% faster, harder to read), torch.compile (didn't run on twin's pc, needs python's dev headers)
- twin's GPUs are separate cards (16GB + 6GB), not one pool. one run per card; the 2060 can run a second experiment in parallel

## PR order

| #       | PR                                                   | status      |
| ------- | ---------------------------------------------------- | ----------- |
| 0       | scaffold + data download script                      | merged, waiting for a human to call it finished |
| 1       | char-level tokenizer + get_batch                     | merged, waiting for a human to call it finished |
| 2       | single-head causal self-attention                    | merged, waiting for a human to call it finished |
| 3       | Block (multi-head attn + MLP + LayerNorm + residual) | merged, waiting for a human to call it finished |
| 4       | full model + loss                                    | merged, waiting for a human to call it finished |
| 5       | training loop                                        | merged, waiting for a human to call it finished |
| 6       | sampling / talk.py (lives in the Amethyst repo)      | merged, waiting for a human to call it finished |
| 7       | byte-level BPE tokenizer from scratch                | merged, waiting for a human to call it finished |
| 8       | full run (bf16, no torch.compile)                    | merged, waiting for a human to call it finished |
| 9       | int8 export + C++ engine, tested on a PC             | attempted, not finished |
| 10      | ESP32-S3 firmware around that engine                 | not started |
| later   | Q/A or chat finetune (TinyStories-Instruct first)    | long-term   |

statuses: "not started", "attempted, not finished", "finished". only mark something finished after a human says it is. never assume.

## checkpoint format

`checkpoints/latest.pt`, a torch.save of a dict: format_version, config, model, tokenizer, step, train_loss, val_loss, optimizer. it has to load with `weights_only=True`. Amethyst (the web UI, separate repo) reads it too, so bump `FORMAT_VERSION` in train.py and update Amethyst if the layout changes. "tokenizer" is whatever `tok.spec()` returns, and `tokenizer.from_spec` turns it back into a tokenizer.

## ESP32-S3 engine (`esp32/`, `export_q8.py`)

- `python export_q8.py` writes `checkpoints/radium.bin` (7.05MB, int8, one scale per row). the layout is described at the top of that file, and `radium_open` in `esp32/radium.cpp` has to read it in the same order
- the engine is plain C++ with no libraries and no malloc. it lives in this repo because it has to match `model.py` exactly, and `test_esp32.py` compares the two
- val loss: float32 1.3434, int8 1.3437, 4 bit 1.40 to 1.47. so int8 it is
- memory on the board: weights stay in flash, 3.15MB for the kv cache (PSRAM), 25KB for everything else (internal RAM)
- the engine stops after ctx (256) tokens, it doesn't slide the window like Amethyst does

## results

- the full run (2026-12-21): 34,380 steps on a RunPod RTX 4090, about 35 minutes, train loss 1.336, val loss 1.333. checkpoints aren't in git, twin has the file

## open decisions

- which ESP32-S3 board. it needs 16MB flash and 8MB PSRAM (N16R8)
- Uranium, a second, bigger model after this one (heavier element = bigger model): same code, trained on normal english, then on example conversations. RunPod GPU idea: RTX 5090
- who takes which PR. suggestion: alternate PRs, and the person who didn't write one explains it back before merge

## writing style for project text

- no em dashes in code comments, commit messages, PR descriptions, or docs
- tensor shapes in comments like `# (B, T, C)` where B = batch, T = time/context, C = channels/d_model

## keeping this file current

after each PR (or any decision), the agent updates the PR table and "open decisions" here, in the same PR. if your agent has the `brain` MCP server (twin's obsidian vault), also update the `radium` note there. if it doesn't, just this file is fine, twin will sync it.
