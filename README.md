# radium

a tiny GPT-style language model built from scratch (basic torch ops, no nn.Transformer, no huggingface) and trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). it's a learning project, so expect it to sound like a toddler reading a script for a while.

rules, plan and PR status live in [AGENTS.md](AGENTS.md).

## setup

```sh
python -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
pip install -r requirements.txt
```

no NVIDIA GPU? install the CPU build of torch first, it's way smaller:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## data

```sh
python download_data.py          # dev slice: ~10MB train + ~1MB val, enough for everything until the final run
python download_data.py --full   # full set: 2.23GB train + 22.5MB val (only needed for the final run)
```

files land in `data/raw/`, which is gitignored. then turn the dev slice into token ids:

```sh
python prepare_data.py           # writes data/train_dev.bin, data/val_dev.bin, data/tokenizer.json
python test_data.py              # quick checks, prints "all good"
```

## model

`model.py` is being built one PR at a time. check it with:

```sh
python test_model.py
```
