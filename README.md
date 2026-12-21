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
python prepare_data.py           # builds the tokenizer and writes data/*_dev.bin (--full for the full set)
python test_data.py              # quick checks, prints "all good"
```

## model

`model.py` is being built one PR at a time. check it with:

```sh
python test_model.py
```

## training

```sh
python train.py                  # about 4 minutes on an RTX 4060 Ti
python train.py --resume         # continue after a stop
```

the real run, on every story (needs `download_data.py --full` and `prepare_data.py --full`):

```sh
python train.py --full           # about 1 hour 40 on an RTX 4060 Ti
```

ctrl+c saves before it quits. the result goes to `checkpoints/latest.pt`. "val" is the number to watch: how wrong the model is on stories it never trained on. lower is better, about 8.3 means it's guessing blindly.

no GPU? train a smaller one:

```sh
python train.py --d-model 128 --n-heads 4 --n-layers 3 --ctx 128 --batch 16
```

`python test_train.py` checks the training loop itself.

## without python

`esp32/` has a small C++ engine that runs the trained model with no libraries. it's made for an ESP32-S3, but it runs on a PC too:

```sh
python export_q8.py              # checkpoints/latest.pt -> checkpoints/radium.bin, int8, about 7MB
c++ -std=c++17 -O3 -march=native -ffast-math -o radium_pc esp32/pc_main.cpp esp32/radium.cpp
./radium_pc checkpoints/radium.bin "Once upon a time"
```

`python test_esp32.py` checks that it gives the same answers as the python version.
