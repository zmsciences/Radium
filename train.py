"""
train.py: the training loop. this is where the random weights turn into something useful.

    python train.py              start a new run on the dev slice, a few minutes
    python train.py --full       the real one: every story once, about 1 hour 40 on an RTX 4060 Ti
    python train.py --resume     continue from the last checkpoint
    ctrl+c                       finish the current step, save, and quit

needs download_data.py and prepare_data.py to have run first.
no GPU? use a smaller model so it finishes in a sane amount of time:

    python train.py --d-model 128 --n-heads 4 --n-layers 3 --ctx 128 --batch 16

one step of training is always the same four things:
    1. guess:   run a batch through the model and get the loss (how wrong it was)
    2. blame:   loss.backward() works out, for every weight, which direction makes the loss go up
    3. nudge:   the optimizer moves every weight a tiny bit in the opposite direction
    4. repeat

shapes: B = batch size, T = context length
"""

import argparse
import contextlib
import math
import os
import signal
import time
from dataclasses import asdict

import torch

import dataset
import tokenizer
from model import GPT, Config

ROOT = os.path.dirname(os.path.abspath(__file__))
FORMAT_VERSION = 1  # Amethyst reads these files too. bump this if the layout changes
EVAL_BATCHES = 20


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="train Radium")
    p.add_argument("--full", action="store_true", help="train on the full set instead of the dev slice")
    p.add_argument("--steps", type=int, default=None, help="default: 1000, or one pass over the data with --full")
    p.add_argument("--batch", type=int, default=64, help="windows per step (B)")
    p.add_argument("--lr", type=float, default=1e-3, help="peak learning rate, the size of each nudge")
    p.add_argument("--warmup", type=int, default=100, help="steps to ramp up to the peak learning rate")
    p.add_argument("--eval-every", type=int, default=None, help="measure and save every N steps. default: 250, --full: 500")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda, mps or cpu. default: best available")
    p.add_argument("--out", default=os.path.join(ROOT, "checkpoints"), help="folder for latest.pt")
    p.add_argument("--resume", action="store_true", help="continue from latest.pt")
    p.add_argument("--overwrite", action="store_true", help="start over and replace latest.pt")
    # model size. ignored with --resume, the checkpoint already knows its size
    p.add_argument("--ctx", type=int, default=Config.ctx)
    p.add_argument("--d-model", type=int, default=Config.d_model)
    p.add_argument("--n-heads", type=int, default=Config.n_heads)
    p.add_argument("--n-layers", type=int, default=Config.n_layers)
    return p.parse_args(argv)


def use_bf16(device):
    """can this device do fast math with bf16, a 16 bit float?

    bf16 keeps the 8 exponent bits of a normal float but only 7 of the 23 fraction bits. so it
    covers the same range, just less precisely, and the gpu gets through it faster. the weights
    themselves stay normal 32 bit floats, because the tiny nudges would get rounded away."""
    return device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)


def lr_at(step, steps, peak, warmup):
    """learning rate for one step: ramps up, then slides down a cosine curve to 10% of the peak.

    ramp up because the first gradients come from random weights and big steps would wreck things.
    slide down because near the end we want small careful changes."""
    if step < warmup:
        return peak * (step + 1) / warmup
    low = peak * 0.1
    progress = (step - warmup) / max(1, steps - warmup)  # 0 -> 1
    return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()  # only measuring, so don't track anything for backward
def estimate_loss(model, data, B, device):
    """average loss over a few batches. always the same batches, so numbers can be compared."""
    gen = torch.Generator().manual_seed(12345)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = dataset.get_batch(data, B, model.config.ctx, device, gen)  # (B, T) each
        total += model(x, y)[1].item()
    return total / EVAL_BATCHES


def save_checkpoint(path, model, opt, tok, step, train_loss, val_loss):
    """step = how many training steps are done."""
    tmp = path + ".part"
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "config": asdict(model.config),
            "model": model.state_dict(),
            "tokenizer": tok.spec(),
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "optimizer": opt.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)  # same trick as download_data.py: never leave a half-written latest.pt


def train(args):
    device = args.device or dataset.get_device()
    path = os.path.join(args.out, "latest.pt")
    if args.resume and args.overwrite:
        raise SystemExit("pick one: --resume continues, --overwrite starts over")
    if args.resume and not os.path.exists(path):
        raise SystemExit(f"nothing to resume, {path} doesn't exist")
    if os.path.exists(path) and not (args.resume or args.overwrite):
        raise SystemExit(f"{path} already exists. use --resume to continue it or --overwrite to replace it")
    os.makedirs(args.out, exist_ok=True)

    torch.manual_seed(args.seed)  # same seed = same starting weights
    tok = tokenizer.load(os.path.join(dataset.DATA_DIR, "tokenizer.json"))
    suffix = "" if args.full else "_dev"
    train_data = dataset.load_tokens(f"train{suffix}")  # (N,)
    val_data = dataset.load_tokens(f"val{suffix}")

    ckpt = None
    if args.resume:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["format_version"] != FORMAT_VERSION:
            raise SystemExit(f"{path} has format {ckpt['format_version']}, this code needs {FORMAT_VERSION}")
        if ckpt["tokenizer"] != tok.spec():
            raise SystemExit("this checkpoint was trained with a different tokenizer, its ids mean other things")
        config = Config(**ckpt["config"])
    else:
        config = Config(tok.vocab_size, args.ctx, args.d_model, args.n_heads, args.n_layers)

    model = GPT(config).to(device)
    # AdamW = gradient descent that also remembers past gradients, two extra floats per weight.
    # that's why it gets saved too, resuming without it would make the first steps worse
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start = ckpt["step"]

    # one step reads B*T tokens, so N / (B*T) steps read as many tokens as the whole file has
    one_pass = max(1, len(train_data) // (args.batch * config.ctx))
    steps = args.steps or (one_pass if args.full else 1000)
    eval_every = args.eval_every or (500 if args.full else 250)
    bf16 = use_bf16(device)
    # autocast = do the big matrix multiplies in bf16. nullcontext = do nothing special
    fast_math = torch.autocast("cuda", torch.bfloat16) if bf16 else contextlib.nullcontext()
    if start >= steps:
        raise SystemExit(f"already at step {start}. use a bigger --steps to train more")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,} weights on {device}{' with bf16' if bf16 else ''}, steps {start} to {steps}, saving to {path}")
    if start == 0:
        print(f"step     0 | val {estimate_loss(model, val_data, args.batch, device):.3f} (untrained)")

    # ctrl+c only sets a flag, so we never stop halfway through updating the weights.
    # SIGTERM too, that's what a server sends before it shuts down. pressing ctrl+c twice force quits
    stop = False

    def on_signal(signum, frame):
        nonlocal stop
        stop = True
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("\nstopping after this step...")

    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    t0 = time.time()
    gen = torch.Generator()
    try:
        for step in range(start, steps):
            for group in opt.param_groups:
                group["lr"] = lr_at(step, steps, args.lr, args.warmup)

            # the batch only depends on seed and step, so a resumed run sees the same batches
            # it would have seen without the interruption
            gen.manual_seed(args.seed * 1_000_000_007 + step)
            x, y = dataset.get_batch(train_data, args.batch, config.ctx, device, gen)  # (B, T) each

            # 1. guess. loss is one number
            with fast_math:
                _, loss = model(x, y)
            opt.zero_grad()  # gradients add up by default, so clear the ones from last step
            loss.backward()  # 2. blame. fills p.grad for every weight, same shape as the weight
            # if all gradients together are longer than 1.0, shrink them. one weird batch can't wreck the model
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()  # 3. nudge

            done = step + 1
            if done % eval_every == 0 or done == steps or stop:
                train_loss = estimate_loss(model, train_data, args.batch, device)
                val_loss = estimate_loss(model, val_data, args.batch, device)
                if not math.isfinite(train_loss + val_loss):
                    raise SystemExit("loss is nan or inf, stopping without saving. try a lower --lr")
                save_checkpoint(path, model, opt, tok, done, train_loss, val_loss)
                left = (time.time() - t0) / (done - start) * (steps - done)
                print(f"step {done:5d} | train {train_loss:.3f} | val {val_loss:.3f} | {left / 60:.1f} min left", flush=True)
            if stop:
                print("saved. continue with the same command plus --resume (and without --overwrite)")
                break
    finally:
        for s, handler in old_handlers.items():
            signal.signal(s, handler)


if __name__ == "__main__":
    train(parse_args())
