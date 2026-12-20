"""Minimal, resumable training loop shared by the base and correction models.

Objective: token-level cross-entropy (standard LM loss of the T5 decoder) on
the ground-truth text x; padding labels are -100 and ignored.

Optimiser: Adam (AdamW with weight_decay = 0, i.e. plain Adam, as in the
paper and official configs), linear warmup followed by linear decay or a
constant rate. Gradient clipping at 1.0 (official). Optional bf16/fp16
autocast on CUDA.

Checkpoints in ``out_dir``:
  last/   model + trainer_state.pt (optimizer, scheduler, step, RNG) for resuming
  best/   model with the lowest validation loss (what later stages load)
  train_log.jsonl
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader


def _lr_lambda(kind: str, warmup: int, total: int) -> Callable[[int], float]:
    def f(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if kind == "constant_with_warmup":
            return 1.0
        return max(0.0, (total - step) / max(1, total - warmup))
    return f


@torch.no_grad()
def evaluate_loss(model, loader, forward_fn, device, amp_dtype) -> float:
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = forward_fn(model, batch).loss
        tot += loss.item() * batch["labels"].shape[0]
        n += batch["labels"].shape[0]
    model.train()
    return tot / max(1, n)


def train(model, train_ds, val_ds, collate_fn, forward_fn, tcfg: dict, out_dir: str,
          device: torch.device, log) -> str:
    os.makedirs(out_dir, exist_ok=True)
    bs = int(tcfg["batch_size"])
    epochs = float(tcfg.get("epochs", 1))
    steps_per_epoch = math.ceil(len(train_ds) / bs)
    total = int(tcfg.get("max_steps") or math.ceil(epochs * steps_per_epoch))
    warmup = int(tcfg.get("warmup_steps", 0))
    amp = tcfg.get("precision", "fp32")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]), betas=(0.9, 0.999),
                            eps=float(tcfg.get("adam_eps", 1e-6)), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(tcfg.get("scheduler", "linear"), warmup, total))
    step, best = 0, float("inf")
    last_dir, best_dir = os.path.join(out_dir, "last"), os.path.join(out_dir, "best")
    state_path = os.path.join(last_dir, "trainer_state.pt")
    if tcfg.get("resume", True) and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(torch.load(os.path.join(last_dir, "model.pt"), map_location="cpu"))
        model.to(device)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        step, best = st["step"], st["best_val"]
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        log.info(f"resumed from {last_dir} at step {step}")

    val_loader = DataLoader(val_ds, batch_size=int(tcfg.get("eval_batch_size", bs)), shuffle=False,
                            collate_fn=collate_fn) if val_ds is not None and len(val_ds) else None
    eval_every = int(tcfg.get("eval_every", steps_per_epoch))
    save_every = int(tcfg.get("save_every", eval_every))
    log_every = int(tcfg.get("log_every", 50))
    flog = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    seed = int(tcfg.get("seed", 0))

    def save(dir_, with_state):
        model.save(dir_)
        if with_state:
            torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step,
                        "best_val": best, "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state()}, os.path.join(dir_, "trainer_state.pt"))

    running = []
    while step < total:
        epoch = step // steps_per_epoch
        g = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g,
                            collate_fn=collate_fn, num_workers=int(tcfg.get("num_workers", 0)))
        skip = step % steps_per_epoch  # resume mid-epoch with the same data order
        for bi, batch in enumerate(loader):
            if bi < skip:
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = forward_fn(model, batch).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("max_grad_norm", 1.0)))
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running.append(loss.item())
            if step % log_every == 0 or step == total:
                rec = {"step": step, "epoch": epoch, "loss": float(np.mean(running)),
                       "lr": sched.get_last_lr()[0]}
                running = []
                log.info(json.dumps(rec)); flog.write(json.dumps(rec) + "\n"); flog.flush()
            if val_loader is not None and (step % eval_every == 0 or step == total):
                vl = evaluate_loss(model, val_loader, forward_fn, device, amp_dtype)
                rec = {"step": step, "val_loss": vl}
                log.info(json.dumps(rec)); flog.write(json.dumps(rec) + "\n"); flog.flush()
                if vl < best:
                    best = vl
                    save(best_dir, with_state=False)
            if step % save_every == 0 or step == total:
                save(last_dir, with_state=True)
            if step >= total:
                break
    if val_loader is None or not os.path.exists(os.path.join(best_dir, "model.pt")):
        save(best_dir, with_state=False)
    flog.close()
    log.info(f"training done: {step} steps, best val loss {best:.4f}; model at {best_dir}")
    return best_dir
