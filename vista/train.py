from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .data import ModelData, load_split
from .model import VISTA
from .model.config import config_for


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def _loss(log_prob, labels, smoothing: float):
    if smoothing <= 0:
        return F.nll_loss(log_prob, labels)
    nll = -log_prob.gather(1, labels[:, None]).squeeze(1)
    uniform = -log_prob.mean(1)
    return ((1 - smoothing) * nll + smoothing * uniform).mean()


@torch.no_grad()
def _accuracy(model, data, masks):
    model.eval()
    logits, _ = model(data)
    pred = logits.argmax(1)
    return {
        name: float((pred[mask] == data.y[mask]).float().mean())
        for name, mask in masks.items()
    }


@torch.no_grad()
def _final_metrics(model, data, masks):
    model.eval()
    logits, _ = model(data)
    pred = logits.argmax(1)
    result = {}
    for name, mask in masks.items():
        y = data.y[mask]
        p = pred[mask]
        result[f"{name}_acc"] = float((p == y).float().mean() * 100)
        result[f"{name}_macro_f1"] = 100 * float(
            f1_score(y.cpu(), p.cpu(), average="macro", zero_division=0)
        )
    return result


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {name}")
    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device.index} is unavailable; "
                f"found {torch.cuda.device_count()} CUDA device(s)"
            )
    return device


def run_seed(args, raw, seed: int):
    seed_all(seed)
    device = _device(args.device)
    data = ModelData(raw, device)
    masks = load_split(
        raw.y, raw.name, args.k, args.val, seed,
        args.split_dir, args.split_policy, raw.data_hash, device,
    )

    cfg = config_for(raw.name)
    model = VISTA(raw.num_features, raw.num_classes, cfg).to(device)
    model.reset_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1.0
    best_epoch = 0
    best_state = None
    started = time.time()

    for epoch in range(args.epochs):
        model.set_epoch(epoch)
        model.train()
        optimizer.zero_grad()
        logits, _ = model(data)
        log_prob = F.log_softmax(logits, 1)
        loss = _loss(log_prob[masks["train"]], data.y[masks["train"]], args.label_smoothing)
        loss = loss + model.auxiliary_loss(data.y, masks["train"])

        current = epoch + 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if current % args.eval_step and current != args.epochs:
            continue
        scores = _accuracy(model, data, masks)
        if scores["valid"] > best_val:
            best_val = scores["valid"]
            best_epoch = current
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if current % args.print_every == 0 or current == args.epochs:
            print(
                f"seed={seed} epoch={current:03d} loss={loss.item():.4f} "
                f"train={100*scores['train']:.2f} valid={100*scores['valid']:.2f}"
            )
        if current >= args.early_start and current - best_epoch >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No validation checkpoint was recorded")
    model.load_state_dict(best_state)
    result = _final_metrics(model, data, masks)
    result.update(
        seed=seed,
        best_epoch=best_epoch,
        train_time=time.time() - started,
    )
    print(
        f"seed={seed} best={best_epoch} test_acc={result['test_acc']:.2f} "
        f"test_f1={result['test_macro_f1']:.2f}"
    )
    return result
