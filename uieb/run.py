"""Run the official PGMamba code with this project's changes, without editing any official file.

The official files in this repository are kept exactly as published by the
authors. Every change used in the experiments is applied here, at runtime,
before the official ``main.py`` starts.

Variants
--------
baseline  Official training, plus fixes needed for a proper protocol:
          - validation reads the ``valid`` split (the official code reads ``test``)
          - autograd anomaly detection off (debug mode, very slow)
          - tqdm progress bars off, validation SSIM written to the log
improved  baseline, plus:
          - EMA of the weights, decay = min(0.999, (1 + t) / (10 + t)),
            used for validation and saved as Best.pkl
          - paired augmentation per batch: vertical flip (p = 0.5), then a
            random 90-degree rotation, the same for image, depth, gradient and label

Usage (from the repository root; every other argument goes to main.py):
    python uieb/run.py --variant improved --mode train --data_dir /kaggle/working/UIEB \
        --batch_size 4 --num_epoch 120 --learning_rate 4e-4 --num_worker 2
    python uieb/run.py --variant improved --mode test --data_dir /kaggle/working/UIEB \
        --test_model Checkpoints/PMGMamba/Best.pkl --save_path result_improved
"""
import argparse
import copy
import functools
import logging
import os
import re
import runpy
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WARMUP_DIR = os.path.join(REPO_ROOT, "pytorch-gradual-warmup-lr")


def _parse_variant():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=["baseline", "improved"], default="improved")
    known, rest = parser.parse_known_args()
    return known.variant, rest


def _apply_common_patches(state):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    import data
    import data.data_load as data_load
    import train
    import valid

    # Anomaly detection: main.py switches it on at import time; force it off.
    _set_detect_anomaly = torch.autograd.set_detect_anomaly
    torch.autograd.set_detect_anomaly = lambda mode, *a, **k: _set_detect_anomaly(False, *a, **k)

    # Validation must read the validation split, not the test split.
    def valid_dataloader(path, batch_size=1, num_workers=0):
        dataset = data_load.DeblurDataset(os.path.join(path, "valid"), is_test=True)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)

    data.valid_dataloader = valid_dataloader
    data_load.valid_dataloader = valid_dataloader
    valid.valid_dataloader = valid_dataloader

    # Quiet progress bars (logs stay readable when run in the background).
    train.tqdm = functools.partial(tqdm, disable=True)
    valid.tqdm = functools.partial(tqdm, disable=True)

    # Keep the last validation SSIM so it can be added to the "PSNR: ..." log line.
    official_valid = valid._valid

    def valid_and_remember(model, args, ep):
        model_to_eval = state.get("ema") or model
        psnr, ssim_ = official_valid(model_to_eval, args, ep)
        state["last_ssim"] = float(ssim_)
        return psnr, ssim_

    train._valid = valid_and_remember

    class AddSsimToPsnrLine(logging.Filter):
        pattern = re.compile(r"^PSNR: [\d.]+$")

        def filter(self, record):
            msg = record.getMessage()
            if self.pattern.match(msg) and "last_ssim" in state:
                record.msg, record.args = msg + " SSIM: %.4f" % state["last_ssim"], None
            return True

    flt = AddSsimToPsnrLine()
    root = logging.getLogger()
    _add_handler = root.addHandler

    def add_handler_with_filter(handler):
        handler.addFilter(flt)
        _add_handler(handler)

    root.addHandler = add_handler_with_filter


def _apply_improved_patches(state):
    import torch
    import train

    # Remember the model object that main.py passes to _train.
    official_train = train._train

    def train_and_remember(model, args, logging_):
        state["model"] = model
        return official_train(model, args, logging_)

    train._train = train_and_remember

    # EMA: copied right after model.to(device) (when the optimizer is built),
    # updated right after every optimizer step.
    class AdamWithEMA(torch.optim.Adam):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ema = copy.deepcopy(state["model"]).eval()
            for p in ema.parameters():
                p.requires_grad_(False)
            state["ema"] = ema
            state["ema_step"] = 0

        def step(self, closure=None):
            loss = super().step(closure)
            state["ema_step"] += 1
            decay = min(0.999, (1 + state["ema_step"]) / (10 + state["ema_step"]))
            with torch.no_grad():
                model_state = state["model"].state_dict()
                for name, value in state["ema"].state_dict().items():
                    if value.dtype.is_floating_point:
                        value.mul_(decay).add_(model_state[name].detach(), alpha=1 - decay)
                    else:
                        value.copy_(model_state[name])
            return loss

    torch.optim.Adam = AdamWithEMA

    # Paired augmentation on every training batch.
    official_train_dataloader = train.train_dataloader

    class PairedFlipRot90:
        def __init__(self, loader):
            self.loader = loader

        def __len__(self):
            return len(self.loader)

        def __iter__(self):
            for batch in self.loader:
                batch = list(batch)
                if torch.rand(1).item() < 0.5:
                    batch = [torch.flip(t, dims=[2]) for t in batch]
                k = int(torch.randint(0, 4, (1,)).item())
                yield [torch.rot90(t, k, dims=[2, 3]).contiguous() for t in batch]

    train.train_dataloader = lambda *a, **k: PairedFlipRot90(official_train_dataloader(*a, **k))

    # Best.pkl holds the EMA weights (the per-epoch model.pkl keeps the raw weights).
    class TorchWithEmaSave:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def save(obj, path, *args, **kwargs):
            if os.path.basename(str(path)) == "Best.pkl" and "ema" in state:
                obj = {"model": state["ema"].state_dict()}
            return torch.save(obj, path, *args, **kwargs)

    train.torch = TorchWithEmaSave()


def main():
    variant, rest = _parse_variant()
    for path in (REPO_ROOT, WARMUP_DIR):
        if path not in sys.path:
            sys.path.insert(0, path)

    state = {}
    _apply_common_patches(state)
    if variant == "improved":
        _apply_improved_patches(state)

    sys.argv = [os.path.join(REPO_ROOT, "main.py")] + rest
    runpy.run_path(os.path.join(REPO_ROOT, "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
