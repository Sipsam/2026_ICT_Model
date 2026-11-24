"""Optimize and validate ROI classifiers with sample-correct accumulation."""

from collections import Counter
from collections.abc import Callable
from math import cos, isfinite, pi

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ...config.settings import ResourceSettings
from ...data.prepared_dataset import CLASSIFICATION_CLASSES, ClassificationSample
from ..contracts import Progress, TrainingError
from .adapter import Classifier, logits
from .config import ClassificationConfig
from .data import CropDataset
from .metrics import summarize


def class_weights(rows: tuple[ClassificationSample, ...], device: str) -> Tensor:
    counts = Counter(row.class_index for row in rows)
    return torch.tensor(
        [len(rows) / (len(counts) * counts[i]) if i in counts else 0 for i in range(len(CLASSIFICATION_CLASSES))],
        dtype=torch.float32, device=device,
    )


def make_optimizer(classifier: Classifier, config: ClassificationConfig) -> torch.optim.Optimizer:
    parameters = [p for p in classifier.model.parameters() if p.requires_grad]
    if config.backbone_lr is not None:
        head = list(classifier.head.parameters())
        head_ids = {id(p) for p in head}
        parameters = [
            {"params": [p for p in parameters if id(p) not in head_ids], "lr": config.backbone_lr},
            {"params": head, "lr": config.lr},
        ]
    klass = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam, "SGD": torch.optim.SGD}[config.optimizer]
    return klass(parameters, lr=config.lr, weight_decay=config.weight_decay)


def make_scheduler(optimizer: torch.optim.Optimizer, config: ClassificationConfig) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(epoch: int) -> float:
        if epoch < config.warmup_epochs:
            return (epoch + 1) / config.warmup_epochs
        if config.scheduler == "constant":
            return 1.0
        decay = (epoch - config.warmup_epochs) / (config.epochs - config.warmup_epochs)
        return (1 + cos(pi * decay)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def loader(dataset: CropDataset, resources: ResourceSettings, seed: int, *, train: bool) -> DataLoader:
    return DataLoader(
        dataset, batch_size=resources.batch_size, shuffle=train, num_workers=resources.workers,
        generator=torch.Generator().manual_seed(seed),
    )


def _amp(device: str, precision: str):
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    return torch.autocast(torch.device(device).type, enabled=dtype is not None, dtype=dtype)


def train_epoch(
    classifier: Classifier, batches: DataLoader, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
    weights: Tensor | None, device: str, precision: str, accumulation: int,
    progress: Progress, check_budget: Callable[[], None],
) -> tuple[float, int]:
    classifier.train_mode()
    optimizer.zero_grad(set_to_none=True)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    loss_total, sample_weight, window_weight = 0.0, 0.0, 0.0
    steps = 0
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    progress("classification train batches", 0, len(batches))
    for index, batch in enumerate(batches, start=1):
        check_budget()
        images, targets = batch["image"].to(device), batch["target"].to(device)
        with _amp(device, precision):
            loss = criterion(logits(classifier.model, images), targets)
        value = loss.item()
        if not isfinite(value):
            raise TrainingError("Training loss is non-finite.")
        effective_weight = float(len(targets)) if weights is None else weights[targets].sum().item()
        loss_total += value
        sample_weight += effective_weight
        window_weight += effective_weight
        scaler.scale(loss).backward()
        if index % accumulation == 0 or index == len(batches):
            scaler.unscale_(optimizer)
            if window_weight <= 0 or any(p.grad is None for p in parameters):
                raise TrainingError("A classifier update did not produce gradients for its trainable parameters.")
            for parameter in parameters:
                parameter.grad.div_(window_weight)
            try:
                nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
            except RuntimeError:
                raise TrainingError("Classification gradients are non-finite.") from None
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            window_weight = 0.0
            steps += 1
        check_budget()
        progress("classification train batches", index, len(batches))
    return loss_total / sample_weight, steps


@torch.inference_mode()
def validate_epoch(
    model: nn.Module, batches: DataLoader, device: str, precision: str,
    progress: Progress, check_budget: Callable[[], None],
) -> dict:
    model.eval()
    count = len(CLASSIFICATION_CLASSES)
    confusion = torch.zeros((count, count), dtype=torch.int64)
    total_loss, total_samples = 0.0, 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    progress("classification validation batches", 0, len(batches))
    for index, batch in enumerate(batches, start=1):
        check_budget()
        images, targets = batch["image"].to(device), batch["target"].to(device)
        with _amp(device, precision):
            output = logits(model, images)
            loss = criterion(output, targets).item()
        if not isfinite(loss):
            raise TrainingError("Validation loss is non-finite.")
        encoded = targets.cpu() * count + output.argmax(dim=1).cpu()
        confusion += torch.bincount(encoded, minlength=count * count).reshape(count, count)
        total_loss += loss
        total_samples += len(targets)
        progress("classification validation batches", index, len(batches))
    return summarize(confusion.tolist(), total_loss / total_samples)
