"""TorchVision ResNet50-FPN V2 with its native losses and image transform."""

from itertools import islice
from math import cos, pi
from pathlib import Path
from urllib.parse import urlsplit

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import pil_to_tensor

from ...config.settings import is_filesystem_path
from ...training_storage import guard_training_write
from ..coco import FasterRCNNAdapter
from ..contracts import TrainingError
from ..weights import VerifiedWeights, _verified_copy
from .data import read_rgb


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return pil_to_tensor(read_rgb(row)).float().div_(255), {
            "boxes": torch.tensor([target.xyxy for target in row.targets], dtype=torch.float32),
            "labels": torch.tensor([target.category_index + 1 for target in row.targets], dtype=torch.long),
            "image_id": torch.tensor(index, dtype=torch.long),
        }


def collate(batch):
    return tuple(zip(*batch, strict=True))


class FasterRCNN:
    resize = "aspect_ratio"

    @staticmethod
    def preprocessing(config):
        return {"resize": "aspect_ratio", "size": config.image_size, "pad_stride": 32,
                "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                "class_offset": 1, "background_class": 0}

    @staticmethod
    def _model(size, classes):
        return fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, num_classes=classes, min_size=size, max_size=size,
            box_score_thresh=0.001,
        )

    def build(self, config, device):
        return self._model(config.image_size, len(config.classes) + 1).to(device).eval()

    state_model = staticmethod(lambda model: model)

    def predict(self, model, image, config, device, score):
        model.eval()
        pixels = pil_to_tensor(image).to(device, dtype=torch.float32).div_(255)
        resized = input_size = None

        def record_size(_transform, _inputs, outputs):
            nonlocal resized, input_size
            resized = tuple(reversed(outputs[0].image_sizes[0]))
            input_size = tuple(reversed(outputs[0].tensors.shape[-2:]))

        hook = model.transform.register_forward_hook(record_size)
        try:
            result = model([pixels])[0]
        finally:
            hook.remove()
        rows = zip(result["boxes"].tolist(), (result["labels"] - 1).tolist(), result["scores"].tolist())
        return rows, resized, input_size, (0, 0)

    def _initialize(self, training):
        cfg, spec = training.request.config, training.request.config.checkpoint
        if spec is None or training.resume:
            return self.build(cfg, training.device)
        model_record = training.metadata["model"]
        if (spec.architecture != model_record["architecture"] or spec.library_version != model_record["backend_version"]
                or spec.source_classes not in (None, 91) or not is_filesystem_path(spec.source)):
            raise TrainingError("Faster R-CNN V2 initialization requires the registered TorchVision COCO layout.")
        origin = urlsplit(spec.origin)
        if "://" in spec.origin and (origin.scheme != "https" or not origin.hostname or origin.username is not None):
            raise TrainingError("Use a provider identifier or a public HTTPS checkpoint origin without credentials.")
        source = Path(spec.source)
        if source.drive and not source.is_absolute():
            raise TrainingError("Use a checkpoint path independent of the current drive directory.")
        source = (training.request.profile_directory / source).resolve()
        training.request.credentials.protect_path(str(source), "Resolved detection weight path")
        if not source.is_file():
            raise TrainingError("The pinned Faster R-CNN V2 checkpoint is missing from the local cache.")
        guard_training_write(training.store.directory, source.stat().st_size)
        weights = VerifiedWeights(source, spec, 91)
        model = self._model(cfg.image_size, 91)
        with _verified_copy(weights, training.store.directory) as path:
            if spec.format == "safetensors":
                from safetensors.torch import load_file

                state = load_file(path)
            else:
                state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features, len(cfg.classes) + 1,
        )
        return model.to(training.device)

    def train(self, training):
        cfg, resources = training.request.config, training.request.resources
        model = self._initialize(training)
        opt_name = cfg.optimizer or "SGD"
        lr = cfg.lr if cfg.lr is not None else 0.005
        decay = cfg.weight_decay if cfg.weight_decay is not None else 0.0005
        options = {"momentum": 0.9} if opt_name == "SGD" else {}
        optimizer = getattr(torch.optim, opt_name)(model.parameters(), lr=lr, weight_decay=decay, **options)

        def multiplier(epoch):
            if epoch < cfg.warmup_epochs:
                return (epoch + 1) / cfg.warmup_epochs
            if cfg.scheduler == "cosine":
                return (1 + cos(pi * (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs))) / 2
            return 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        scaler = torch.amp.GradScaler("cuda", enabled=training.precision == "fp16")
        dtype = torch.bfloat16 if training.precision == "bf16" else torch.float16
        start = 0
        if training.resume:
            state = training.resume["training_state"]
            try:
                start = training.resume["epoch"]
                model.load_state_dict(training.resume["model"], strict=True)
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                scaler.load_state_dict(state["scaler"])
            except (KeyError, TypeError, ValueError, RuntimeError):
                raise TrainingError("Faster R-CNN V2 Resume requires compatible optimizer, scheduler and scaler state.") from None
        training.metadata["effective_training"] = {
            "optimizer": opt_name, "lr": lr, "weight_decay": decay, **options,
            "scheduler": cfg.scheduler or "constant", "warmup_epochs": cfg.warmup_epochs,
            "augmentation": {}, "resume": "model, optimizer, scheduler, AMP scaler; RNG reseeded per epoch",
        }
        training.write()
        generator = torch.Generator()
        settings = {"batch_size": resources.batch_size, "num_workers": resources.workers, "collate_fn": collate}
        train = DataLoader(Images(training.cohort.train), shuffle=True, generator=generator, **settings)
        val = DataLoader(Images(training.cohort.validation), **settings)

        def loss(batch):
            images, targets = batch
            with torch.autocast(torch.device(training.device).type, dtype=dtype, enabled=training.precision != "fp32"):
                terms = model([image.to(training.device) for image in images], [
                    {key: value.to(training.device) for key, value in target.items()} for target in targets
                ])
                value = sum(terms.values())
            if value.ndim != 0 or not value.isfinite().item():
                raise TrainingError("Faster R-CNN V2 produced an invalid loss.")
            return value

        for epoch in range(start + 1, training.end_epoch + 1):
            seed = (cfg.seed + epoch) % 2**32
            torch.manual_seed(seed)
            generator.manual_seed(seed)
            model.train()
            running, steps = 0.0, 0
            batches = iter(train)
            while microbatches := list(islice(batches, resources.gradient_accumulation)):
                optimizer.zero_grad(set_to_none=True)
                size = sum(len(batch[0]) for batch in microbatches)
                for batch in microbatches:
                    training.check_budget()
                    value = loss(batch) * len(batch[0])
                    scaler.scale(value / size).backward()
                    running += value.detach().item()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.get_total_norm(p.grad for p in model.parameters() if p.grad is not None)
                if not norm.isfinite().item():
                    raise TrainingError("Faster R-CNN V2 produced non-finite gradients. Try fp32 or a lower learning rate.")
                scaler.step(optimizer)
                scaler.update()
                steps += 1
            scheduler.step()
            FasterRCNNAdapter.validation_mode(self, model)
            torch.manual_seed(cfg.seed)
            validation = 0.0
            with torch.no_grad():
                for batch in val:
                    training.check_budget()
                    validation += loss(batch).item() * len(batch[0])
            state = {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict()}
            if training.record_epoch(
                self, model, epoch, train_loss=running / len(train.dataset), optimizer_steps=steps, state=state,
                validation_loss=validation / len(val.dataset),
            ):
                break
