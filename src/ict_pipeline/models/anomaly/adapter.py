"""Offline bindings to the pinned Anomalib models and training primitives."""

import json
import pickle
import random
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder

from ...training_storage import guard_training_write
from ..checkpoint import tensor_bytes
from ..contracts import TrainingError
from ..weights import VerifiedWeights, _verified_copy
from .data import Preprocessing

COMPONENTS_DISABLED = dict(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)


class IndexedImageFolder(ImageFolder):
    def __getitem__(self, index: int):
        pixels, label = super().__getitem__(index)
        return pixels, label, index


@contextmanager
def isolated_seed(seed: int, device: str = "cpu"):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [int(device.split(":")[1])] if device.startswith("cuda:") else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def read_weights(path: Path, spec, output: Path) -> dict:
    if not path.is_file():
        raise TrainingError("The pinned local anomaly initialization file is missing.")
    guard_training_write(output, path.stat().st_size)
    with _verified_copy(VerifiedWeights(path, spec, 0), output) as verified:
        try:
            if spec.format == "safetensors":
                from safetensors.torch import load_file
                state = load_file(verified, device="cpu")
            else:
                state = torch.load(verified, map_location="cpu", weights_only=True)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
            raise TrainingError("Cannot read the verified local anomaly tensor state.") from None
    if not isinstance(state, dict) or not state or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
        for key, value in state.items()
    ):
        raise TrainingError("Anomaly initialization must contain finite named tensors.")
    return state


class PatchCore:
    def preprocessing(self, config):
        return Preprocessing(config.image_size, imagenet=True)

    def build(self, config, encoder, weights=None, saved=None):
        from anomalib.models import Patchcore

        module = Patchcore(backbone=encoder, layers=config.feature_layers, pre_trained=False,
                           coreset_sampling_ratio=config.coreset_ratio, num_neighbors=config.neighbors,
                           **COMPONENTS_DISABLED)
        module.model.feature_extractor.requires_grad_(False)
        if weights is not None:
            from timm import create_model

            source = create_model(encoder, pretrained=False)
            source.load_state_dict(weights, strict=True)
            target = module.model.feature_extractor.feature_extractor
            target.load_state_dict({key: weights[key] for key in target.state_dict()}, strict=True)
        if saved is not None:
            module.model.load_state_dict(saved, strict=True)
        return module

    def settings(self, config):
        settings = {"layers": config.feature_layers, "coreset_ratio": config.coreset_ratio, "neighbors": config.neighbors}
        if config.coreset_shard_batches is not None:
            settings["coreset_shard_batches"] = config.coreset_shard_batches
        return settings

    @torch.no_grad()
    def fit(self, module, train, device, budget, progress, *, shard_batches=None):
        model = module.model.train()
        model.feature_extractor.eval()
        progress("PatchCore feature extraction", 0, len(train))
        # Balance contiguous shards so the final shard receives a comparable
        # batch count. The uncapped default keeps the original global coreset.
        shard_count = ceil(len(train) / shard_batches) if shard_batches else 1
        shard_index = 1
        shard_end = ceil(len(train) / shard_count)
        banks = []
        feature_rows = 0
        for index, batch in enumerate(train, 1):
            budget()
            embedding = model(batch["image"].to(device))
            feature_rows += len(embedding)
            if index == 1:
                per_image = tensor_bytes(embedding) // len(batch["image"])
                max_images = min(len(train.dataset), shard_end * train.batch_size)
                # Native sampling stacks the retained embeddings before projection.
                budget(2 * per_image * max_images - tensor_bytes(embedding))
            del embedding
            progress("PatchCore feature extraction", index, len(train))
            if index == shard_end:
                progress("PatchCore coreset fit", shard_index - 1, shard_count)
                shard_rows = sum(len(tensor) for tensor in model.embedding_store)
                if int(shard_rows * module.coreset_sampling_ratio) < 1:
                    raise TrainingError("PatchCore coreset shard is too small. Increase coreset_ratio or shard size.")
                module.fit()
                if shard_count > 1:
                    banks.append(model.memory_bank.cpu())
                    model.memory_bank = model.memory_bank.new_empty((0, model.memory_bank.shape[1]))
                budget()
                progress("PatchCore coreset fit", shard_index, shard_count)
                shard_index += 1
                shard_end = ceil(shard_index * len(train) / shard_count)
        if banks:
            budget(sum(tensor_bytes(bank) for bank in banks))
            model.memory_bank = torch.cat(banks).to(device)
        budget()
        bank = model.memory_bank
        if len(bank) < model.num_neighbors:
            raise TrainingError("PatchCore coreset is too small for the requested neighbors. Increase coreset_ratio or Train size.")
        if bank.ndim != 2 or not torch.isfinite(bank).all():
            raise TrainingError("PatchCore produced an invalid memory bank.")
        return {"feature_rows": feature_rows, "feature_dimensions": bank.shape[1], "memory_bank_size": len(bank),
                "memory_bank_bytes": tensor_bytes(bank),
                "coreset_shards": shard_count,
                "uncompressed_embedding_bytes": feature_rows * bank.shape[1] * bank.element_size()}

    @staticmethod
    def predict(module, images):
        return module.model(images)


class EfficientAD:
    gradient_clip = None

    def preprocessing(self, config):
        return Preprocessing(config.image_size, imagenet=False)

    def build(self, config, encoder, weights=None, saved=None):
        from anomalib.models import EfficientAd

        module = EfficientAd(model_size=config.scale, **COMPONENTS_DISABLED)
        module.model.teacher.requires_grad_(False)
        if weights is not None:
            module.model.teacher.load_state_dict(weights, strict=True)
        if saved is not None:
            module.model.load_state_dict(saved, strict=True)
        return module

    def prepare(self, module, train, budget):
        from anomalib.data import ImageBatch

        def batches():
            for batch in train:
                budget()
                yield ImageBatch(image=batch["image"])

        module.model.teacher.eval()
        statistics = module.teacher_channel_mean_std(batches())
        if not all(torch.isfinite(value).all() for value in statistics.values()) or (statistics["std"] <= 0).any():
            raise TrainingError("EfficientAD Train teacher statistics must be finite with positive channel deviations.")
        module.model.mean_std.update(statistics)
        module.model.mean_std.requires_grad_(False)

    def auxiliary_loader(self, path, config):
        # Same auxiliary preprocessing as EfficientAd.prepare_imagenette_data,
        # with a local-only ImageFolder and no download fallback.
        size = config.image_size
        transform = transforms.Compose([
            transforms.Resize((size * 2, size * 2)), transforms.RandomGrayscale(p=0.3),
            transforms.CenterCrop((size, size)), transforms.ToTensor(),
        ])
        from PIL import Image

        def read_rgb(file):
            with Image.open(file) as image:
                return image.convert("RGB")

        data = IndexedImageFolder(path, transform=transform, loader=read_rgb)
        return torch.utils.data.DataLoader(data, batch_size=1, shuffle=True)

    def optimizer(self, module, steps):
        # The pinned implementation rounds 95% down. A one-step run needs a
        # minimum interval of one, because StepLR cannot use a zero interval.
        module.trainer = SimpleNamespace(max_epochs=-1, max_steps=max(2, steps))
        result = module.configure_optimizers()
        return result["optimizer"], result["lr_scheduler"]

    def loss(self, module, images, step, auxiliary):
        module.model.teacher.eval()
        parts = module.model(images, batch_imagenet=auxiliary)
        return sum(parts), dict(zip(("student_teacher", "autoencoder", "student_autoencoder"), parts, strict=True))

    def settings(self, config):
        return {"teacher_channels": 384, "padding": False, "pad_maps": True,
                "teacher_statistics": "eligible Train only", "map_quantile_normalization": False,
                "auxiliary_transform": "resize double, grayscale p=0.3, center crop, RGB [0,1]"}

    @staticmethod
    def predict(module, images):
        return module.model(images, normalize=False)


class Dinomaly:
    gradient_clip = 0.1

    def preprocessing(self, config):
        return Preprocessing(config.image_size, imagenet=True)

    def build(self, config, encoder, weights=None, saved=None):
        from anomalib.models import Dinomaly as OfficialDinomaly

        architecture = encoder.split(".")[0]
        if saved is not None:
            prefix = "encoder.feature_extractor."
            weights = {key.removeprefix(prefix): value for key, value in saved.items() if key.startswith(prefix)}
            if not weights:
                raise TrainingError("Dinomaly artifact lacks its frozen encoder state.")
        if weights is None:
            from timm import create_model

            weights = create_model(encoder, pretrained=False, num_classes=0).state_dict()
        # Anomalib 2.6.2 hardcodes pre_trained=True. timm's local-dir source
        # resolves exclusively from this private verified tensor bundle.
        with TemporaryDirectory(prefix=f"ict-dinomaly-{config.scale}-") as directory:
            bundle = Path(directory)
            guard_training_write(bundle, tensor_bytes(weights))
            (bundle / "config.json").write_text(json.dumps({
                "architecture": architecture, "pretrained_cfg": {
                    "input_size": [3, 518, 518], "num_classes": 0, "first_conv": "patch_embed.proj",
                },
            }), encoding="ascii")
            torch.save(weights, bundle / "pytorch_model.bin")
            module = OfficialDinomaly(encoder_name=f"local-dir:{bundle.as_posix()}", **COMPONENTS_DISABLED)
        if saved is not None:
            module.model.load_state_dict(saved, strict=True)
        return module

    def optimizer(self, module, steps):
        module.trainer = SimpleNamespace(max_epochs=-1, max_steps=steps)
        optimizers, schedulers = module.configure_optimizers()
        return optimizers[0], schedulers[0]

    def loss(self, module, images, step, auxiliary):
        return module.model(images, global_step=step), {}

    def settings(self, config):
        return {"patch_size": 14, "feature_layers": list(range(2, 10)), "decoder_depth": 8,
                "fuse_layers": [[0, 1, 2, 3], [4, 5, 6, 7]], "bottleneck_dropout": 0.2,
                "gradient_clip": self.gradient_clip}

    @staticmethod
    def predict(module, images):
        return module.model(images)
