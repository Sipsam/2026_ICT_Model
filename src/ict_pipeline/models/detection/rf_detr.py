"""RF-DETR's official Lightning model, COCO loader and detection postprocessor."""

from math import isfinite
from numbers import Real

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import normalize, pil_to_tensor, resize

from ...evaluation.development_protocol import exposure_record
from ...training_storage import guard_training_write
from ..checkpoint import tensor_bytes
from ..contracts import TrainingError

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
POSITION_EMBEDDINGS = "backbone.0.encoder.encoder.embeddings.position_embeddings"


def resize_pretrained_grid(state, source_grid: int, target_grid: int) -> None:
    if source_grid == target_grid:
        return
    from rfdetr.models.weights import interpolate_position_embeddings

    embeddings = state.get(POSITION_EMBEDDINGS)
    if (not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3
            or embeddings.shape[:2] != (1, source_grid ** 2 + 1)
            or not embeddings.is_floating_point() or not embeddings.isfinite().all()):
        raise TrainingError("RF-DETR positional embeddings do not match the selected scale's official grid.")
    resized = {POSITION_EMBEDDINGS: embeddings}
    interpolate_position_embeddings(resized, target_grid)
    state.update(resized)


class RFDETR:
    resize = "stretch"

    @staticmethod
    def preprocessing(config):
        return {"resize": "stretch", "size": config.image_size, "mean": list(MEAN), "std": list(STD),
                "coco_category_offset": 1, "foreground_offset": 0,
                "no_object_slot": len(config.classes), "interpolation": "bilinear antialias"}

    @staticmethod
    def model_config(config, device):
        from rfdetr import config as rf_config

        factory = getattr(rf_config, f"RFDETR{config.scale}Config")
        fields = factory.model_fields
        divisor = fields["patch_size"].default * fields["num_windows"].default
        if config.image_size % divisor:
            raise TrainingError(f"RF-DETR {config.scale} requires image_size divisible by {divisor}.")
        return factory(pretrain_weights=None, num_classes=len(config.classes), resolution=config.image_size, device=device)

    def build(self, config, device):
        precision = torch.get_float32_matmul_precision()
        try:
            from rfdetr.config import TrainConfig
            from rfdetr.training import RFDETRModelModule
        finally:
            torch.set_float32_matmul_precision(precision)

        return RFDETRModelModule(
            self.model_config(config, device), TrainConfig(dataset_dir=".", use_ema=False),
            load_encoder_weights=False,
        ).to(device).eval()

    def _initialize(self, training, target=None):
        from .initialization import trained_state, transfer

        cfg = training.request.config
        if target is None:
            target = self.build(cfg, "cpu")
        if cfg.checkpoint and not training.resume:
            from rfdetr.config import TrainConfig
            from rfdetr.training import RFDETRModelModule

            state = trained_state(training, 91)
            source_cfg = self.model_config(cfg, "cpu")
            if cfg.scale in ("Medium", "Large"):
                native_grid = type(source_cfg).model_fields["positional_encoding_size"].default
                resize_pretrained_grid(state, native_grid, source_cfg.positional_encoding_size)
            source_cfg.num_classes = 90
            source = RFDETRModelModule(source_cfg, TrainConfig(dataset_dir=".", use_ema=False),
                                        load_encoder_weights=False)
            # Detection checkpoints published before keypoint support omit this empty schema buffer.
            default_buffers = ("_kp_active_mask",) if not source_cfg.use_grouppose_keypoints else ()
            transfer(state, source.model, target.model,
                     ("class_embed.", "transformer.enc_out_class_embed."), training.metadata,
                     default_buffers=default_buffers)
        return target

    @staticmethod
    def state_model(module):
        return module.model

    @staticmethod
    def predict(module, image, config, device, score):
        model = module.model
        size = config.image_size
        pixels = pil_to_tensor(image).to(device, dtype=torch.float32).div_(255)
        pixels = resize(pixels, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True)
        pixels = normalize(pixels, MEAN, STD).unsqueeze(0)
        output = model.eval()(pixels)
        logits, boxes = output["pred_logits"], output["pred_boxes"]
        if (logits.ndim != 3 or logits.shape[-1] != len(config.classes) + 1
                or not logits.isfinite().all() or not boxes.isfinite().all()):
            raise TrainingError("RF-DETR produced an invalid detection tensor.")
        # Remove the unused no-object slot before the native top-k selection.
        output = {"pred_logits": logits[..., :len(config.classes)], "pred_boxes": boxes}
        sizes = torch.tensor([[image.height, image.width]], device=device)
        prediction = module.postprocess(output, sizes, score_threshold=score)[0]
        rows = zip(prediction["boxes"].tolist(), prediction["labels"].tolist(), prediction["scores"].tolist())
        return rows, (size, size), (size, size), (0, 0)

    def train(self, training):
        previous = torch.get_float32_matmul_precision()
        try:
            from pytorch_lightning.callbacks import ModelCheckpoint
            from rfdetr.config import TrainConfig
            from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
        finally:
            torch.set_float32_matmul_precision(previous)

        cfg, resources = training.request.config, training.request.resources
        output = training.store.directory / "rfdetr"
        output.mkdir()
        options = {
            "dataset_dir": str(training.dataset_directory), "output_dir": str(output), "dataset_file": "roboflow",
            "epochs": cfg.epochs, "batch_size": resources.batch_size, "grad_accum_steps": resources.gradient_accumulation,
            "num_workers": resources.workers, "seed": cfg.seed, "amp_dtype": None if training.precision == "fp32" else training.precision,
            "optimizer": "adamw", "lr": cfg.lr if cfg.lr is not None else 0.0001,
            "weight_decay": cfg.weight_decay if cfg.weight_decay is not None else 0.0001, "warmup_epochs": cfg.warmup_epochs,
            "lr_scheduler": "cosine" if cfg.scheduler == "cosine" else "step",
            "lr_scheduler_kwargs": {"lr_drop": cfg.epochs + 1} if cfg.scheduler != "cosine" else {},
            "use_ema": False, "run_test": False, "early_stopping": False, "tensorboard": False, "progress_bar": None,
            "compute_val_loss": True, "scale_jitter": False, "multi_scale": "off", "expanded_scales": False,
            "square_resize_div_64": True, "aug_config": {}, "augmentation_backend": "torchvision",
        }
        model_cfg = self.model_config(cfg, training.device)
        official = TrainConfig(**options)
        module = RFDETRModelModule(model_cfg, official, load_encoder_weights=False)
        self._initialize(training, module)
        data = RFDETRDataModule(model_cfg, official)
        adapter = self
        pinned = training.request.protocol_identity is not None
        train_rows, selection_rows = training.cohort.train, training.cohort.validation

        class Monitor(ModelCheckpoint):
            start_step = 0

            def on_fit_start(self, trainer, pl_module):
                if pinned:
                    for native, rows in ((data._dataset_train, train_rows), (data._dataset_val, selection_rows)):
                        expected = [(row.image_id, len(row.targets)) for row in rows]
                        actual = [(native.coco.imgs[key]["source_image_id"], len(native.coco.imgToAnns[key]))
                                  for key in native.ids]
                        if actual != expected:
                            raise TrainingError("RF-DETR native COCO population differs from the reserved input.")

            def on_train_epoch_start(self, trainer, pl_module):
                self.start_step = trainer.global_step
                self.train_ids = set()

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                training.check_budget()
                if pinned:
                    self.train_ids.update(self.batch_ids(batch, train_rows))

            @staticmethod
            def batch_ids(batch, rows):
                ids = {int(target["image_id"].item()) for target in batch[1]}
                if any(not 1 <= key <= len(rows) for key in ids):
                    raise TrainingError("RF-DETR batch contains an image outside its reserved input.")
                return ids

            def on_validation_epoch_start(self, trainer, pl_module):
                self.selection_ids = set()

            def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
                if pinned:
                    self.selection_ids.update(self.batch_ids(batch, selection_rows))

            def on_validation_epoch_end(self, trainer, pl_module):
                if pinned and self.selection_ids != set(range(1, len(selection_rows) + 1)):
                    raise TrainingError("RF-DETR Validation did not cover the reserved Selection input.")

            def on_before_backward(self, trainer, pl_module, loss):
                if not loss.isfinite().all().item():
                    raise TrainingError("RF-DETR produced a non-finite training loss.")

            def on_before_optimizer_step(self, trainer, pl_module, optimizer):
                norm = torch.nn.utils.get_total_norm(p.grad for p in pl_module.parameters() if p.grad is not None)
                if not norm.isfinite().item():
                    raise TrainingError("RF-DETR produced non-finite gradients. Review precision and learning rate.")

            def on_train_epoch_end(self, trainer, pl_module):
                # Lightning's checkpoint callback runs after the other epoch-end hooks.
                # Keep native loop/optimizer/scheduler state and publish only safe tensors and primitives.
                training.check_budget()
                pending = output / "epoch.ckpt"
                size = tensor_bytes(pl_module.state_dict()) + sum(
                    tensor_bytes(optimizer.state) for optimizer in trainer.optimizers
                )
                guard_training_write(output, size)
                try:
                    trainer.save_checkpoint(pending)
                    native = torch.load(pending, map_location="cpu", weights_only=True)
                finally:
                    pending.unlink(missing_ok=True)
                if not native.get("optimizer_states") or not native.get("lr_schedulers"):
                    raise TrainingError("RF-DETR did not produce a full Lightning training checkpoint.")
                metrics = {}
                for key, value in trainer.callback_metrics.items():
                    number = value.item() if isinstance(value, torch.Tensor) and value.numel() == 1 else value
                    if isinstance(number, Real) and isfinite(number):
                        metrics[key] = float(number)
                epoch = trainer.current_epoch + 1
                was_training = pl_module.model.training
                backend_train = exposure_record(
                    target.source for key in self.train_ids for target in train_rows[key - 1].targets
                ) if pinned else None
                try:
                    stopped = training.record_epoch(
                        adapter, pl_module, epoch, train_loss=float(trainer.callback_metrics["train/loss"]),
                        optimizer_steps=trainer.global_step - self.start_step,
                        validation_loss=float(trainer.callback_metrics["val/loss"]), backend_metrics=metrics,
                        state={"lightning": native},
                        backend_train_exposure=backend_train,
                    )
                finally:
                    pl_module.model.train(was_training)
                trainer.should_stop |= stopped or epoch >= training.end_epoch

        devices = [int(training.device.split(":")[1])] if training.device.startswith("cuda:") else 1
        accelerator = "cpu" if training.device == "cpu" else "gpu"
        last = Monitor(dirpath=output, save_top_k=0, save_last=False, save_on_train_epoch_end=True)
        resume_file = output / "resume.ckpt"
        try:
            trainer = build_trainer(
                official, model_cfg, accelerator=accelerator, devices=devices, include_training_callbacks=False,
                extra_callbacks=[last], enable_checkpointing=True, enable_model_summary=False,
                num_sanity_val_steps=0, logger=False,
            )
            torch.set_float32_matmul_precision(previous)
            training.metadata["effective_training"] = {
                "arguments": official.model_dump(mode="json"), "architecture": model_cfg.model_dump(mode="json"),
                "accelerator": accelerator, "devices": devices, "precision": trainer.precision,
                "validation": "official COCO metrics and ICT selection on base model",
                "resume": "native Lightning model, optimizer, scheduler, loop and precision state; no RNG state",
            }
            training.write()
            if training.resume:
                native = training.resume["training_state"].get("lightning")
                if (not isinstance(native, dict) or native.get("epoch") != training.resume["epoch"] - 1
                        or not native.get("optimizer_states") or not native.get("lr_schedulers")):
                    raise TrainingError("RF-DETR Resume requires native Lightning epoch and optimizer/scheduler state.")
                guard_training_write(output, training.metadata["checkpoints"]["last"]["bytes"])
                torch.save(native, resume_file)
            trainer.fit(module, datamodule=data, ckpt_path=resume_file if training.resume else None, weights_only=True)
        finally:
            resume_file.unlink(missing_ok=True)
            torch.set_float32_matmul_precision(previous)
