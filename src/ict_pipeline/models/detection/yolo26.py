"""Official YOLO26 end-to-end training and read-only PreparedDataset inputs."""

import os
from math import isfinite
from numbers import Real
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from ..contracts import TrainingError
from .data import read_rgb, yolo_rows


def load_backend() -> None:
    with patch.dict(os.environ, {"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"}):
        from ultralytics.utils import patches

    # The pinned backend patches PIL to auto-install HEIF support on decode errors.
    # ICT reads its own images and keeps Pillow and tensor checkpoint I/O independent.
    if Image.open is patches.image_open:
        Image.open = patches._image_open
    if torch.save is patches.torch_save:
        torch.save = patches._torch_save


class YOLO26:
    resize = "letterbox"

    @staticmethod
    def architecture(config):
        from ultralytics.utils import ROOT

        return str(ROOT / "cfg" / "models" / "26" / f"yolo26{config.scale}.yaml")

    @staticmethod
    def preprocessing(config):
        return {"resize": "letterbox", "size": config.image_size, "pad_stride": 32,
                "padding_value": 114, "pixel_range": [0, 1], "class_offset": 0,
                "inference_head": "one-to-one (NMS-free)", "max_det": 300}

    def build(self, config, device, *, source_classes=None):
        load_backend()
        from ultralytics.nn.tasks import DetectionModel, yaml_model_load

        definition = yaml_model_load(self.architecture(config))
        definition["nc"] = source_classes or len(config.classes)
        model = DetectionModel(definition, verbose=False)
        model.end2end = True
        if not model.end2end or model.yaml["scale"] != config.scale:
            raise TrainingError("Ultralytics did not initialize the selected YOLO26 end-to-end architecture.")
        return model.to(device).eval()

    def _initialize(self, training):
        from .initialization import trained_state, transfer

        cfg = training.request.config
        model = self.build(cfg, "cpu")
        if cfg.checkpoint and not training.resume:
            state = trained_state(training, 80)
            source = self.build(cfg, "cpu", source_classes=80)
            head = f"model.{len(model.model) - 1}."
            transfer(state, source, model, (head + "cv3.", head + "one2one_cv3."), training.metadata)
        return model.to(training.device)

    state_model = staticmethod(lambda model: model)

    def predict(self, model, image, config, device, score):
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils.ops import scale_boxes

        if not model.end2end:
            raise TrainingError("YOLO26 prediction requires the official one-to-one head.")
        data = LetterBox((config.image_size,) * 2)(image=np.asarray(image))
        tensor = torch.from_numpy(data.transpose(2, 0, 1).copy()).to(device, dtype=torch.float32).div_(255)
        output, _ = model.eval()(tensor.unsqueeze(0))
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[-1] != 6 or not output.isfinite().all():
            raise TrainingError("The YOLO26 end-to-end head did not return finite xyxy/score/class rows.")
        candidates = output[0]
        # The native head can emit inverted distances during early training.
        positive_area = (candidates[:, 2:4] > candidates[:, :2]).all(dim=1)
        detected = candidates[positive_area & (candidates[:, 4] >= score)]
        boxes = scale_boxes(data.shape[:2], detected[:, :4].clone(), (image.height, image.width))
        rows = zip(boxes.tolist(), detected[:, 5].tolist(), detected[:, 4].tolist())
        w, h = data.shape[1], data.shape[0]
        gain = min(w / image.width, h / image.height)
        resized = max(round(image.width * gain), 1), max(round(image.height * gain), 1)
        pad = tuple(round((dim - res) / 2 - 0.1) for dim, res in zip((w, h), resized, strict=True))
        return rows, resized, (w, h), pad

    def train(self, training):
        cfg, resources = training.request.config, training.request.resources
        directory = training.store.directory / "ultralytics"
        directory.mkdir()
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": str(directory), "YOLO_AUTOINSTALL": "false",
                                     "YOLO_OFFLINE": "true"}):
            self._train(training, cfg, resources, directory)

    def _train(self, training, cfg, resources, directory):
        load_backend()
        from ultralytics.engine import trainer as engine
        from ultralytics.models.yolo.detect import DetectionTrainer

        if engine.RANK != -1:
            raise TrainingError("Use ICT detection training outside a distributed launcher.")
        adapter = self
        rows = {"train": training.cohort.train, "val": training.cohort.validation}
        data = {"train": "train", "val": "val", "names": dict(enumerate(cfg.classes)),
                "nc": len(cfg.classes), "channels": 3}
        device = torch.device(training.device)

        class Trainer(DetectionTrainer):
            steps = 0
            loss_total = 0.0
            batches = 0

            def get_dataset(self):
                return data

            def build_dataset(self, img_path, mode="train", batch=None):
                dataset = __getattr__("NativeYOLODataset")(
                    rows[mode], batch, self.args, data, max(int(self.stride), 32),
                )
                if training.request.protocol_identity is not None and (
                    dataset.im_files != [str(row.image) for row in rows[mode]]
                    or [len(label["cls"]) for label in dataset.labels] != [len(row.targets) for row in rows[mode]]
                ):
                    raise TrainingError("YOLO native dataset differs from the reserved input.")
                return dataset

            def get_model(self, cfg=None, weights=None, verbose=True):
                return adapter._initialize(training)

            def resume_training(self, checkpoint):
                if training.resume is None:
                    return
                state = training.resume["training_state"]
                try:
                    self.model.load_state_dict(state["base"], strict=True)
                    self.ema.ema.load_state_dict(training.resume["model"], strict=True)
                    self.ema.updates = state["ema_updates"]
                    self.optimizer.load_state_dict(state["optimizer"])
                    self.scaler.load_state_dict(state["scaler"])
                    self.scheduler.load_state_dict(state["scheduler"])
                    self.model.criterion = self.model.init_criterion()
                    self.model.criterion.updates = state["loss_updates"] - 1
                    self.model.criterion.update()
                    self.best_fitness = state["best_fitness"]
                    self.stopper.best_fitness = state["stopper_fitness"]
                    self.stopper.best_epoch = state["stopper_epoch"]
                    self.start_epoch = training.resume["epoch"]
                except (KeyError, TypeError, ValueError, RuntimeError):
                    raise TrainingError("YOLO26 Resume requires compatible training, EMA and optimizer state.") from None

            def optimizer_step(self):
                # Check scaled gradients before the official optimizer unscales and clips them.
                norm = torch.nn.utils.get_total_norm(p.grad for p in self.model.parameters() if p.grad is not None)
                if not norm.isfinite().item():
                    raise TrainingError("YOLO26 produced non-finite gradients. Review precision and learning rate.")
                super().optimizer_step()
                self.steps += 1

            def save_model(self):
                return False  # ICT publishes state dictionaries instead of serialized model objects.

            def final_eval(self):
                pass  # Epoch Validation and ICT selection have already run.

        args = {
            "project": str(directory), "name": "training", "exist_ok": True, "model": self.architecture(cfg),
            "data": "prepared_detection_view", "imgsz": cfg.image_size, "seed": cfg.seed, "device": training.device,
            "amp": "bf16" if training.precision == "bf16" else False,
            "epochs": cfg.epochs, "batch": resources.batch_size, "workers": resources.workers,
            "nbs": resources.batch_size * resources.gradient_accumulation, "warmup_epochs": cfg.warmup_epochs,
            "optimizer": cfg.optimizer or "SGD", "lr0": cfg.lr if cfg.lr is not None else 0.01,
            "weight_decay": cfg.weight_decay if cfg.weight_decay is not None else 0.0005,
            "cos_lr": cfg.scheduler == "cosine", "lrf": 0.01 if cfg.scheduler == "cosine" else 1.0,
            "pretrained": False, "save": False, "plots": False, "val": True, "patience": 0,
            "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0, "close_mosaic": 0,
            "scale": 0.0, "translate": 0.0, "fliplr": 0.0, "flipud": 0.0,
            "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
            "rect": False, "cache": False, "nms": False,
        }

        def budget(trainer):
            training.check_budget()

        def check_batch(trainer):
            if not trainer.loss.isfinite().all().item():
                raise TrainingError("YOLO26 produced non-finite training loss.")
            trainer.loss_total += trainer.loss.detach().item()
            trainer.batches += 1

        def configure_workers(trainer):
            trainer.args.workers = resources.workers

        def effective(trainer):
            training.metadata["effective_training"] = {
                "arguments": vars(trainer.args).copy(), "actual_workers": trainer.train_loader.num_workers,
                "accumulation": "Ultralytics nominal batch size, with native warmup behavior",
                "validation": "official end-to-end head; ICT selection on EMA independently of backend fitness",
                "resume": "base model, EMA, optimizer, scaler, epoch, LR and loss schedules; no RNG state",
            }
            training.write()

        def epoch_end(trainer):
            stats = {key: float(value) for key, value in trainer.metrics.items()
                     if isinstance(value, Real) and isfinite(value)}
            losses = {key: value for key, value in stats.items() if key.startswith("val/") and key.endswith("_loss")}
            epoch = trainer.epoch + 1
            state = {
                "base": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                "ema_updates": trainer.ema.updates, "scaler": trainer.scaler.state_dict(),
                "scheduler": trainer.scheduler.state_dict(), "loss_updates": trainer.model.criterion.updates,
                "best_fitness": trainer.best_fitness, "stopper_fitness": trainer.stopper.best_fitness,
                "stopper_epoch": trainer.stopper.best_epoch,
            } if resources.gradient_accumulation == 1 else None
            stopped = training.record_epoch(
                self, trainer.ema.ema, epoch, train_loss=trainer.loss_total / trainer.batches,
                optimizer_steps=trainer.steps, validation_loss=sum(losses.values()) if losses else None,
                backend_metrics=stats, state=state,
            )
            trainer.steps = 0
            trainer.loss_total = 0.0
            trainer.batches = 0
            trainer.stop |= stopped or epoch >= training.end_epoch

        with (patch.object(engine, "select_device", return_value=device),
              patch.object(engine.callbacks, "add_integration_callbacks", return_value=None)):
            callbacks = engine.callbacks.get_default_callbacks()
            callbacks["on_pretrain_routine_start"].append(configure_workers)
            callbacks["on_pretrain_routine_end"].append(effective)
            callbacks["on_train_batch_start"].append(budget)
            callbacks["on_train_batch_end"].append(check_batch)
            callbacks["on_fit_epoch_end"].append(epoch_end)
            trainer = Trainer(overrides=args, _callbacks=callbacks)
            trainer.train()


class PreparedYOLODataset:
    """Mixin that supplies native YOLO labels without scanning or repairing source files."""

    def __init__(self, rows, batch, hyp, data, stride):
        self.row_by_path = {str(row.image): row for row in rows}
        super().__init__(
            img_path="prepared_detection_view", imgsz=hyp.imgsz, batch_size=batch,
            augment=False, hyp=hyp, rect=False, stride=stride, pad=0.0, task="detect", data=data, cache=False,
        )

    def get_img_files(self, img_path):
        return list(self.row_by_path)

    def get_labels(self):
        labels = []
        for path, row in self.row_by_path.items():
            targets = yolo_rows(row)
            labels.append({
                "im_file": path, "shape": row.size[::-1],
                "cls": np.array([[category] for category, _ in targets], dtype=np.float32),
                "bboxes": np.array([box for _, box in targets], dtype=np.float32),
                "segments": [], "keypoints": None, "normalized": True, "bbox_format": "xywh",
            })
        return labels

    def _load_source(self, index):
        row = self.row_by_path[self.im_files[index]]
        return np.array(read_rgb(row))[:, :, ::-1].copy()


def __getattr__(name):
    # The lazy top-level name lets Windows DataLoader workers unpickle this dataset.
    if name != "NativeYOLODataset":
        raise AttributeError(name)
    if name in globals():
        return globals()[name]
    load_backend()
    from ultralytics.data.dataset import YOLODataset

    class NativeYOLODataset(PreparedYOLODataset, YOLODataset):
        pass

    NativeYOLODataset.__qualname__ = name
    globals()[name] = NativeYOLODataset
    return NativeYOLODataset
