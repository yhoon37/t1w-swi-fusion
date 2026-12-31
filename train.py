"""Train the T1w-SWI fusion network.

    python train.py --config configs/fusion.yaml
    python train.py --config configs/fusion.yaml data.csv=/path/to/slices.csv train.devices=2
"""
import argparse
import os

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from data.dataset import SliceDataModule
from models.fusion_module import FusionModule


class EMACallback(pl.Callback):
    """Exponential moving average of the network weights.

    Validation runs with the averaged weights, and every checkpoint stores them under
    "ema_state_dict" next to the raw weights. Use the averaged weights for inference.
    """

    def __init__(self, decay=0.999):
        self.decay = decay
        self.ema = {}

    @staticmethod
    def _params(module):
        return ((n, p) for n, p in module.net.named_parameters() if p.requires_grad)

    def on_fit_start(self, trainer, module):
        self.ema = {n: p.detach().clone() for n, p in self._params(module)}

    @torch.no_grad()
    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        for n, p in self._params(module):
            self.ema[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def on_validation_start(self, trainer, module):
        self.raw = {n: p.detach().clone() for n, p in self._params(module)}
        for n, p in self._params(module):
            p.copy_(self.ema[n])

    @torch.no_grad()
    def on_validation_end(self, trainer, module):
        for n, p in self._params(module):
            p.copy_(self.raw[n])

    def on_save_checkpoint(self, trainer, module, checkpoint):
        checkpoint["ema_state_dict"] = self.ema


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key=value pairs that override the config")
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))

    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.train.seed, workers=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(cfg.output_dir, "config.yaml"))

    gpu = torch.cuda.is_available()
    devices = cfg.train.devices if gpu else 1
    several = (torch.cuda.device_count() if devices == "auto" else
               devices if isinstance(devices, int) else len(devices)) > 1
    trainer = pl.Trainer(
        max_epochs=cfg.train.epochs,
        accelerator="gpu" if gpu else "cpu",
        devices=devices if isinstance(devices, (int, str)) else list(devices),
        strategy="ddp_find_unused_parameters_true" if several else "auto",
        precision=cfg.train.precision,
        logger=CSVLogger(cfg.output_dir, name="logs"),
        callbacks=[
            EMACallback(cfg.train.ema_decay),
            ModelCheckpoint(
                dirpath=os.path.join(cfg.output_dir, "checkpoints"),
                filename="epoch_{epoch:03d}-{val/total_loss:.4f}",
                auto_insert_metric_name=False,
                monitor="val/total_loss",
                mode="min",
                save_top_k=cfg.train.save_top_k,
                save_last=True,
            ),
        ],
        num_sanity_val_steps=0,
        log_every_n_steps=cfg.train.log_every_n_steps,
    )
    trainer.fit(FusionModule(cfg), datamodule=SliceDataModule(cfg.data))


if __name__ == "__main__":
    main()
