"""Lightning module: network, loss, optimiser and validation previews."""
import os

import lightning.pytorch as pl
import torch
from torchvision.utils import save_image

from models.losses import FusionLoss
from models.swinfusion import SwinFusion


class FusionModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = SwinFusion(**cfg.model)
        self.loss_fn = FusionLoss(cfg.loss)

    def forward(self, t1w, swi):
        return self.net(t1w, swi)

    def _log(self, stage, total, terms, batch_size, on_step):
        self.log_dict(
            {f"{stage}/total_loss": total, **{f"{stage}/{k}": v for k, v in terms.items()}},
            on_step=on_step, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size,
        )

    def training_step(self, batch, batch_idx):
        t1w, swi = batch["t1w"], batch["swi"]
        total, terms = self.loss_fn(t1w, swi, self(t1w, swi))
        self._log("train", total, terms, t1w.shape[0], on_step=True)
        return total

    def validation_step(self, batch, batch_idx):
        t1w, swi = batch["t1w"], batch["swi"]
        fused = self(t1w, swi).clamp(0, 1)
        total, terms = self.loss_fn(t1w, swi, fused)
        self._log("val", total, terms, t1w.shape[0], on_step=False)
        if batch_idx == 0 and self.trainer.is_global_zero:
            out = os.path.join(self.cfg.output_dir, "previews")
            os.makedirs(out, exist_ok=True)
            # One row per slice: T1w, SWI, fused
            rows = torch.cat([t1w[:4], swi[:4], fused[:4]], dim=3)
            save_image(rows, os.path.join(out, f"epoch_{self.current_epoch:03d}.png"), nrow=1)
        return total

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.train.lr)
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=list(self.cfg.train.lr_milestones), gamma=self.cfg.train.lr_gamma
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
