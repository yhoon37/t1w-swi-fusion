# Third-party notices

`models/swinfusion.py` is a modified version of code from these projects:

- SwinIR, https://github.com/JingyunLiang/SwinIR, Apache License 2.0 (text in `licenses/Apache-2.0.txt`)
- SwinFusion, https://github.com/Linfeng-Tang/SwinFusion, which is based on SwinIR and asks users to follow the SwinIR license

Changes: single-channel T1w and SWI input, configurable block depths, updated `timm` import, demo code and debug output removed.

The augmentation modes in `data/dataset.py` follow KAIR, https://github.com/cszn/KAIR.

The website uses the STIX Two and Libre Franklin fonts under the SIL Open Font License 1.1 (text in `docs/fonts/`).
