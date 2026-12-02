# Dataset and preprocessing

The internal V2 development cohort comes from AI Hub dataset 71900 v1.1 SMT original RGB images and paired supplier annotations. The image-only source selection and label mapping are pinned in [configs/data](../configs/data/). The reviewed object draft preserves the provider split, revised roles, original annotation index and coordinates, source fingerprints, grouping and review decisions. Grouping keeps crops of the same image and reviewed duplicates together. Board and imaging-session independence remains uncertain.

The draft stores lossless RGB crops with original-image box references. Detection uses valid original-image inspection regions, including empty-pad locations and valid other-family regions. Classification uses a specific normal class followed by the five [P0 defect classes](models.md#inspection-policy). Ineligible or pending rows do not supply training targets. In the anomaly fit, eligible supplier-normal Train crops are kept separate from independently Verified Normal, whose count is zero. Supplier-normal crops overlapping a defect annotation at IoU ≥ 0.8 are excluded from that fit. The whole-image background annotation coverage remains unverified.

## Development protocol

| Role | Scope |
| --- | --- |
| Train | Fit preprocessing and models using 22,267 detection images, 25,682 classification objects and 19,019 supplier-normal anomaly objects. |
| Selection | Compare checkpoints and compositions using 1,874 detection images with 3,928 regions and 2,203 supplied classification ROIs. |
| Calibration | Fit score transforms on reserved development predictions. |
| Policy | Assess operating thresholds and review burden on 1,176 known defect, 1,006 other defect and 1,572 supplier-normal labeled regions. |

The PreparedDataset ID is `c52466dac7f6ed7b08e1a355fc5b6001d973431d9f51c03246e81e8706bdeb96` and the Development Protocol ID is `10c6c8c52b4f5c7c9faf6be2f621c5c3bed884f2321cfb674a448010cb5ba6ab`. Input uses only RGB pixels. Ground-truth-derived fields, sensor values and other metadata unavailable at inference are excluded.

Frozen external diagnostics used SolDef_AI originals and supplied crops from Ülger and PCBSPDefect. Source and label coverage differ across studies. [External intake and access records](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#v2-step-9-external-generalization)

The [user guide](inspection-interface.md#cli) lists dataset and evaluation entry points. Keep independent Test access out of development decisions and follow the [recorded historical protocols](dataset-integrity.md) for experiments they govern.
