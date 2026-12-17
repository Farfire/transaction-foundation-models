# 19. IEEE-CIS Transformer transfer

Status: completed exploratory Colab experiment; results below. Start from the published IBM-pretrained causal Transformer. Fine-tune its encoder and a binary classification head on IEEE-CIS transaction fraud, with chronological 60/20/20 train/validation/test splits. The latter test was previously inspected in approach 18, so any future comparison is exploratory.

Each example uses the current amount and up to 16 strictly earlier transaction amounts sharing a complete `(card1, card2, card3, card5)` tuple. This tuple is an unverified card proxy, not a confirmed customer identity. Same-timestamp events are excluded from history. Quantile amount bins are fitted on training transactions only and mapped to the pretrained model's amount-token slots; the other 11 token slots are padding. Card IDs are used only to construct histories, not supplied to the model. This narrow adapter does not use all available IEEE-CIS fields, and comparisons with the 381-feature LightGBM model do not isolate architecture effects.

Fixed configuration: 2 maximum epochs, batch size 64, encoder learning rate 1e-5, head learning rate 1e-3. Validation average precision selects the epoch; no selection on test. Checkpoints and progress persist to private Google Drive. [Script](../../scripts/r5_ieee_transformer.py). The same pretrained checkpoint SHA-256 is listed in `reproduce/reference/checkpoints.sha256`.

## Result (December 17, 2026)

The L4 run completed at 12:50 CET after 11,074 optimization steps and two epochs. Validation average precision was 0.09998752382523286 after epoch 1 and 0.1017574462201851 after epoch 2; validation selected epoch 2. On the 118,108 later transactions, with 4,064 fraud cases, average precision was **0.08465150596448182** and ROC-AUC was **0.692682826373893**. [Saved result](../../results/ieee_cis/transformer.json). Code commit `49b01f6`; notebook: https://colab.research.google.com/drive/119qlbjKssmdmArvt3Kn2GbmcCj3a276g. Checkpoints remain at `My Drive/sia_colab/ieee_transfer_20261217/run1`.

The approach 18 LightGBM baseline scored average precision 0.48009750363372844 on the same chronological test, but had 381 input features. This Transformer used amount only and a proxy card grouping. The scores do not isolate model architecture or prove that pretrained Transformers cannot transfer. This test segment was inspected previously, so the comparison is exploratory. No LoRA, alternate history length or Home Credit fine-tuning was tested.
