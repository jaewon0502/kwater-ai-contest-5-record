"""실험 C (Q14 of 03_계획/모델개선_운영계획.md): classification-only models in the frame of 실험 A.

    judge.py      frozen features + linear probe, fusion with B, gate A (Mac, numpy/scikit-learn)
    heads.py      the patch-query head (ML-Decoder style) and the backbones that feed it (torch)
    train_cls.py  frozen backbone + patch-query head, and head-then-fine-tune, out-of-fold (Colab GPU)

Dev-only (not shipped).
"""
