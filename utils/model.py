'''
Model/Dataset Modules
- ShowDataset class for processed TV-MMPC data
- UtteranceEncoder (bi-MLP + learned scalar gate)
- Contrastive learning loss
'''


import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

class ShowDataset(Dataset):
    """Yields (clip_key, TrainingPack dict)."""
    def __init__(self, features_dict):
        self.keys = list(features_dict.keys())
        self.features_dict = features_dict

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        pack = self.features_dict[key]
        assert "elements" in pack and "prototypes" in pack, f"Malformed pack for {key}."
        return key, pack

def show_collate(batch):
    assert len(batch) == 1, "This collate expects batch_size=1."
    return batch[0]


def _inv_sigmoid(p):
    """Inverse of sigmoid; maps p in (0,1) to logit."""
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


class UtteranceEncoder(nn.Module):
    """
    Fused utterance encoder with a learned scalar gate interpolating between
    projected face and speech embeddings:
        x = l2_norm(g * face_mlp(face_emb) + (1 - g) * speech_mlp(speech_emb))
    where g = sigmoid(gate_logit).
    """

    def __init__(
        self,
        face_dim,
        speech_dim,
        hidden=256,
        out_dim=256,
        dropout=0.1,
        g_init=0.5,
    ):
        super().__init__()
        self.face_mlp = nn.Sequential(
            nn.Linear(face_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        self.speech_mlp = nn.Sequential(
            nn.Linear(speech_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        self.gate_logit = nn.Parameter(
            torch.tensor(_inv_sigmoid(g_init), dtype=torch.float32)
        )

    def forward(self, face_emb, speech_emb):
        if face_emb.dim() != 2:
            raise ValueError(f"face_emb dims wrong: {face_emb.shape}")
        if speech_emb.dim() != 2:
            raise ValueError(f"speech_emb dims wrong: {speech_emb.shape}")

        zf = self.face_mlp(face_emb)
        zs = self.speech_mlp(speech_emb)
        g = torch.sigmoid(self.gate_logit).expand(face_emb.size(0), 1)
        x = F.normalize(g * zf + (1.0 - g) * zs, p=2, dim=1)
        return x, g.squeeze(1), zf, zs


class SupConLossWeighted(nn.Module):
    """Supervised-contrastive with optional anchor_mask (mask anchors without positives)."""
    def __init__(self, temperature=0.07, neg_weight=1.0, singleton_neg_weight=1.0):
        super().__init__()
        self.tau = temperature
        self.neg_weight = float(neg_weight)
        self.singleton_neg_weight = float(singleton_neg_weight)

    def forward(self, z, labels, anchor_mask=None):
        B = z.size(0)
        if B <= 1: raise ValueError("Batch too small for contrastive learning.")
        sim = torch.matmul(z, z.t()) / self.tau
        logits = sim - torch.eye(B, device=z.device) * 1e9

        labels = labels.view(-1, 1)
        eq = torch.eq(labels, labels.t()).float()
        mask_pos = eq - torch.eye(B, device=z.device)
        mask_neg = 1.0 - eq

        if anchor_mask is None:
            anchor_mask = (mask_pos.sum(dim=1) > 0).float()
        else:
            anchor_mask = anchor_mask.view(-1).float().to(z.device)

        # (Optional) negative weighting
        log_w = torch.zeros_like(logits)
        if self.neg_weight != 1.0:
            log_w = log_w + (math.log(self.neg_weight) * mask_neg)
        if self.singleton_neg_weight != 1.0:
            max_label = int(labels.max().item())
            counts = torch.bincount(labels.view(-1), minlength=max_label+1).to(z.device).float()
            is_singleton = (counts[labels.view(-1)] == 1).float()
            log_w = log_w + (math.log(self.singleton_neg_weight) *
                             (mask_neg * is_singleton.view(1, B)))

        logits_adj = logits + log_w
        logsumexp_all = torch.logsumexp(logits_adj, dim=1, keepdim=True)
        log_prob = logits_adj - logsumexp_all

        pos_count = mask_pos.sum(dim=1)
        valid = (anchor_mask > 0.5)
        if valid.sum() == 0:
            raise ValueError("No anchors with at least one positive in this batch.")
        pos_loss = -(log_prob * mask_pos).sum(dim=1) / torch.clamp_min(pos_count, 1.0)
        loss = (pos_loss * anchor_mask).sum() / torch.clamp_min(anchor_mask.sum(), 1.0)
        return loss