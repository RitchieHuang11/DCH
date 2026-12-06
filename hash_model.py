# REVIEW-STAGE PARTIAL SOURCE: core training methods are intentionally omitted.
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clip_model.model import load_download_clip


class ResidualMLPs(nn.Module):
    def __init__(self, org_dim, hidden_dim, dropout=0., num_layers=2, activation='relu'):
        super().__init__()
        activation_layer = nn.ReLU() if activation == 'relu' else nn.GELU()
        self.mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(org_dim, hidden_dim),
                activation_layer,
                nn.Dropout(p=dropout),
                nn.Linear(hidden_dim, org_dim),
            ) for _ in range(num_layers)
        )
        self.lns = nn.ModuleList(nn.LayerNorm(org_dim) for _ in range(num_layers))

    def forward(self, x):
        for mlp, ln in zip(self.mlps, self.lns):
            x = x + mlp(ln(x))
        return x


class HashingEncoder(nn.Module):
    def __init__(self, org_dim, k_bits):
        super().__init__()
        self.fc = nn.Linear(org_dim, k_bits)

    def forward(self, x):
        return torch.tanh(self.fc(x))


class HashingModel(nn.Module):
    def __init__(self, clip_info, args):
        super().__init__()
        self.args = args
        embed_dim = clip_info['embed_dim']
        self.hash_encoders = HashingEncoder(embed_dim, args.k_bit)
        nn.Linear(embed_dim, args.num_class, bias=False)
        torch.randn(args.num_class, embed_dim)
        self.register_buffer('class_prototypes', torch.zeros(args.num_class, embed_dim))
        self.register_buffer('class_proto_initialized', torch.zeros(args.num_class, dtype=torch.bool))
        self.image_context_dropout = nn.Dropout(0.2)

    def update_class_prototypes(self, semantic_feature, labels):
        # Withheld in this review-stage partial source; full code is planned after acceptance.
        raise NotImplementedError("Full DCH training is unavailable in this partial source.")

    def feature_guided_mediator(self, res_img_cls, res_txt_cls, labels):
        # Withheld in this review-stage partial source; full code is planned after acceptance.
        raise NotImplementedError("Full DCH training is unavailable in this partial source.")

    def intervention_hash(self, source, mediator, residual, mix_strength, dropout=None):
        # Withheld in this review-stage partial source; full code is planned after acceptance.
        raise NotImplementedError("Full DCH training is unavailable in this partial source.")

    def forward(self, img_tokens, txt_tokens, img_cls, txt_eos, key_padding_mask, labels, epoch):
        # Withheld in this review-stage partial source; full code is planned after acceptance.
        raise NotImplementedError("Full DCH training is unavailable in this partial source.")


class Ours(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.clip, clip_info = load_download_clip(args.clip_path)
        self.hash = HashingModel(clip_info, args)

    def forward(self, image, text, key_padding_mask, epoch=0, labels=None):
        img_tokens, _, img_cls = self.clip.encode_image(image)
        txt_tokens, _, new_key_padding_mask, txt_eos = self.clip.encode_text(text, key_padding_mask)
        return self.hash(
            img_tokens, txt_tokens, img_cls, txt_eos, new_key_padding_mask, labels, epoch
        )
