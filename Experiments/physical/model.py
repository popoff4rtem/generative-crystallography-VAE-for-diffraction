"""Property-conditioned decoder with an image-only encoder and standard normal prior."""
import csv

import numpy as np
import torch
from torch import nn

from Experiments.square.core import build_model


class ImageOnly(nn.Module):
    def forward(self, tokens, unused_labels):
        return tokens


class PropertyEmbedding(nn.Module):
    def __init__(self, n_properties, embed_dim):
        super().__init__()
        self.projection = nn.Linear(n_properties, embed_dim)

    def forward(self, tokens, properties):
        return tokens + self.projection(properties.float())[:, None, :]


class PhysicalVAE(nn.Module):
    def __init__(self, architecture, raw_by_class, center, scale, bragg=False, decoder_architecture=None):
        super().__init__()
        self.net = build_model(len(raw_by_class), **architecture)
        self.net.encoder.class_embed = ImageOnly()
        if decoder_architecture is not None and decoder_architecture != architecture:
            self.net.decoder = build_model(len(raw_by_class), **decoder_architecture).decoder
        self.net.decoder.class_embed = PropertyEmbedding(len(center), (decoder_architecture or architecture)["embed_dim"])
        self.register_buffer("raw", torch.as_tensor(raw_by_class, dtype=torch.float32))
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.bragg = bragg

    def normalized(self, raw):
        return (raw - self.center) / self.scale

    def encode(self, x, y=None):
        return self.net.encode(x, y)

    def decode(self, z, y):
        return self.generate(self.raw[y], z)

    def generate(self, raw_properties, noise):
        """Only a raw continuous condition and a [B,4,32,32] Gaussian draw are needed."""
        if raw_properties.shape != (len(noise), self.center.numel()):
            raise ValueError("One property vector is required per noise map")
        if noise.shape[1:] != (4, 32, 32) or not torch.isfinite(raw_properties).all():
            raise ValueError("Invalid latent shape or missing physical properties")
        output = self.net.decoder(noise, self.normalized(raw_properties))
        if self.bragg:
            from .bragg import warp_from_reference
            return warp_from_reference(output, raw_properties, self.center.view(1,1).expand_as(raw_properties))
        return output

    def forward(self, x, y):
        mu, lv = self.encode(x)
        z = self.net.reparameterize(mu.float(), lv.float())
        return self.decode(z, y), mu, lv

    def freeze_encoder(self):
        self.net.freeze_encoder()


def read_properties(path, classes, value_column="value", flag_column="eligible"):
    raw = np.full((len(classes), 1), np.nan, dtype=np.float32)
    seen = set()
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["class_key"]
            if key in seen:
                raise ValueError(f"Duplicate class_key {key}")
            seen.add(key)
            if key not in classes or row[flag_column].strip().lower() not in {"true", "1", "yes"}:
                continue
            value = float(row[value_column])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite value for eligible material {key}")
            raw[classes.index(key)] = value
    return raw


def normalization(raw, train_labels):
    # Equal weight per represented compound. Repeated matrices share a crystal property.
    values = raw[np.unique(train_labels)]
    if len(values) < 3 or not np.isfinite(values).all() or (values.std(axis=0) <= 0).any():
        raise ValueError("Need three training compounds and a finite, varying property")
    return values.mean(axis=0), values.std(axis=0)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = PhysicalVAE(ck["architecture"], ck["raw"], ck["center"], ck["scale"],
                        ck["config"].get("bragg",False), ck["config"].get("decoder_architecture"))
    model.load_state_dict(ck["model"])
    return model.cuda().eval(), ck
