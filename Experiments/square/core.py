"""Square version of the repository's conditional spatial ViT."""
import torch
from Spatial_Conditional_ViT_VAE_model import TransformerBlock, ViTVAEForLatentMaps


class EfficientBlock(TransformerBlock):
    def forward(self, x):
        n = self.norm1(x)
        attention, _ = self.attn(n, n, n, need_weights=False)
        x = x + attention
        return x + self.mlp(self.norm2(x))


class SquareVAE(ViTVAEForLatentMaps):
    def encode(self, x, y):
        e = self.encoder
        tokens = e.pos_embed(e.patch_embed(x))
        tokens = e.dropout(e.class_embed(tokens, y))
        for block in e.blocks:
            tokens = block(tokens)
        grid = e.latent_proj(e.norm(tokens)).transpose(1, 2).reshape(len(x), 4, 32, 32)
        return self.fc_mu(grid), self.fc_logvar(grid)

    def forward(self, x, y):
        mu, lv = self.encode(x, y)
        z = self.reparameterize(mu.float(), lv.float())
        return self.decode(z, y), mu, lv

    def freeze_encoder(self):
        for module in (self.encoder, self.fc_mu, self.fc_logvar):
            module.requires_grad_(False).eval()


def build_model(n_classes, embed_dim=512, depth=6, num_heads=8, dropout=.1):
    model = SquareVAE(img_size=(512, 512), patch_size=(16, 16), in_channels=1,
                     embed_dim=embed_dim, depth=depth, num_heads=num_heads, dropout=dropout,
                     num_classes=n_classes, latent_channels=4)
    for module in (model.encoder, model.decoder):
        module.blocks = torch.nn.ModuleList(
            EfficientBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth))
    return model


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(len(checkpoint["classes"]), **checkpoint["architecture"])
    model.load_state_dict(checkpoint["model"])
    return model.cuda().eval(), checkpoint
