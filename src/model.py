"""U-Net with an ImageNet-pretrained ResNet encoder.

For the weather variants a small MLP maps the weather vector of the window to a
per-channel scale and shift of the deepest encoder feature map (FiLM):
    f <- f * (1 + gamma) + beta
The last MLP layer starts at zero, so training starts from the plain U-Net.
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class RiverIceUnet(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.unet = smp.Unet(encoder_name=cfg.encoder,
                             encoder_weights=cfg.encoder_weights if pretrained else None,
                             in_channels=cfg.in_channels, classes=1, activation=None)
        if cfg.dropout > 0:
            self.unet.segmentation_head = nn.Sequential(nn.Dropout2d(cfg.dropout),
                                                        *self.unet.segmentation_head)
        self.n_weather = len(cfg.weather_features)
        if self.n_weather:
            c = self.unet.encoder.out_channels[-1]
            self.film = nn.Sequential(nn.Dropout(cfg.weather_film_dropout),
                                      nn.Linear(self.n_weather, 64), nn.ReLU(inplace=True),
                                      nn.Linear(64, 2 * c))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def forward(self, x, weather=None):
        if not self.n_weather:
            return self.unet(x)
        feats = self.unet.encoder(x)
        gamma, beta = self.film(weather).chunk(2, dim=1)
        feats[-1] = feats[-1] * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.unet.segmentation_head(self.unet.decoder(feats))


def load_checkpoint(path, device="cpu"):
    """Rebuild (model, cfg, checkpoint dict) from a file written by train.py."""
    from config import Config
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config.from_dict(ckpt["cfg"])
    model = RiverIceUnet(cfg, pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt
