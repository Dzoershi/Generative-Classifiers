"""Reference MNIST classifiers adapted from DeepBayes models F and G."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class CNN(nn.Module):
    """Project baseline, separate from the DeepBayes models."""
    def __init__(self, latent_dim=64, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten())
        self.embedding = nn.Sequential(nn.Linear(3136, latent_dim), nn.ReLU())
        self.classifier = nn.Linear(latent_dim, num_classes)

    def encode(self, x):
        return self.embedding(self.features(x))

    def forward(self, x):
        return self.classifier(self.encode(x))


def dense(d_in, d_out, normal=False):
    m = nn.Linear(d_in, d_out)
    init = nn.init.xavier_normal_ if normal else nn.init.xavier_uniform_
    init(m.weight)
    nn.init.zeros_(m.bias)
    return m


def reparameterize(mu, log_std):
    return mu + log_std.exp() * torch.randn_like(mu)


class ConditionalEncoder(nn.Module):
    """The second output is log standard deviation throughout this port."""
    def __init__(self, latent_dim=64, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        blocks = []
        # TensorFlow SAME, stride 2. Spatial sizes 28 -> 14 -> 7 -> 4.
        for channels, pad in [(1, (1, 2, 1, 2)), (64, (1, 2, 1, 2)), (64, 2)]:
            conv = nn.Conv2d(channels, 64, 5, stride=2)
            nn.init.xavier_normal_(conv.weight)
            nn.init.zeros_(conv.bias)
            blocks.extend([nn.ZeroPad2d(pad), conv, nn.ReLU()])
        self.conv = nn.Sequential(*blocks)
        self.image = nn.Sequential(dense(1024, 500, normal=True), nn.ReLU())
        self.conditional = nn.Sequential(dense(500 + num_classes, 500),
                                         nn.ReLU(), dense(500, 2 * latent_dim))

    def features(self, x):
        return self.image(self.conv(x).permute(0, 2, 3, 1).flatten(1))

    def condition(self, h, onehot):
        return self.conditional(torch.cat([h, onehot], -1)).chunk(2, -1)

    def forward(self, x, y):
        return self.condition(self.features(x), F.one_hot(y, self.num_classes).to(x))


class Decoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.fc = nn.Sequential(dense(latent_dim, 500), nn.ReLU(),
                                dense(500, 1024), nn.ReLU())
        self.layers = nn.ModuleList()
        for channels in [64, 64, 1]:
            layer = nn.ConvTranspose2d(64, channels, 5, stride=2, bias=False)
            limit = 1 / (25 * channels)
            nn.init.uniform_(layer.weight, -limit, limit)
            self.layers.append(layer)

    def forward(self, z):
        x = self.fc(z).reshape(-1, 4, 4, 64).permute(0, 3, 1, 2)
        # Exact inverse padding alignment of the TF SAME convolutions.
        for layer, start, size in zip(self.layers, [2, 1, 1], [7, 14, 28]):
            x = layer(x)[:, :, start:start+size, start:start+size]
            x = x.sigmoid() if size == 28 else F.relu(x)
        return x


def log_normal(z, mu, log_std):
    return (-0.5 * math.log(2 * math.pi) - log_std
            - 0.5 * ((z - mu) / log_std.exp()).square()).sum(-1)


class DeepBayes(nn.Module):
    def __init__(self, latent_dim=64, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.encoder = ConditionalEncoder(latent_dim, num_classes)
        self.decoder = Decoder(latent_dim)

    def _terms(self, x, features, onehot, k):
        mu, s = self.encoder.condition(features, onehot)
        z = reparameterize(mu.expand(k, -1, -1), s)
        recon = self.decoder(z.flatten(0, 1)).reshape(k, *x.shape)
        squared_error = (x - recon).square().flatten(2).sum(-1)
        log_pz, label_cost = self.prior_and_label(z, onehot)
        # One-sample log q - log p in training, NOT the analytic KL.
        return squared_error, log_normal(z, mu, s) - log_pz, label_cost

    def loss(self, x, y):
        onehot = F.one_hot(y, self.num_classes).to(x)
        r, kl, cls = self._terms(x, self.encoder.features(x), onehot, 1)
        return dict(loss=(r + kl + cls).mean(), recon=r.mean(),
                    kl=kl.mean(), cls=cls.mean())

    def classify(self, x, n_samples=10):
        """Unnormalized class log scores, with fresh draws for each label."""
        h = self.encoder.features(x)
        eye = torch.eye(self.num_classes, device=x.device, dtype=x.dtype)
        scores = []
        for label in eye:
            r, kl, cls = self._terms(x, h, label.expand(len(x), -1), n_samples)
            scores.append(torch.logsumexp(-r - kl - cls, 0) - math.log(n_samples))
        return torch.stack(scores, 1)

    def forward(self, x, n_samples=10):
        return self.classify(x, n_samples)


class GBY(DeepBayes):
    """Model G. A class-dependent prior and uniform label probabilities."""
    def __init__(self, latent_dim=64, num_classes=10):
        super().__init__(latent_dim, num_classes)
        self.prior_net = nn.Sequential(dense(num_classes, 500), nn.ReLU(),
                                       dense(500, 2 * latent_dim))

    def prior(self, y):
        return self.prior_net(F.one_hot(y, self.num_classes).to(
            self.prior_net[0].weight)).chunk(2, -1)

    def prior_and_label(self, z, onehot):
        mu, s = self.prior_net(onehot).chunk(2, -1)
        lp = log_normal(z, mu, s)
        return lp, torch.full_like(lp, math.log(self.num_classes))


class GBZ(DeepBayes):
    """Model F. A shared standard normal prior and a learned label model."""
    def __init__(self, latent_dim=64, num_classes=10):
        super().__init__(latent_dim, num_classes)
        self.classifier = nn.Sequential(dense(latent_dim, 500), nn.ReLU(),
                                        dense(500, 500), nn.ReLU(), dense(500, num_classes))

    def prior_and_label(self, z, onehot):
        lp = -0.5 * (z.square() + math.log(2 * math.pi)).sum(-1)
        cost = -(self.classifier(z).log_softmax(-1) * onehot).sum(-1)
        return lp, cost

class ScaledGBZ(GBZ):
    """GBZ with configurable reconstruction likelihood scaling."""

    def __init__(
        self,
        latent_dim=64,
        num_classes=10,
        obs_std=0.5
    ):
        super().__init__(latent_dim, num_classes)

        if obs_std <= 0:
            raise ValueError("obs_std must be positive.")

        self.obs_std = float(obs_std)
        self.recon_weight = 1.0 / (2.0 * self.obs_std ** 2)

    def _terms(self, x, features, onehot, k):

        recon, kl, cls = super()._terms(
            x, features, onehot, k
        )

        return self.recon_weight * recon, kl, cls