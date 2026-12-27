"""Pooled variants for the architecture and fine-tuning experiments.

Common interface (so attacks / detectors / training are model-agnostic):
    model.scores(x, K=None) -> [B, C] tensor
        generative (GBZ):      log p(x, y_c)  estimated by importance sampling, Eq. (2) of the paper
        discriminative:        log p(y_c | x)
        softmax(scores) is always the predicted class distribution.
    model.loss(x, y, K=1)   -> scalar training loss
    model.forward(x)        -> scores(x, self.K)    (so the model can be dropped into any attack library)
    model.K                 -> number of importance samples used by forward()
    model.is_generative     -> True if exp(scores) is a joint density (marginal / logit detectors are valid)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)



def gauss_logp(z, mu, logvar):
    """log N(z; mu, diag(exp(logvar))), summed over the last dim."""
    return -0.5 * (LOG2PI + logvar + (z - mu) ** 2 * torch.exp(-logvar)).sum(-1)


def std_normal_logp(z):
    return -0.5 * (LOG2PI + z ** 2).sum(-1)


def mlp(sizes, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ConvTrunk(nn.Module):
    """3 x (conv 5x5 -> ReLU -> maxpool) then flatten. Channels (64,64,64) for MNIST, (64,128,256) for CIFAR (App. D)."""

    def __init__(self, in_ch, img, channels=(64, 64, 64), k=5):
        super().__init__()
        layers, c = [], in_ch
        for ch in channels:
            layers += [nn.Conv2d(c, ch, k, padding=k // 2), nn.ReLU(), nn.MaxPool2d(2)]
            c = ch
        layers.append(nn.Flatten())
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.out_dim = self.net(torch.zeros(1, in_ch, img, img)).shape[1]

    def forward(self, x):
        return self.net(x)


class ConvDecoder(nn.Module):
    """MLP (2 hidden layers) -> reshape to 4x4xbase_ch -> 3 deconvs (5x5, stride 2) -> 32x32 -> centre-crop to img.
    The paper does not say how 4x4 reaches 28x28; centre-cropping a 32x32 output is a project choice."""

    def __init__(self, dz, img, hidden=500, base_ch=64, channels=(64, 64, 1), k=5):
        super().__init__()
        self.base_ch, self.img = base_ch, img
        self.fc = mlp([dz, hidden, hidden, 4 * 4 * base_ch], last_act=True)
        layers, c = [], base_ch
        for i, ch in enumerate(channels):
            layers.append(nn.ConvTranspose2d(c, ch, k, stride=2, padding=k // 2, output_padding=1))
            if i < len(channels) - 1:
                layers.append(nn.ReLU())
            c = ch
        self.deconv = nn.Sequential(*layers)

    def forward(self, z):
        o = self.deconv(self.fc(z).view(-1, self.base_ch, 4, 4))  # [N, ch, 32, 32]
        s = (o.shape[-1] - self.img) // 2
        return o[:, :, s:s + self.img, s:s + self.img]



class GBZ(nn.Module):
    """Generative bottleneck model with confounder z:   p(x,z,y) = p(z) p(y|z) p(x|z)      (Fig. 1 / Sec. 2, 'GBZ')
    q(z | x, y): conv trunk on x, label injected at the first MLP layer (App. D).
    p(x|z): Gaussian with fixed std `sigma`  (project scale).
    """
    is_generative = True

    def __init__(self, trunk, feat_dim, dz, n_classes, decoder, q_hidden=(500, 500), py_hidden=(500,),
                 sigma=1.0, K=10):
        super().__init__()
        self.trunk, self.dz, self.C, self.sigma, self.K = trunk, dz, n_classes, sigma, K
        self.kl_beta = 1.0
        # y_weight multiplies log p(y|z) in the training bound ONLY (our deviation from the paper, default 1 = paper's bound).
        # Test-time scores (Eq. 2) are unchanged: they use the trained p(y|z), p(z), p(x|z) as they are.
        self.y_weight = 1.0
        self.q = mlp([feat_dim + n_classes, *q_hidden, 2 * dz])
        self.py = mlp([dz, *py_hidden, n_classes])
        self.dec = decoder

    # -- pieces
    def _q(self, h, y1h):
        mu, lv = self.q(torch.cat([h, y1h], -1)).chunk(2, -1)
        return mu, lv.clamp(-10., 5.)

    def log_px_z(self, x_flat, z):
        """log N(x; dec(z), sigma^2 I).  x_flat [B,D], z [B,M,dz] -> [B,M]"""
        B, M, _ = z.shape
        xhat = self.dec(z.reshape(B * M, -1)).reshape(B, M, -1)
        sse = ((xhat - x_flat[:, None, :]) ** 2).sum(-1)
        D = x_flat.shape[1]
        return -0.5 * sse / self.sigma ** 2 - D * (math.log(self.sigma) + 0.5 * LOG2PI)

    # -- training: variational bound, Eq. (1)
    def elbo(self, x, y, K=1):
        B = x.shape[0]
        h = self.trunk(x)
        mu, lv = self._q(h, F.one_hot(y, self.C).float())
        z = mu[:, None] + torch.exp(0.5 * lv)[:, None] * torch.randn(B, K, self.dz, device=x.device)
        logq = gauss_logp(z, mu[:, None], lv[:, None])
        logpz = std_normal_logp(z)
        logpy = F.log_softmax(self.py(z), -1).gather(2, y.view(B, 1, 1).expand(B, K, 1)).squeeze(2)
        logpx = self.log_px_z(x.reshape(B, -1), z)
        # kl_beta < 1 only during KL warm-up (anti posterior-collapse); the final model is always trained with beta = 1
        return (self.y_weight * logpy + logpx - self.kl_beta * (logq - logpz)).mean(1)  # [B]

    def loss(self, x, y, K=1):
        return -self.elbo(x, y, K).mean()

    # -- prediction: importance-sampled Bayes rule, Eq. (2)
    def scores(self, x, K=None):
        """log p(x, y_c) ~= log 1/K sum_k p(x, z_c^k, y_c) / q(z_c^k | x, y_c),  z_c^k ~ q(z | x, y_c).
        Cost: B*C*K decoder passes."""
        K = K or self.K
        B, C = x.shape[0], self.C
        h = self.trunk(x)
        Y = torch.eye(C, device=x.device)
        mu, lv = self._q(h[:, None, :].expand(B, C, h.shape[1]), Y[None].expand(B, C, C))  # [B,C,dz]
        z = mu[:, :, None] + torch.exp(0.5 * lv)[:, :, None] * torch.randn(B, C, K, self.dz, device=x.device)
        logq = gauss_logp(z, mu[:, :, None], lv[:, :, None])  # [B,C,K]
        logpz = std_normal_logp(z)
        idx = torch.arange(C, device=x.device).view(1, C, 1, 1).expand(B, C, K, 1)
        logpy = F.log_softmax(self.py(z), -1).gather(3, idx).squeeze(3)  # log p(y=c | z_c^k)
        logpx = self.log_px_z(x.reshape(B, -1), z.reshape(B, C * K, self.dz)).reshape(B, C, K)
        return torch.logsumexp(logpz + logpy + logpx - logq, 2) - math.log(K)

    def forward(self, x):
        return self.scores(x)

    @torch.no_grad()
    def sample(self, n):
        """Conditional decoder means for prior samples x ~ p(x|z), z ~ N(0,I), with the label predicted by p(y|z)."""
        z = torch.randn(n, self.dz, device=next(self.parameters()).device)
        return self.dec(z).clamp(0, 1), self.py(z).argmax(1)



class DiscLVM(nn.Module):
    """DBX (use_x=False): p(x,z,y)=pD(x) p(z|x) p(y|z).  DFX (use_x=True): ... p(y|z,x).
    Eq. (2) then reduces to  log 1/K sum_k p(y | z_k [, x]),  z_k ~ p(z|x).
    The paper does not state a KL term for these models; we add a small VIB-style KL (Alemi et al. 2017),
    weight `beta`, so that the stochastic bottleneck does not collapse to a deterministic net (project regularizer)."""
    is_generative = False

    def __init__(self, trunk, feat_dim, dz, n_classes, hidden=500, use_x=False, beta=1e-3, K=10):
        super().__init__()
        self.trunk, self.dz, self.C, self.use_x, self.beta, self.K = trunk, dz, n_classes, use_x, beta, K
        self.enc = mlp([feat_dim, hidden, hidden, 2 * dz])
        self.cls = mlp([dz + (feat_dim if use_x else 0), hidden, n_classes])

    def _logp(self, h, z):
        inp = torch.cat([h[:, None].expand(-1, z.shape[1], -1), z], -1) if self.use_x else z
        return F.log_softmax(self.cls(inp), -1)  # [B,K,C]

    def _encode(self, x, K):
        h = self.trunk(x)
        mu, lv = self.enc(h).chunk(2, -1)
        lv = lv.clamp(-10., 5.)
        z = mu[:, None] + torch.exp(0.5 * lv)[:, None] * torch.randn(x.shape[0], K, self.dz, device=x.device)
        return h, mu, lv, z

    def scores(self, x, K=None):
        K = K or self.K
        h, _, _, z = self._encode(x, K)
        return torch.logsumexp(self._logp(h, z), 1) - math.log(K)

    def loss(self, x, y, K=1):
        h, mu, lv, z = self._encode(x, K)
        nll = -self._logp(h, z).gather(2, y.view(-1, 1, 1).expand(-1, K, 1)).squeeze(2).mean(1)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
        return (nll + self.beta * kl).mean()

    def forward(self, x):
        return self.scores(x)


class PlainNet(nn.Module):
    """Deterministic CNN with a two-layer hidden head."""
    is_generative = False
    K = 1

    def __init__(self, trunk, feat_dim, n_classes, hidden=(500, 500)):
        super().__init__()
        self.trunk, self.C = trunk, n_classes
        self.head = mlp([feat_dim, *hidden, n_classes])

    def scores(self, x, K=None):
        return F.log_softmax(self.head(self.trunk(x)), -1)

    def loss(self, x, y, K=1):
        return F.cross_entropy(self.head(self.trunk(x)), y)

    def forward(self, x):
        return self.scores(x)



def build_model(kind, in_ch, img, n_classes, dz=64, sigma=1.0, K=10, beta=1e-3, y_weight=1.0):
    """kind in {'gbz','dbx','dfx','cnn'}.  MNIST-like (1 channel) uses the MNIST architecture of App. D,
    Only grayscale inputs are evaluated here."""
    if in_ch == 1:
        ch, hid, dec = (64, 64, 64), 500, dict(hidden=500, base_ch=64, channels=(64, 64, in_ch))
    else:
        ch, hid, dec = (64, 128, 256), 1000, dict(hidden=1000, base_ch=256, channels=(128, 64, in_ch))
    trunk = ConvTrunk(in_ch, img, ch)
    if kind == 'gbz':
        m = GBZ(trunk, trunk.out_dim, dz, n_classes, ConvDecoder(dz, img, **dec),
                q_hidden=(hid, hid), py_hidden=(hid,), sigma=sigma, K=K)
        m.y_weight = y_weight
    elif kind in ('dbx', 'dfx'):
        m = DiscLVM(trunk, trunk.out_dim, dz, n_classes, hidden=hid, use_x=(kind == 'dfx'), beta=beta, K=K)
    elif kind == 'cnn':
        m = PlainNet(trunk, trunk.out_dim, n_classes, hidden=(hid, hid))
    else:
        raise ValueError(kind)
    m.name = kind
    return m
