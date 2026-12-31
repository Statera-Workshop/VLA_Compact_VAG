"""rob4d.py - robot action policies IV: motion and video world models, first-pass check (S-train).

    python p4/rob4d.py --model tracegen      # tracegen flowaction3d roboenvision vag
Data, metric, reference and rules are those of rob4.py (LIBERO-Spatial at 64 x 64, mean absolute error of 16 normalised actions, reference = the mean action,
open loop, task number instead of a language model). Compact re-implementations of the main idea of each paper, trained from scratch, not the authors' code
or weights. The data have no depth: traces and flow are two-dimensional here, taken from block matching between frames.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import rob4 as R
import rob4b as B4
import rob4c as C4
from rob4 import D, H, NA, ActHead, Block, Video, mlp, temb

NOTES = {
    "tracegen": "TraceGen (Lee et al. 2025): a flow-matching world model predicts the traces of a grid of scene points instead of pixels, actions follow the traces. "
                "Workshop: 64 points at 4 future times, 2D without depth, a learned action model instead of inverse kinematics",
    "flowaction3d": "3DFlowAction (Zhi et al. 2025): a flow world model predicts how the scene will move, the action chunk is found by optimisation against that flow. "
                    "Workshop: 2D flow of all moving blocks, a learned action-to-flow model is optimised through, no re-planning check",
    "roboenvision": "RoboEnvision (Yang et al. 2025): a keyframe diffusion model with attention to the first frame, a second one fills the frames between, a light policy "
                    "regresses the actions from the generated video. Workshop: 2 keyframes within 16 steps, no language model for sub-tasks",
    "vag": "VAG (Lang et al. 2026): video transformer and 1D U-Net for the actions denoised in step, the action branch reads the adaptively pooled video features",
}
TWO = ("tracegen",)
TIMES = (4, 8, 12, 16)


def traces(i, X, Z, ZW, E):
    """displacement of the 8 x 8 blocks after 4, 8, 12 and 16 steps [B 64 8], in units of 6 pixels"""
    t = torch.from_numpy(i).to(X.device)
    im = lambda k: X[k].permute(0, 3, 1, 2).float() / 255                                                       # noqa: E731
    a = im(t)
    return {"tr": torch.cat([C4.flow_blocks(a, im(t + k)) for k in TIMES], -1)}


class UNet1(nn.Module):
    """1D U-Net over the 16 actions, modulated by a condition vector"""
    def __init__(self, w=192):
        super().__init__()
        c = [(7, w), (w, w), (w, 2 * w), (3 * w, w), (2 * w, w)]
        self.c = nn.ModuleList([nn.Conv1d(i, o, 5, 1, 2) for i, o in c])
        self.n = nn.ModuleList([nn.GroupNorm(8, o) for _, o in c])
        self.f = nn.ModuleList([nn.Linear(D, 2 * o) for _, o in c])
        self.o = nn.Conv1d(w, 7, 1)

    def k(self, i, x, c):
        s, b = self.f[i](c)[..., None].chunk(2, 1)
        return F.silu(self.n[i](self.c[i](x)) * (1 + s) + b)

    def forward(self, x, c):
        a = self.k(0, x.transpose(1, 2), c)
        b = self.k(1, F.avg_pool1d(a, 2), c)
        m = self.k(2, F.avg_pool1d(b, 2), c)
        u = self.k(3, torch.cat([F.interpolate(m, scale_factor=2.0), b], 1), c)
        return self.o(self.k(4, torch.cat([F.interpolate(u, scale_factor=2.0), a], 1), c)).transpose(1, 2).float()


class Net(B4.Net):
    def __init__(self, m, ntask, pre=True):
        super().__init__(m, ntask, pre)
        P = lambda *s: nn.Parameter(torch.randn(*s) * 0.02)                                                      # noqa: E731
        blocks = lambda n, x=False: nn.ModuleList([Block(x) for _ in range(n)])                                 # noqa: E731
        self.i, self.pi = nn.Linear(16, D), P(1, 128, D)
        if m in ("tracegen", "flowaction3d"):
            self.b, self.fi, self.pf, self.fo = blocks(6), nn.Linear(8, D), P(1, 64, D), nn.Linear(D, 8)
        if m == "tracegen":
            self.ti, self.pt, self.head = nn.Linear(2, D), P(1, 4 * 64, D), ActHead()
        if m == "flowaction3d":
            self.fw, self.ai, self.pa, self.fq, self.wo = blocks(4), nn.Linear(7, D), P(1, NA, D), P(1, 64, D), nn.Linear(D, 8)
        if m == "roboenvision":
            self.kb, self.ki, self.pk, self.ko = blocks(6, True), nn.Linear(16, D), P(1, 128, D), nn.Linear(D, 16)
            self.fill = Video(frames=5, n=4)
            self.pb, self.pq, self.pp, self.ao = blocks(4), P(1, NA, D), P(1, 9 * 16, D), mlp(D, 7)
            self.dn = nn.Linear(64, D)
        if m == "vag":
            self.net, self.un, self.cx = Video(), UNet1(), nn.Linear(12 * D, D)

    def c1(self, b):
        return self.task(b["t"])[:, None]

    # ---------------------------------------------------------------- parts
    def tracer(self, b, x, t):
        """velocity of the traces [B 64 8], conditioned on both camera images and the task"""
        h, c = torch.cat([self.im(b), self.fi(x) + self.pf], 1), self.c1(b) + self.te(temb(t))[:, None]
        for k in self.b:
            h = k(h, c)
        return self.fo(h[:, 128:]).float()

    def trace_mem(self, b, f):
        p = f.view(len(f), 64, 4, 2).permute(0, 2, 1, 3).flatten(1, 2)
        return torch.cat([self.im(b), self.ti(p) + self.pt], 1) + self.c1(b)

    def forward_flow(self, b, a):
        """action chunk -> motion of the blocks (differentiable)"""
        h = torch.cat([self.im(b), self.ai(a) + self.pa, self.fq.expand(len(a), -1, -1)], 1)
        c = torch.zeros(len(a), 1, D, device=a.device)
        for k in self.fw:
            h = k(h, c)
        return self.wo(h[:, -64:]).float()

    def keys(self, b, x, t):
        """velocity of the keyframes at steps 8 and 16 [B 128 16]; every block looks back at the first frame"""
        h, c, m = self.ki(x) + self.pk, self.c1(b) + self.te(temb(t))[:, None], self.im(b)
        for k in self.kb:
            h = k(h, c, None, m)
        return self.ko(h).float()

    def between(self, z0, x, z1, t):
        """velocity of the 3 frames between two keyframes"""
        one = torch.ones(len(x), 1, device=x.device)
        c = self.te(temb(torch.cat([one, t[:, None].expand(-1, 3), one], 1)))
        return self.fill(torch.cat([z0[:, None], x, z1[:, None]], 1), c)[:, 1:4]

    def policy(self, b, z):
        """16 actions from the video [B 9 64 16]: 2 x 2 neighbouring latents form one token"""
        v = z.view(len(z), 9, 4, 2, 4, 2, 16).permute(0, 1, 2, 4, 3, 5, 6).reshape(len(z), 9 * 16, 64)
        h, c = torch.cat([self.dn(v) + self.pp, self.pq.expand(len(z), -1, -1)], 1), self.c1(b)
        for k in self.pb:
            h = k(h, c)
        return self.ao(h[:, -NA:]).float()

    def dual(self, b, x, a, t):
        """velocities of the future frames and of the actions at the same time t"""
        B, c = len(a), self.c1(b).expand(-1, H + 1, -1)
        tt = self.te(temb(torch.cat([torch.ones(B, 1, device=a.device), t[:, None].expand(-1, H)], 1)))
        v, hs = self.net(torch.cat([b["z"][:, :1], x], 1), c + tt, True)
        g = F.adaptive_avg_pool3d(hs[3].float().permute(0, 3, 1, 2).reshape(B, D, H + 1, 8, 8), (3, 2, 2)).flatten(1)
        return v[:, 1:], self.un(a, self.cx(g) + self.te(temb(t)) + self.c1(b)[:, 0])

    # ---------------------------------------------------------------- training
    def loss(self, b):
        m, a, z, B = self.m, b["a"], b["z"], len(b["a"])
        if m == "tracegen":
            if self.ph == 0:
                t, x, y = self.noisy(b["tr"])
                return F.mse_loss(self.tracer(b, x, t), y)
            return self.head.loss(a, self.trace_mem(b, b["tr"] + 0.1 * torch.randn_like(b["tr"])))
        if m == "flowaction3d":
            t, x, y = self.noisy(b["tr"])
            return F.mse_loss(self.tracer(b, x, t), y) + F.mse_loss(self.forward_flow(b, a), b["tr"])
        if m == "roboenvision":
            t, x, y = self.noisy(torch.cat([z[:, 4], z[:, 8]], 1))
            r = F.mse_loss(self.keys(b, x, t), y)
            s = 4 * int(torch.randint(2, (1,)))
            t, x, y = self.noisy(z[:, s + 1:s + 4])
            r = r + F.mse_loss(self.between(z[:, s], x, z[:, s + 4], t), y)
            w = torch.cat([z[:, :1], z[:, 1:] + 0.3 * torch.rand(B, 1, 1, 1, device=z.device) * torch.randn_like(z[:, 1:])], 1)
            return r + F.l1_loss(self.policy(b, w), a)
        t = 1 - torch.rand(B, device=a.device) ** (1 / 1.5)                                                      # vag: one time for both streams
        n, e = torch.randn_like(z[:, 1:]), torch.randn_like(a)
        k, q = t[:, None, None, None], t[:, None, None]
        v, u = self.dual(b, (1 - k) * n + k * z[:, 1:], (1 - q) * e + q * a, t)
        return F.mse_loss(v, z[:, 1:] - n) + F.mse_loss(u, a - e)

    # ---------------------------------------------------------------- test
    def predict(self, b):
        m, B, dev = self.m, len(b["z"]), b["z"].device
        if m in ("tracegen", "flowaction3d"):
            f = self.flow(lambda x, t: self.tracer(b, x, t), (B, 64, 8), dev)
            if m == "tracegen":
                mem = self.trace_mem(b, f)
                return self.flow(lambda x, t: self.head(x, t, mem), (B, NA, 7), dev)
            f, q = f.detach(), {k: v.detach() for k, v in b.items()}
            with torch.enable_grad():                                                                            # actions whose predicted motion matches the flow
                a = torch.zeros(B, NA, 7, device=dev, requires_grad=True)
                opt = torch.optim.Adam([a], 0.05)
                for _ in range(60):
                    e = ((self.forward_flow(q, a) - f) ** 2).mean((1, 2)) + 0.002 * (a ** 2).mean((1, 2)) + 0.002 * ((a[:, 1:] - a[:, :-1]) ** 2).mean((1, 2))
                    a.grad, = torch.autograd.grad(e.sum(), a)
                    opt.step()
            return a.detach()
        if m == "roboenvision":
            k = self.flow(lambda x, t: self.keys(b, x, t), (B, 128, 16), dev, 16)
            z = [b["z"][:, 0], k[:, :64], k[:, 64:]]
            g = [self.flow(lambda x, t, p=p: self.between(z[p], x, z[p + 1], t), (B, 3, 64, 16), dev) for p in (0, 1)]
            return self.policy(b, torch.cat([z[0][:, None], g[0], z[1][:, None], g[1], z[2][:, None]], 1))
        x, a = torch.randn(B, H, 64, 16, device=dev), torch.randn(B, NA, 7, device=dev)
        for i in range(16):
            v, u = self.dual(b, x, a, torch.full((B,), i / 16, device=dev))
            x, a = x + v / 16, a + u / 16
        return a


if __name__ == "__main__":
    import sys
    name = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else ""
    if name in ("tracegen", "flowaction3d"):
        R.EXTRA = traces
    R.Net, R.VQ, R.TWO = Net, (), TWO
    R.NOTES.clear()
    R.NOTES.update(NOTES)
    R.main()
