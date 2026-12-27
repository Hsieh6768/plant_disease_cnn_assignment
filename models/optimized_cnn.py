"""Task 3 轻量化方向。只在自行设计网络时填写，其他方向可复用现有模型。"""
import torch
import torch.nn as nn
from .improved_cnn import ImprovedCNN


class OptimizedCNN(nn.Module):
    def __init__(self, num_classes=3, pool="max", residual=False, alpha=0.25):
        super().__init__()
        base = ImprovedCNN(num_classes=num_classes)
        self.features = base.features[:-1]
        self.classifier = base.classifier
        self.pool = pool

        self.fixed_alpha = alpha
        self.alpha_logit = None
        if alpha is None:
            self.alpha_logit = nn.Parameter(torch.logit(torch.tensor(0.25)))
        elif not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha 必须在 [0, 1] 内")

        self.block = None
        if residual:
            self.block = nn.Sequential(
                nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Conv2d(128, 128, 1, bias=False),
                nn.BatchNorm2d(128)
            )

    def pool_alpha(self):
        if self.pool == "avg":
            return 0.0
        if self.alpha_logit is not None:
            return self.alpha_logit.sigmoid()
        return self.fixed_alpha

    def forward(self, x):
        """输入 [N, 3, H, W]，输出 [N, num_classes] 的 logits。"""
        x = self.features(x)
        if self.block is not None:
            x = (x + self.block(x)).relu()
        z = x.flatten(2)
        avg = z.mean(dim=2)
        if self.pool == "avg":
            return self.classifier(avg)
        if self.pool == "max":
            local = z.max(dim=2).values
        elif self.pool == "top":
            k = max(1, round(z.size(2) * 0.05))
            local = z.topk(k, dim=2).values.mean(dim=2)
        else:
            raise ValueError(self.pool)
        alpha = self.pool_alpha()
        return self.classifier((1 - alpha) * avg + alpha * local)
