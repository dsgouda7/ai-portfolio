from torch import nn

class FeedForward(nn.Module):
    def __init__(self, d_model:int, mlp_ratio=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model*mlp_ratio, d_model)
        )

    def forward(self, x):
        return self.net(x)