import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

loader = DataLoader(dataset, batch_size=64, shuffle=True)
images, labels = next(iter(loader))

model = MLP()
logits = model(images)

print("输入：", images.shape)
print("输出：", logits.shape)
print("标签：", labels.shape)

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, labels)

print("损失值：", loss.item())

model.zero_grad()
loss.backward()

print("第一层权重梯度平均绝对值：",
      model.net[1].weight.grad.abs().mean().item())

optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

before = model.net[1].weight.detach().clone()
optimizer.step()
after = model.net[1].weight.detach().clone()

print("参数是否发生变化：", not torch.equal(before, after))
print("参数平均变化量：", (after - before).abs().mean().item())