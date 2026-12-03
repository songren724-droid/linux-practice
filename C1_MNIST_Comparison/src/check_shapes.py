import torch
from torch import nn

x = torch.zeros(10, 8, 2, 2)
y = nn.Flatten()(x)
print(y.shape)
images = torch.zeros(64, 1, 28, 28)

conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
features = conv(images)

print("卷积后：", features.shape)
pool = nn.MaxPool2d(kernel_size=2)
pooled = pool(features)

print("池化后：", pooled.shape)
block2 = nn.Sequential(
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2)
)

features2 = block2(pooled)
print("第二个模块后：", features2.shape)
classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10)
)

logits = classifier(features2)
print("分类输出：", logits.shape)