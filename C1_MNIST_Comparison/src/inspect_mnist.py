from torchvision import datasets, transforms
from torch.utils.data import DataLoader

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

loader = DataLoader(dataset, batch_size=64, shuffle=True)
images, labels = next(iter(loader))

print("图片：", images.shape)
print("标签：", labels.shape)
print("前 8 个标签：", labels[:8])