from pathlib import Path
import matplotlib.pyplot as plt

epochs = [1, 2, 3, 4, 5]
mlp_losses = [0.3464, 0.1554, 0.1062, 0.0794, 0.0623]
cnn_losses = [0.2416, 0.0665, 0.0498, 0.0403, 0.0341]

plt.plot(epochs, mlp_losses, "o-", label="MLP")
plt.plot(epochs, cnn_losses, "o-", label="CNN")
plt.xlabel("Epoch")
plt.ylabel("Average training loss")
plt.xticks(epochs)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

output_dir = Path(__file__).resolve().parent.parent / "images"
output_dir.mkdir(exist_ok=True)
plt.savefig(output_dir / "training_loss.png", dpi=150)
print("图片已保存到：", output_dir / "training_loss.png")