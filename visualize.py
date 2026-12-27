"""绘图框架；图中要有标题、坐标名称、类别名称及图例。"""
import random
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history(history, output_path):
    """TODO：绘制训练/验证loss与accuracy曲线。"""
    epochs = [item["epoch"] for item in history]

    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]

    train_acc = [item["train_accuracy"] for item in history]
    val_acc = [item["val_accuracy"] for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 损失曲线
    axes[0].plot(
        epochs, train_loss, "o-",
        label="Training", color="#247BA0"
    )
    axes[0].plot(
        epochs, val_loss, "s-",
        label="Validation", color="#E76F51"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 准确率曲线
    axes[1].plot(
        epochs, train_acc, "o-",
        label="Training", color="#247BA0"
    )
    axes[1].plot(
        epochs, val_acc, "s-",
        label="Validation", color="#E76F51"
    )

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(epochs)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_confusion_matrix(matrix, class_names, output_path):
    """TODO：绘制混淆矩阵，注明是否归一化，保持类别顺序一致。"""
    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(matrix),
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=20
    )

    ax.set_title("Test Set Confusion Matrix (Counts)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_prediction_examples(predictions, class_names, output_path,
                             correct=False, max_images=9):
    """TODO：读取逐图预测记录，展示正确/错误样本及真实、预测类别。
    优先读取原图；若使用归一化张量需反归一化。没有错误样本时合理提示。
    """
    # 筛选正确或错误预测样本
    candidates = [
        item for item in predictions
        if (item["true_label"] == item["pred_label"]) == correct
    ]

    # 随机选取样本
    rng = random.Random(42)

    examples = rng.sample(
        candidates,
        min(max_images, len(candidates))
    )

    cols = 3
    rows = max(1, (len(examples) + cols - 1) // cols)

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(12, 4 * rows),
        squeeze=False
    )

    title = "Correct Predictions" if correct else "Incorrect Predictions"

    fig.suptitle(title, fontsize=16, fontweight="bold")

    for ax in axes.flat:
        ax.axis("off")

    if not examples:
        fig.text(
            0.5, 0.5,
            "No matching samples",
            ha="center",
            fontsize=14
        )

    for ax, item in zip(axes.flat, examples):
        with Image.open(item["path"]) as image:
            ax.imshow(image.convert("RGB"))

        true_name = class_names[item["true_label"]]
        pred_name = class_names[item["pred_label"]]
        confidence = item["confidence"]

        ax.set_title(
            f"True: {true_name}\n"
            f"Pred: {pred_name} ({confidence:.1%})",
            fontsize=11,
            color="darkgreen" if correct else "darkred"
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
