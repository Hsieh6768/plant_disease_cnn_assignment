"""数据加载：reference_loaders为文档代码的函数封装；正式接口由学生完成。"""
from pathlib import Path
from collections import Counter
from torchvision import datasets
from torch.utils.data import DataLoader
from transforms import train_tf, build_transforms


def reference_loaders():
    """【文档参考代码】仅将路径调整到本项目datasets/beans下。
    不在模块导入时执行；此示例不承担最终配置化和数据检查。
    """
    train_dataset = datasets.ImageFolder('datasets/beans/train', transform=train_tf)
    val_dataset = datasets.ImageFolder('datasets/beans/val', transform=train_tf)
    test_dataset = datasets.ImageFolder('datasets/beans/test', transform=train_tf)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(train_dataset.classes)
    return train_loader, val_loader, test_loader


def build_dataloaders(config):
    """使用 build_transforms 和 ImageFolder，检查类别编号、样本数及首批形状。
    返回含 train_loader、val_loader、test_loader、classes、class_to_idx、
    train_class_counts 的字典。仅打乱训练集。若自定义 sampler，关闭 shuffle。
    类别频数按训练集的类别编号排列。"""
    train_transform, eval_transform = build_transforms(config)
    data_dir = Path(config.data_dir)
    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=eval_transform)

    if not (train_dataset.class_to_idx == val_dataset.class_to_idx == test_dataset.class_to_idx):
        raise ValueError("训练集、验证集和测试集的类别映射不一致")
    if len(train_dataset.classes) != config.num_classes:
        raise ValueError("数据集类别数量与配置不一致")

    counts = Counter(train_dataset.targets)
    train_class_counts = [counts[i] for i in range(config.num_classes)]
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "classes": train_dataset.classes,
        "class_to_idx": train_dataset.class_to_idx,
        "train_class_counts": train_class_counts
    }


def build_custom_sampler(train_dataset, config):
    """Task 3 采样方向。仅按所选方案实现，返回训练集采样器。"""
    raise NotImplementedError("TODO build_custom_sampler")


# test
if __name__ == "__main__":
    from config import Config

    config = Config()
    data = build_dataloaders(config)

    print("类别名称:", data["classes"])
    print("类别映射:", data["class_to_idx"])
    print("训练集各类别样本数:", data["train_class_counts"])

    for name in ["train_loader", "val_loader", "test_loader"]:
        loader = data[name]

        images, labels = next(iter(loader))

        print(f"{name}")
        print("样本数量:", len(loader.dataset))
        print("批次数量:", len(loader))
        print("图像形状:", images.shape)
        print("标签形状:", labels.shape)
        print("图像数据类型:", images.dtype)
        print("标签数据类型:", labels.dtype)
        print("首批标签:", labels.tolist())

        assert images.shape[1:] == (3, 128, 128)
        assert images.shape[0] == labels.shape[0]
