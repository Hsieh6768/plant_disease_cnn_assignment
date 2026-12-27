"""模型对比表可手工整理。下面提供可选的代码整理方式。"""
import json
from copy import deepcopy
from pathlib import Path
from dataclasses import replace
from datetime import datetime
from statistics import mean, stdev
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config import Config
from main import run_experiment, save_csv, setup_device_and_seed
from models import build_model
from test import compute_metrics
from train import train_one_epoch, evaluate
from transforms import train_tf_aug, val_tf
from visualize import plot_history

# Task 2 消融实验随机种子
SEEDS = (42, 12, 27)
# 组别
GROUPS = {
    "D": (True, 0.3),
    "E": (False, 0.0),
    "F": (True, 0.0),
    "G": (False, 0.3),
}


def summarize_results(records):
    """每条记录包含模型与设置、val_accuracy、test_accuracy、parameters、
    training_seconds。可附加 Macro-F1 和混淆矩阵等，返回模型对比表。"""
    summary = []
    for record in records:
        metrics = record["test_metrics"]
        per_class = metrics["per_class"]
        matrix = metrics["confusion_matrix"]
        row = {
            "model": record["model"],
            "augmentation": record["augmentation"],
            "best_epoch": record["best_epoch"],
            "val_accuracy": record["val_accuracy"],
            "test_accuracy": record["test_accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "macro_f1": metrics["macro_f1"],
            "angular_leaf_spot_recall":
                per_class["angular_leaf_spot"]["recall"],
            "bean_rust_recall":
                per_class["bean_rust"]["recall"],
            "healthy_recall":
                per_class["healthy"]["recall"],
            "rust_to_spot": matrix[1][0],
            "rust_to_healthy": matrix[1][2],
            "parameters": record["parameters"],
            "training_seconds": record["training_seconds"]
        }
        summary.append(row)

    return summary


def custom_experiments(config):
    """Task 2 自主优化或 Task 3 对比与消融（选做加分）。
    自行选择改变的因素和对照条件，返回各组独立配置。"""
    experiments = [
        # B：simple cnn + 数据增强
        replace(
            config,
            model_name="simple",
            augmentation=True
        ),
        # C：improved cnn，不使用数据增强
        replace(
            config,
            model_name="improved",
            augmentation=False
        ),
        # D：improved cnn + 数据增强
        replace(
            config,
            model_name="improved",
            augmentation=True
        )
    ]
    return experiments


def run_task2():
    config = Config()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 查找 Task 1 基线实验结果
    baseline_files = sorted(output_dir.glob("simple_aug0_*/results.json"))
    if not baseline_files:
        raise FileNotFoundError("未找到 Task 1 基线实验结果")
    baseline_path = baseline_files[-1]
    with open(baseline_path, "r", encoding="utf-8") as file:
        baseline = json.load(file)
    print("已加载基线实验:", baseline_path)

    # 确认基线实验配置
    if baseline["model"] != "simple" or baseline["augmentation"]:
        raise ValueError("基线模型配置不正确")
    for key in [
        "epochs",
        "batch_size",
        "learning_rate",
        "seed",
        "image_size",
        "optimizer_name",
        "weight_decay"
    ]:
        if baseline["config"][key] != getattr(config, key):
            raise ValueError(f"基线实验参数不一致: {key}")
    records = [baseline]

    output_dir = output_dir / datetime.now().strftime("task2_%Y%m%d_%H%M%S_%f")
    output_dir.mkdir()
    config = replace(config, output_dir=str(output_dir))

    experiments = custom_experiments(config)
    for i, experiment_config in enumerate(experiments, start=1):
        print("\n" + "#" * 70)
        print(f"开始第 {i}/{len(experiments)} 组改进实验")
        print("模型:", experiment_config.model_name)
        print("数据增强:", experiment_config.augmentation)
        print("#" * 70)

        record = run_experiment(experiment_config)
        records.append(record)
        # 每完成一组就更新对比表
        summary = summarize_results(records)
        save_csv(
            output_dir / "task2_comparison.csv",
            summary
        )
    print("\n" + "=" * 90)
    print("Task 2 实验结果汇总")
    print("=" * 90)
    print(
        f"{'Model':<12}"
        f"{'Aug':<8}"
        f"{'Val Acc':<12}"
        f"{'Test Acc':<12}"
        f"{'Macro-F1':<12}"
        f"{'Params':<14}"
        f"{'Time(s)':<10}"
    )
    for row in summary:
        print(
            f"{row['model']:<12}"
            f"{str(row['augmentation']):<8}"
            f"{row['val_accuracy']:<12.4f}"
            f"{row['test_accuracy']:<12.4f}"
            f"{row['macro_f1']:<12.4f}"
            f"{row['parameters']:<14,}"
            f"{row['training_seconds']:<10.2f}"
        )

    print("\n全部实验完成！")
    print("对比表保存位置:", output_dir / "task2_comparison.csv")


def run_group(group, seed, root):
    """执行指定组别和随机种子下的单次消融实验。"""
    bn, drop = GROUPS[group]
    cfg = Config(
        model_name="improved",
        augmentation=True,
        seed=seed,
        use_batchnorm=bn,
        dropout=drop
    )
    device = setup_device_and_seed(cfg)
    folder = root / group / str(seed)
    folder.mkdir(parents=True)

    # 创建数据集
    data = Path(cfg.data_dir)
    train = ImageFolder(data / "train", transform=train_tf_aug)
    val = ImageFolder(data / "val", transform=val_tf)
    clean = ImageFolder(data / "train", transform=val_tf)
    assert train.class_to_idx == val.class_to_idx == clean.class_to_idx

    # 创建独立的随机数生成器控制样本顺序
    train_loader = DataLoader(
        train,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0
    )
    val_loader = DataLoader(
        val,
        batch_size=cfg.batch_size
    )
    clean_loader = DataLoader(
        clean,
        batch_size=cfg.batch_size
    )

    # 创建模型、损失函数和优化器
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate
    )

    history = []
    best_key = None
    start = perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        # 训练一个 Epoch
        t = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )
        # 验证模型
        v = evaluate(
            model,
            val_loader,
            criterion,
            device
        )
        # 计算验证集分类指标
        m = compute_metrics(
            v["y_true"],
            v["y_pred"],
            train.classes
        )
        history.append({
            "epoch": epoch,
            "train_loss": t["loss"],
            "val_loss": v["loss"],
            "train_accuracy": t["accuracy"],
            "val_accuracy": v["accuracy"],
            "val_f1": m["macro_f1"]
        })
        # 按 Macro-F1、准确率、损失依次选择最佳模型
        key = (
            m["macro_f1"],
            v["accuracy"],
            -v["loss"]
        )
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            state = deepcopy(model.state_dict())
            best_metrics = m
        print(
            f"{group} seed={seed} epoch={epoch:02d} "
            f"val_acc={v['accuracy']:.4f} "
            f"F1={m['macro_f1']:.4f}",
            flush=True
        )
    seconds = perf_counter() - start

    # 恢复最佳模型
    model.load_state_dict(state)

    # 重新评估未增强的训练集
    clean_acc = evaluate(
        model,
        clean_loader,
        criterion,
        device
    )["accuracy"]

    # 保存模型和训练记录
    torch.save(state, folder / "best.pth")
    save_csv(folder / "history.csv", history)
    plot_history(history, folder / "curves.png")

    # 保存验证集评价指标
    (folder / "metrics.json").write_text(
        json.dumps(best_metrics, indent=2),
        encoding="utf-8"
    )

    return {
        "group": group,
        "seed": seed,
        "bn": bn,
        "dropout": drop,
        "best_epoch": best_epoch,
        "val_f1": best_key[0],
        "val_acc": best_key[1],
        "val_loss": -best_key[2],
        "clean_acc": clean_acc,
        "gap": clean_acc - best_key[1],
        "rust_recall": best_metrics["per_class"]["bean_rust"]["recall"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": seconds
    }


def run_task2_ablation():
    """批量执行 Task 2 消融实验并统计结果。"""
    root = Path(Config().output_dir) / datetime.now().strftime("task2_ablation_%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    rows = []
    summary = []
    for group in GROUPS:
        print("\n" + "=" * 70)
        print(f"开始消融实验 {group}")
        print("=" * 70)

        part = []
        for seed in SEEDS:
            row = run_group(group, seed, root)
            part.append(row)
            rows.append(row)
            # 每完成一次训练就保存详细记录
            save_csv(root / "runs.csv", rows)
        # 统计每组实验的均值和样本标准差
        stats = {"group": group}
        for key in (
                "val_f1",
                "val_acc",
                "val_loss",
                "clean_acc",
                "gap",
                "rust_recall",
                "seconds"
        ):
            values = [r[key] for r in part]
            stats[key] = mean(values)
            stats[key + "_sd"] = stdev(values)
        summary.append(stats)

        # 每完成一组实验就更新汇总表
        save_csv(
            root / "task2_ablation.csv",
            summary
        )

    print("\n" + "=" * 90)
    print("Task 2 消融实验结果汇总")
    print("=" * 90)
    print(
        f"{'Group':<8}"
        f"{'Val F1':<12}"
        f"{'F1 SD':<12}"
        f"{'Val Acc':<12}"
        f"{'Clean Acc':<12}"
        f"{'Gap':<12}"
        f"{'Rust Recall':<14}"
    )
    for row in summary:
        print(
            f"{row['group']:<8}"
            f"{row['val_f1']:<12.4f}"
            f"{row['val_f1_sd']:<12.4f}"
            f"{row['val_acc']:<12.4f}"
            f"{row['clean_acc']:<12.4f}"
            f"{row['gap']:<12.4f}"
            f"{row['rust_recall']:<14.4f}"
        )
    print("\n消融实验完成！")
    print("结果目录:", root.resolve())


if __name__ == "__main__":
    # run_task2()
    run_task2_ablation()
