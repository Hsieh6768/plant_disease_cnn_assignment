"""从这里组织一次实验。修改 config.py 即可选择方案，无需解析命令行。"""
from config import Config
import csv
import json
import random
import torch
import numpy as np

from pathlib import Path
from datetime import datetime
from dataclasses import asdict

from data import build_dataloaders
from models import build_model
from train import build_criterion, build_optimizer_and_scheduler, fit
from test import evaluate_test
from visualize import (plot_history, plot_confusion_matrix, plot_prediction_examples)


def setup_device_and_seed(config):
    """选择可用设备并返回 torch.device。若指定 seed，设置随机种子。"""
    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if config.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    return device


def save_csv(path, records):
    """将列表中的字典记录保存为 CSV 文件。"""
    if not records:
        return

    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)


def run_experiment(config):
    """检查训练参数，准备设备和数据，创建模型，调用 train.fit。
    用验证集选择模型，方案确定后调用 test.evaluate_test 和绘图函数。
    返回可用于 experiments.py 的一条实验记录。"""
    # 检查实验参数
    if config.epochs is None or config.epochs <= 0:
        raise ValueError("训练轮次必须为正整数")
    if config.learning_rate is None or config.learning_rate <= 0:
        raise ValueError("学习率必须大于0")

    # 设置设备和随机种子
    device = setup_device_and_seed(config)

    print("=" * 70)
    print("实验配置")
    print("=" * 70)
    print("计算设备:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    print("模型:", config.model_name)
    print("数据增强:", config.augmentation)
    print("训练轮次:", config.epochs)
    print("批次大小:", config.batch_size)
    print("学习率:", config.learning_rate)
    print("随机种子:", config.seed)

    # 创建独立的实验输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = (
        f"{config.model_name}_"
        f"aug{int(config.augmentation)}_"
        f"{timestamp}"
    )
    output_dir = Path(config.output_dir) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=False)
    print("输出目录:", output_dir.resolve())

    # 加载数据
    data = build_dataloaders(config)
    train_loader = data["train_loader"]
    val_loader = data["val_loader"]
    test_loader = data["test_loader"]
    class_names = data["classes"]

    print("类别名称:", class_names)
    print("训练集数量:", len(train_loader.dataset))
    print("验证集数量:", len(val_loader.dataset))
    print("测试集数量:", len(test_loader.dataset))

    # 创建模型
    model = build_model(config).to(device)

    # 创建损失函数与优化器
    criterion = build_criterion(
        config,
        data["train_class_counts"],
        device
    )
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, config
    )

    # 开始训练
    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)
    train_result = fit(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        config,
        device
    )
    best_model = train_result["model"]
    history = train_result["history"]
    print("\n最佳轮次:", train_result["best_epoch"])
    print(f"最佳验证准确率: {train_result['val_accuracy']:.2%}")
    print(f"训练耗时: {train_result['training_seconds']:.2f} 秒")
    print(f"模型参数量: {train_result['parameters']:,}")

    # 保存最佳模型与训练历史
    torch.save(
        best_model.state_dict(),
        output_dir / "best.pth"
    )
    save_csv(output_dir / "history.csv", history)

    # 测试最佳模型
    print("\n" + "=" * 70)
    print("测试集评估")
    print("=" * 70)
    metrics, predictions = evaluate_test(
        best_model,
        test_loader,
        criterion,
        device,
        class_names
    )
    print(f"Test Loss:       {metrics['loss']:.4f}")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro-Precision: {metrics['precision']:.4f}")
    print(f"Macro-Recall:    {metrics['recall']:.4f}")
    print(f"Macro-F1:        {metrics['macro_f1']:.4f}")

    print("\n混淆矩阵（行表示真实类别，列表示预测类别）:")
    print(np.asarray(metrics["confusion_matrix"]))

    print("\n各类别评价指标:")
    for name, values in metrics["per_class"].items():
        print(
            f"{name:20s} "
            f"Precision: {values['precision']:.4f}  "
            f"Recall: {values['recall']:.4f}  "
            f"F1: {values['f1-score']:.4f}  "
            f"Support: {int(values['support'])}"
        )
    # 保存逐图预测结果
    save_csv(output_dir / "predictions.csv", predictions)
    # 整理实验记录
    record = {
        "model": config.model_name,
        "augmentation": config.augmentation,
        "config": asdict(config),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "classes": class_names,
        "best_epoch": train_result["best_epoch"],
        "val_accuracy": train_result["val_accuracy"],
        "test_accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "parameters": train_result["parameters"],
        "training_seconds": train_result["training_seconds"],
        "test_metrics": metrics
    }
    # 保存实验结果
    with open(
        output_dir / "results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(record, file, ensure_ascii=False, indent=4)

    # 绘制训练曲线
    plot_history(history, output_dir / "curves.png")
    # 绘制混淆矩阵
    plot_confusion_matrix(metrics["confusion_matrix"], class_names, output_dir / "confusion.png")
    # 展示正确预测样本
    plot_prediction_examples(predictions, class_names, output_dir / "correct.png", correct=True)
    # 展示错误预测样本
    plot_prediction_examples(predictions, class_names, output_dir / "errors.png", correct=False)
    print("\n" + "=" * 70)
    print("实验完成")
    print("结果保存至:", output_dir.resolve())
    print("=" * 70)

    return record


if __name__ == "__main__":
    run_experiment(Config())
