"""模型对比表可手工整理。下面提供可选的代码整理方式。"""
import json
from pathlib import Path
from dataclasses import replace

from config import Config
from main import run_experiment, save_csv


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


if __name__ == "__main__":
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