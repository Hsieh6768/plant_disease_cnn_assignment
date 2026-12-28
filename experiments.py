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
from models.optimized_cnn import OptimizedCNN
from transforms import build_custom_transforms
from test import evaluate_test
from visualize import plot_confusion_matrix, plot_prediction_examples

# Task 2 消融实验随机种子
SEEDS = (42, 12, 27)
# 组别
GROUPS = {
    "D": (True, 0.3),
    "E": (False, 0.0),
    "F": (True, 0.0),
    "G": (False, 0.3),
}
# Task 3 实验配置：全图增强、池化方式、训练轮次、余弦退火、残差块
TASK3 = {
    "H": (False, "avg", 30, False, False),
    "I": (False, "avg", 30, True,  False),
    "J": (True,  "avg", 30, True,  False),
    "K": (True,  "max", 30, True,  False),
    "L": (True,  "top", 30, True,  False),
    "M": (True,  "top", 30, True,  True),
    "N": (True, "max", 30, True, True),
    "O": (True, "avg", 30, True, True),
    "P": (False, "top", 30, True, True),
    "Q": (True, "top", 30, False, True),
}
# Task 3 混合池化权重优化
POOL_ALPHA = {
    "R": 0.50,
    "S": 0.75,
    "T": 1.00,
    "U": None
}
TASK3.update({
    group: TASK3["M"]
    for group in POOL_ALPHA
})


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
        save_csv(output_dir / "task2_comparison.csv", summary)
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


def make_model(group, cfg):
    if group in TASK3:
        _, pool, _, _, residual = TASK3[group]
        if pool != "avg" or residual:
            return OptimizedCNN(cfg.num_classes, pool, residual, alpha=POOL_ALPHA.get(group, 0.25))
    return build_model(cfg)


def run_group(group, seed, root):
    """执行指定组别和随机种子下的单次消融实验。"""
    bn, drop = GROUPS["D"] if group in TASK3 else GROUPS[group]
    full, _, epochs, cosine, _ = TASK3.get(group, (False, "avg", Config().epochs, False, False))
    cfg = Config(
        model_name="improved",
        augmentation=True,
        seed=seed,
        use_batchnorm=bn,
        dropout=drop,
        epochs=epochs
    )
    device = setup_device_and_seed(cfg)
    folder = root / group / str(seed)
    folder.mkdir(parents=True)

    # 创建数据集
    data = Path(cfg.data_dir)
    tf = build_custom_transforms(cfg) if full else train_tf_aug
    train = ImageFolder(data / "train", transform=tf)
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
    model = make_model(group, cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate
    )
    scheduler = None
    if cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)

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
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": t["loss"],
            "val_loss": v["loss"],
            "train_accuracy": t["accuracy"],
            "val_accuracy": v["accuracy"],
            "val_f1": m["macro_f1"]
        })

        if group in TASK3:
            with torch.no_grad():
                history[-1]["alpha"] = (float(model.pool_alpha()) if isinstance(model, OptimizedCNN) else 0.0)

        if scheduler is not None:
            scheduler.step()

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
        "best_alpha": history[best_epoch - 1].get("alpha"),
        "last_alpha": history[-1].get("alpha"),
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
        save_csv(root / "task2_ablation.csv", summary)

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


def run_task3(groups="HIJKLM"):
    root = Path(Config().output_dir) / datetime.now().strftime("task3_%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    rows = []
    summary = []
    for group in groups:
        part = []
        for seed in SEEDS:
            row = run_group(group, seed, root)
            part.append(row)
            rows.append(row)
            save_csv(root / "runs.csv", rows)

        full, pool, epochs, cosine, residual = TASK3[group]
        alpha = 0.0 if pool == "avg" else POOL_ALPHA.get(group, 0.25)
        stats = {
            "group": group,
            "augmentation": "full" if full else "crop",
            "pool": pool,
            "alpha_init": 0.25 if alpha is None else alpha,
            "learnable": alpha is None,
            "epochs": epochs,
            "schedule": "cosine" if cosine else "fixed",
            "residual": residual,
            "parameters": part[0]["parameters"]
        }

        for key in (
                "best_alpha",
                "last_alpha",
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
        save_csv(root / "task3_comparison.csv", summary)

    best = max(
        summary,
        key=lambda r: (
            r["val_f1"],
            r["val_acc"],
            -r["val_loss"]
        )
    )
    save_csv(root / "selection.csv", [best])
    print("本批次验证集最优组", best["group"])
    print("结果目录", root.resolve())


def test_winner(group, root):
    cfg = Config(model_name="improved", use_batchnorm=True, dropout=0.3)
    device = setup_device_and_seed(cfg)
    ds = ImageFolder(Path(cfg.data_dir) / "test",transform=val_tf)

    assert ds.classes == ["angular_leaf_spot","bean_rust","healthy"]

    loader = DataLoader(ds,batch_size=cfg.batch_size,shuffle=False)
    rows = []
    for seed in SEEDS:
        folder = root / group / str(seed)
        model = make_model(group, cfg)
        model.load_state_dict(torch.load(folder / "best.pth",map_location="cpu",weights_only=True))
        m, pred = evaluate_test(
            model.to(device),
            loader,
            nn.CrossEntropyLoss(),
            device,
            ds.classes
        )
        cm = m["confusion_matrix"]
        rows.append({
            "group": group,
            "seed": seed,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "macro_f1": m["macro_f1"],
            "rust_recall": m["per_class"]["bean_rust"]["recall"],
            "rust_to_spot": cm[1][0],
            "rust_to_healthy": cm[1][2]
        })
        save_csv(root / "test_runs.csv", rows)
        save_csv(folder / "predictions.csv", pred)
        (folder / "test_metrics.json").write_text(
            json.dumps(m, indent=2),
            encoding="utf-8"
        )
        if seed == SEEDS[0]:
            plot_confusion_matrix(
                cm,
                ds.classes,
                folder / "confusion.png"
            )
            for ok, name in [
                (True, "correct.png"),
                (False, "errors.png")
            ]:
                plot_prediction_examples(
                    pred,
                    ds.classes,
                    folder / name,
                    correct=ok
                )
    for key in ("accuracy", "macro_f1", "rust_recall"):
        values = [r[key] for r in rows]
        print(
            f"{key}: "
            f"{mean(values):.4f} ± {stdev(values):.4f}"
        )


def run_final_test():
    """只评估已保存的 D～U 权重。最终方案 Q 已由验证集确定。"""
    import shutil

    cfg = Config(model_name="improved")
    base = Path(cfg.output_dir)
    batches = {
        "DEFG": "task2_ablation_20261227_174428_982724",
        "HIJKLM": "task3_20261227_201958_507083",
        "NOPQ": "task3_20261227_222721_753146",
        "RSTU": "task3_20261227_233515_838187",
    }
    paths = {
        (group, seed): base / batch / group / str(seed) / "best.pth"
        for groups, batch in batches.items()
        for group in groups for seed in SEEDS
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 个权重，请核对 batches 中的目录名。\n" + "\n".join(missing))

    device = setup_device_and_seed(cfg)
    ds = ImageFolder(Path(cfg.data_dir) / "test", transform=val_tf)
    expected = ["angular_leaf_spot", "bean_rust", "healthy"]
    if ds.classes != expected or [ds.targets.count(i) for i in range(3)] != [43, 43, 42]:
        raise ValueError("测试集类别顺序或样本数与原实验不符")

    # 128 张测试图仅预处理一次，保留原始路径和顺序供 evaluate_test 使用。
    class CachedTestSet:
        def __init__(self, dataset):
            self.samples = dataset.samples
            self.items = [dataset[i] for i in range(len(dataset))]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    loader = DataLoader(CachedTestSet(ds), batch_size=cfg.batch_size, shuffle=False)
    root = base / datetime.now().strftime("final_test_%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    rows, summary = [], []
    for groups in batches:
        for group in groups:
            bn, drop = GROUPS.get(group, GROUPS["D"])
            model_cfg = replace(cfg, use_batchnorm=bn, dropout=drop)
            part = []
            for seed in SEEDS:
                path = paths[group, seed]
                model = make_model(group, model_cfg)
                state = torch.load(path, map_location="cpu", weights_only=True)
                model.load_state_dict(state, strict=True)
                metrics, pred = evaluate_test(model.to(device), loader, nn.CrossEntropyLoss(), device, ds.classes)
                folder = root / group / str(seed)
                folder.mkdir(parents=True)
                save_csv(folder / "predictions.csv", pred)
                (folder / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                cm = metrics["confusion_matrix"]
                per = metrics["per_class"]
                row = {
                    "group": group, "seed": seed,
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "macro_f1": metrics["macro_f1"],
                    "loss": metrics["loss"],
                    "spot_recall": per["angular_leaf_spot"]["recall"],
                    "rust_recall": per["bean_rust"]["recall"],
                    "healthy_recall": per["healthy"]["recall"],
                    "rust_to_spot": cm[1][0], "rust_to_healthy": cm[1][2],
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "checkpoint": str(path.relative_to(base))
                }
                rows.append(row)
                part.append(row)
                save_csv(root / "test_runs.csv", rows)
                print(f"[{len(rows)}/{len(paths)}] {group} seed={seed} "
                      f"Acc={row['accuracy']:.4f} F1={row['macro_f1']:.4f}", flush=True)

                if group == "Q" and seed == 42:
                    plot_confusion_matrix(cm, ds.classes, folder / "confusion.png")
                    for ok, name in [(True, "correct.png"), (False, "errors.png")]:
                        plot_prediction_examples(pred, ds.classes, folder / name, correct=ok)

            stats = {"group": group, "parameters": part[0]["parameters"]}
            for key in ("accuracy", "precision", "recall", "macro_f1", "loss",
                        "spot_recall", "rust_recall", "healthy_recall",
                        "rust_to_spot", "rust_to_healthy"):
                values = [r[key] for r in part]
                stats[key] = mean(values)
                stats[key + "_sd"] = stdev(values)
            summary.append(stats)
            save_csv(root / "test_summary.csv", summary)

    q = next(r for r in summary if r["group"] == "Q")
    lines = [
        "## 最终测试集评价", "",
        "在查看本轮测试成绩前，已按平均验证集 Macro-F1 选定 Q。"
        "各组分别加载种子 42、12、27 的最佳验证权重，对相同的 128 张测试图像进行评价。"
        "表中报告三次结果的均值与样本标准差，精确率、召回率和 F1 均采用宏平均。"
        "前期已使用部分测试结果分析错误，本次结果属于同一测试集上的统一比较。", "",
        "| 组别 | 准确率 | 宏精确率 | 宏召回率 | Macro-F1 | 锈病召回率 |",
        "|---|---:|---:|---:|---:|---:|"
    ]
    for r in summary:
        cells = [
            f"{r[k]:.2%} ± {r[k + '_sd']:.2%}"
            for k in ("accuracy", "precision", "recall", "macro_f1", "rust_recall")
        ]
        lines.append("| " + r["group"] + " | " + " | ".join(cells) + " |")
    lines.extend([
        "", "### Q 组的分类表现", "",
        f"Q 组的测试准确率为 {q['accuracy']:.2%}，Macro-F1 为 {q['macro_f1']:.2%}。"
        f"角斑病、锈病和健康叶片的召回率分别为 {q['spot_recall']:.2%}、"
        f"{q['rust_recall']:.2%} 和 {q['healthy_recall']:.2%}。"
        f"在 43 张锈病图片中，每次平均有 {q['rust_to_spot']:.2f} 张被分为角斑病，"
        f"{q['rust_to_healthy']:.2f} 张被分为健康。下图固定展示种子 42 的结果。", "",
        "![Q 组测试集混淆矩阵](Q/42/confusion.png)", "",
        "![Q 组正确识别样例](Q/42/correct.png)", "",
        "![Q 组错误识别样例](Q/42/errors.png)"
    ])
    (root / "test_section.md").write_text("\n".join(lines), encoding="utf-8")
    archive = shutil.make_archive(str(root), "zip", root.parent, root.name)
    print(f"预选模型 Q 的测试 Macro-F1 为 {q['macro_f1']:.2%} ± {q['macro_f1_sd']:.2%}")
    print("结果压缩包", Path(archive).resolve())


if __name__ == "__main__":
    # run_task2()
    # run_task2_ablation()
    # run_task3("RSTU")   # 输入要运行的实验对应的字母编号
    run_final_test()

