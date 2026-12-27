"""学生完成训练流程。文档仅提供类别加权损失的示例代码。"""
import torch
import torch.nn as nn
from copy import deepcopy
from time import perf_counter


def reference_weighted_loss(device):
    """【文档参考代码】示例权重，不是根据Beans数据验证后的最优值。
    顺序必须对应train_dataset.classes，不得直接假定中文介绍中的类别顺序。
    """
    class_weights = torch.tensor([1.0, 1.3, 1.2]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    return criterion

def build_criterion(config, train_class_counts, device):
    """基线使用交叉熵，直接输入 logits。Task 3 可按实际类别顺序设计加权方案。"""
    if config.use_class_weights:
        raise NotImplementedError("暂未实现类别加权损失")
    criterion = nn.CrossEntropyLoss()
    return criterion


def build_optimizer_and_scheduler(model, config):
    """返回 (optimizer, scheduler)。基线使用 Adam，未选用调度器时返回 (optimizer, None)。"""
    if config.optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器: {config.optimizer_name}")
    if config.scheduler_name is not None:
        raise NotImplementedError("暂未实现学习率调度器")
    scheduler = None
    return optimizer, scheduler


def train_one_epoch(model, loader, criterion, optimizer, device):
    """切换到训练模式并更新参数。返回含 loss、accuracy 的字典。"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        # 清除上一批次的梯度
        optimizer.zero_grad()
        # 前向传播
        outputs = model(images)
        # 计算损失
        loss = criterion(outputs, labels)
        # 反向传播
        loss.backward()
        # 更新模型参数
        optimizer.step()
        # 统计损失和正确分类数量
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size
    return {"loss": total_loss / total, "accuracy": correct / total}


def evaluate(model, loader, criterion, device):
    """验证与测试共用。使用评估模式，关闭梯度，返回含 loss、accuracy、
    y_true、y_pred、y_prob 的字典，保留样本顺序。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    y_true = []
    y_pred = []
    y_prob = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (predictions == labels).sum().item()
            total += batch_size

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
            y_prob.extend(probabilities.cpu().tolist())
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
    """逐轮调用 train_one_epoch 和 evaluate，记录训练耗时与参数量。
    history 每轮保存 epoch、train_loss、val_loss、train_accuracy、val_accuracy。
    返回含 model、history、val_accuracy、training_seconds、parameters 的字典。
    返回模型与 val_accuracy 应对应同一轮，勿用测试集挑选模型。"""
    history = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state = None
    parameters = sum(p.numel() for p in model.parameters())

    start_time = perf_counter()
    for epoch in range(1, config.epochs + 1):
        # 训练
        train_result = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # 验证
        val_result = evaluate(model, val_loader, criterion, device)
        # 保存每轮训练记录
        history.append({
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "val_loss": val_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "val_accuracy": val_result["accuracy"]
        })
        # 根据验证集准确率保存最佳模型
        improved = val_result["accuracy"] > best_accuracy
        if improved:
            best_accuracy = val_result["accuracy"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        # 更新学习率
        if scheduler is not None:
            scheduler.step()
        print(
            f"Epoch [{epoch:02d}/{config.epochs}]  "
            f"Train Loss: {train_result['loss']:.4f}  "
            f"Train Acc: {train_result['accuracy']:.2%}  "
            f"Val Loss: {val_result['loss']:.4f}  "
            f"Val Acc: {val_result['accuracy']:.2%}"
            + ("  *" if improved else ""),
            flush=True
        )
    training_seconds = perf_counter() - start_time

    # 恢复验证集准确率最高的模型
    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "val_accuracy": best_accuracy,
        "training_seconds": training_seconds,
        "parameters": parameters
    }
