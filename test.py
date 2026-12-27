"""由 main.py 调用。复用 train.evaluate，无需额外命令行入口。"""
from train import evaluate
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)


def compute_metrics(y_true, y_pred, class_names):
    """返回 accuracy、precision、recall、macro_f1、confusion_matrix 和 per_class。
    明确精确率、召回率的平均方式。矩阵按类别编号排列，真实为行、预测为列。"""
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)
    precision = report["macro avg"]["precision"]
    recall = report["macro avg"]["recall"]
    macro_f1 = report["macro avg"]["f1-score"]
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )
    per_class = {
        name: report[name]
        for name in class_names
    }
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class
    }


def evaluate_test(model, test_loader, criterion, device, class_names):
    """调用 evaluate 和 compute_metrics，返回 (metrics, predictions)。
    predictions 为逐图记录列表，每条含 path、true_label、pred_label、confidence。
    使用未打乱的测试集对齐图像路径，供 visualize.py 使用。"""
    result = evaluate(model, test_loader, criterion, device)
    metrics = compute_metrics(
        result["y_true"],
        result["y_pred"],
        class_names
    )
    metrics["loss"] = result["loss"]

    predictions = []
    for i, (path, label) in enumerate(test_loader.dataset.samples):
        true_label = result["y_true"][i]
        pred_label = result["y_pred"][i]
        if label != true_label:
            raise ValueError("测试集图片路径与标签顺序不一致")
        confidence = result["y_prob"][i][pred_label]
        predictions.append({
            "path": path,
            "true_label": true_label,
            "pred_label": pred_label,
            "confidence": confidence
        })
    return metrics, predictions
