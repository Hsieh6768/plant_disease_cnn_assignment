from .simple_cnn import SimpleCNN
from .improved_cnn import ImprovedCNN


def build_model(config):
    """按 model_name 返回对应网络。SimpleCNN 的参考输入为 128×128。
    仅在自行扩展模型构造函数后传入相应开关。"""
    if config.model_name == "simple":
        if config.image_size != 128:
            raise ValueError("SimpleCNN 要求输入图像尺寸为 128×128")
        return SimpleCNN(num_classes=config.num_classes)
    elif config.model_name == "improved":
        return ImprovedCNN(
            num_classes=config.num_classes,
            use_batchnorm=True if config.use_batchnorm is None else config.use_batchnorm,
            dropout=0.3 if config.dropout is None else config.dropout
        )
    else:
        raise ValueError(f"不支持的模型名称: {config.model_name}")
