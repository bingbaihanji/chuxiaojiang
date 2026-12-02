"""神经网络包：ResNet 双头与评估接口。"""

from chuxiaojiang.network.resnet import PolicyValueNet, ResidualBlock, build_model

__all__ = ["PolicyValueNet", "ResidualBlock", "build_model"]
