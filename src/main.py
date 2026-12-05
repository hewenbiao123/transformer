import argparse
from pathlib import Path

from src.config import load_config


def main() -> None:
    """
    ### 参数：
    1. 训练：--mode train --config configs/*.yaml
    2. 翻译：--mode cli -- config configs/*.yaml
    """
    parser = argparse.ArgumentParser(description="Transformer 训练与终端翻译")
    parser.add_argument(
        "--mode",
        choices=["train", "cli"],
        required=True,
        help="运行模式：train 训练，cli 终端翻译",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML 配置文件路径",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="CLI 模式使用的 checkpoint；省略时加载 best_model.pt",
    )
    args = parser.parse_args()

    if args.mode == "train" and args.checkpoint is not None:
        parser.error("训练恢复请设置 YAML 中的 resume_from。")

    tokenizer_config, data_config, model_config, train_config = load_config(args.config)

    if args.mode == "train":
        from src.training.train import train

        train(
            tokenizer_config=tokenizer_config,
            data_config=data_config,
            model_config=model_config,
            train_config=train_config,
        )
    else:
        from src.inference.translate import run_cli

        run_cli(
            tokenizer_config=tokenizer_config,
            data_config=data_config,
            model_config=model_config,
            train_config=train_config,
            checkpoint_path=args.checkpoint,
        )


if __name__ == "__main__":
    main()