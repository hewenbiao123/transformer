"""将 TensorBoard 训练标量绘制并导出为 PNG。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 支持在无图形界面的环境中保存图片
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def plot_scalar(
        axis: Axes,
        accumulator: EventAccumulator,
        available_tags: set[str],
        tag: str,
        label: str,
        ) -> bool:
    """将一个标量序列画到坐标轴上；日志中没有该标签时返回 False。"""
    if tag not in available_tags:
        return False

    events = accumulator.Scalars(tag)
    if not events:
        return False

    steps = [event.step for event in events]
    values = [event.value for event in events]
    axis.plot(steps, values, marker="o", label=label)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="导出训练指标图为 PNG")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="训练运行目录，例如 outputs/small001",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG 输出路径；默认保存到 <run-dir>/results/training_metrics.png",
    )
    args = parser.parse_args()

    log_dir = args.run_dir / "logs"
    if not log_dir.is_dir():
        parser.error(f"找不到 TensorBoard 日志目录：{log_dir}")

    accumulator = EventAccumulator(
        str(log_dir),
        size_guidance={"scalars": 0},  # 读取全部标量记录
    )
    accumulator.Reload()
    available_tags = set(accumulator.Tags().get("scalars", []))

    expected_tags = {
        "train/epoch_loss",
        "validation/loss",
        "validation/CER",
        "validation/BLEU",
    }
    if not available_tags.intersection(expected_tags):
        parser.error(f"日志中没有找到训练指标：{log_dir}")

    output_path = args.output or args.run_dir / "results" / "training_metrics.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    has_train_loss = plot_scalar(
        axes[0], accumulator, available_tags, "train/epoch_loss", "Train loss"
    )
    has_validation_loss = plot_scalar(
        axes[0], accumulator, available_tags, "validation/loss", "Validation loss"
    )
    has_cer = plot_scalar(
        axes[1], accumulator, available_tags, "validation/CER", "Validation CER"
    )
    has_bleu = plot_scalar(
        axes[2], accumulator, available_tags, "validation/BLEU", "Validation BLEU"
    )

    panels = [
        (axes[0], "Loss", has_train_loss or has_validation_loss),
        (axes[1], "Validation CER", has_cer),
        (axes[2], "Validation BLEU", has_bleu),
    ]
    for axis, title, has_data in panels:
        axis.set_title(title)
        axis.set_ylabel("Value")
        axis.grid(True, alpha=0.3)
        if has_data:
            axis.legend()
        else:
            axis.text(
                0.5,
                0.5,
                "No data",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )

    axes[2].set_xlabel("Epoch")
    figure.suptitle(f"Training metrics: {args.run_dir.name}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved metrics figure to: {output_path}")


if __name__ == "__main__":
    main()

