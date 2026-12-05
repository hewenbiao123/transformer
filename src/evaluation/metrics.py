"""翻译指标：字符错误率 CER 与中文 BLEU-4。"""

from sacrebleu.metrics.bleu import BLEU
from torchmetrics.text import CharErrorRate


def compute_cer(
        predictions: list[str],
        references: list[str],
        ) -> float:
    if not predictions or len(predictions) != len(references):
        raise ValueError("预测与参考文本必须非空，并且样本数一致。")
    if not any(text.strip() for text in references):
        raise ValueError("参考文本不能全部为空。")

    metric: CharErrorRate = CharErrorRate()
    return float(metric(predictions, references).item())


def compute_bleu(
        predictions: list[str],
        references: list[str],
        ) -> float:
    if not predictions or len(predictions) != len(references):
        raise ValueError("预测与参考文本必须非空，并且样本数一致。")
    if not any(text.strip() for text in references):
        raise ValueError("参考文本不能全部为空。")

    metric: BLEU = BLEU(
        tokenize="zh",
        smooth_method="none",
        effective_order=False,
    )

    # 外层表示参考译文集合；当前只有一套参考译文。
    return float(metric.corpus_score(predictions, [references]).score)
