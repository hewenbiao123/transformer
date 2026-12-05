import torch
import json
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from src.models.transformer import Transformer 
from src.evaluation.metrics import compute_bleu, compute_cer
from src.inference.greedy_decode import greedy_decode


@torch.no_grad()
def evaluate(
        test_dataloader: DataLoader,
        model: Transformer, 
        target_tokenizer: Tokenizer,
        decoder_seq_len: int,
        device: torch.device,
        result_dir: Path,
        num_examples: int = 3
        ) -> dict[str, float]:
    """ 在测试集上生成译文，计算指标并保存结果 """

    model.eval()
    result_dir.mkdir(parents=True, exist_ok=True)

    predictions: list[str] = []
    references: list[str] = []
    prediction_path: Path = result_dir / "test_predictions.jsonl"

    with prediction_path.open("w", encoding="utf-8") as file:

        # desc: 进度条左侧描述；unit：处理单位
        batch_iterator = tqdm(test_dataloader, desc="Testing", unit="sample")

        for sample_index, batch in enumerate(batch_iterator):
            
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            output_token_ids = greedy_decode(model, encoder_input, encoder_mask, target_tokenizer, decoder_seq_len, device)

            source_text = batch["source_text"][0]
            reference = batch["target_text"][0]
            # tokenizer 要求数据在 cpu，且类型为 list
            prediction = target_tokenizer.decode(output_token_ids.cpu().tolist(), skip_special_tokens=True)

            references.append(reference)
            predictions.append(prediction)

            record = {
                "source": source_text,
                "reference": reference,
                "prediction": prediction,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

            if sample_index < num_examples:
                tqdm.write(
                    f"\nsource text: {source_text}\n"
                    f"reference: {reference}\n"
                    f"prediction: {prediction}\n"
                )

    metrics = {
            "CER": compute_cer(predictions, references),
            "BLEU": compute_bleu(predictions, references)
    }

    metric_path = result_dir / "test_metrics.json"
    with metric_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
        
    print(f"\nTest samples: {len(predictions)}")
    print(f"Test CER: {metrics['CER']:.4f}")
    print(f"Test BLEU-4 (zh): {metrics['BLEU']:.2f}")
    print(f"Predictions saved to: {prediction_path}")
    print(f"Metrics saved to: {metric_path}")

    return metrics
            
