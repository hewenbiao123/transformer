# Torch API
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.optim import Adam


# Hugging Face API
from pathlib import Path

from src.config import TokenizerConfig, DataConfig, ModelConfig, TrainConfig
from src.tokenization.builder import build_tokenizer
from src.data.builder import get_dataset_raw, split_dataset_raw, build_dataloader
from src.models.builder import build_transformer
from src.training.checkpoint import find_checkpoint, load_checkpoint, load_model_checkpoint, save_checkpoint
from src.training.train_one_epoch import train_one_epoch
from src.training.validation import validate
from src.evaluation.evaluate import evaluate
from src.evaluation.validation_metrics import evaluate_validation



def train(
        tokenizer_config: TokenizerConfig,
        data_config: DataConfig,
        model_config: ModelConfig,
        train_config: TrainConfig,
        ) -> None:
    
    # Define the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device.type)

    # 加载原始数据 --> 加载分词器 --> 划分训练/验证/测试集 --> 创建模型
    dataset_raw = get_dataset_raw(data_config, "train")
    train_dataset_raw, validation_dataset_raw, test_dataset_raw = split_dataset_raw(dataset_raw, data_config.train_ratio, data_config.validation_ratio, data_config.test_ratio, data_config.seed)

    source_tokenizer = build_tokenizer(
        train_dataset_raw,
        tokenizer_config,
        data_config,
        data_config.source_language,
    )
    target_tokenizer = build_tokenizer(
        train_dataset_raw,
        tokenizer_config,
        data_config,
        data_config.target_language,
    )

    train_dataloader, validation_dataloader, test_dataloader = build_dataloader(
        data_config, train_dataset_raw, validation_dataset_raw, test_dataset_raw, 
        source_tokenizer, target_tokenizer, model_config.encoder_seq_len, model_config.decoder_seq_len, train_config.batch_size)
    
    model = build_transformer(model_config, source_tokenizer.get_vocab_size(), target_tokenizer.get_vocab_size()).to(device)

    # 创建实验结果保存路径
    run_dir = Path(train_config.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    result_dir = run_dir / "results"
    for dir_path in (checkpoint_dir, log_dir, result_dir):
        dir_path.mkdir(parents=True, exist_ok=True)

    # Optimizer
    optimizer = Adam(params=model.parameters(), lr=train_config.learning_rate)

    # Loss Function
    loss_function = nn.CrossEntropyLoss(ignore_index=target_tokenizer.token_to_id("[PAD]"), label_smoothing=0.1).to(device)

    # Checkpoint Resume：断点续训
    checkpoint_path = find_checkpoint(
        resume_from=train_config.resume_from, 
        checkpoint_dir=checkpoint_dir
    )
    initial_epoch, global_step, best_validation_loss = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        device=device
    )
        
    # Tensorboard：用于可视化结果
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        for epoch in range(initial_epoch, train_config.epochs):
            # 1. Training
            train_epoch_loss, global_step = train_one_epoch(
                train_dataloader=train_dataloader,
                epoch=epoch,
                global_step=global_step,
                device=device,
                target_pad_token_id=target_tokenizer.token_to_id("[PAD]"),
                model=model,
                optimizer=optimizer,
                loss_function=loss_function,
                writer=writer
            )

            # 2. Validation
            validation_loss = validate(
                model=model, 
                validation_dataloader=validation_dataloader, 
                loss_function=loss_function, 
                target_pad_token_id=target_tokenizer.token_to_id("[PAD]"), 
                device=device
            )
            validation_metrics = evaluate_validation(
                validation_dataloader=validation_dataloader,
                model=model,
                target_tokenizer=target_tokenizer,
                decoder_seq_len=model_config.decoder_seq_len,
                device=device,
            )

            # 3. Record
            writer.add_scalar("train/epoch_loss", train_epoch_loss, epoch)
            writer.add_scalar("validation/loss", validation_loss, epoch)
            writer.add_scalar("validation/CER", validation_metrics["CER"], epoch)
            writer.add_scalar("validation/BLEU", validation_metrics["BLEU"], epoch)
            writer.flush()
            is_best = validation_loss < best_validation_loss
            if is_best:
                best_validation_loss = validation_loss
            save_checkpoint(
                checkpoint_path=checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                best_validation_loss=best_validation_loss,
            )

            if is_best:
                save_checkpoint(
                    checkpoint_path=checkpoint_dir / "best_model.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    best_validation_loss=best_validation_loss,
                )

            # 4. Print epoch results
            print(
                f"Epoch [{epoch + 1}/{train_config.epochs}] | "
                f"Train Loss: {train_epoch_loss:.4f} | "
                f"Validation Loss: {validation_loss:.4f} | "
                f"Validation CER: {validation_metrics['CER']:.4f} | "
                f"Validation BLEU: {validation_metrics['BLEU']:.2f} | "
                f"Best Validation Loss: {best_validation_loss:.4f}"
            )

        # 5. Evaluation
        load_model_checkpoint(checkpoint_dir / "best_model.pt", model)
        evaluate(test_dataloader, model, target_tokenizer, model_config.decoder_seq_len, device, result_dir)

        
        
        
        
