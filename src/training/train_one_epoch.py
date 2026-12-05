import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim import Adam
from tqdm import tqdm


from src.models.transformer import Transformer

def train_one_epoch(
            train_dataloader: DataLoader, 
            epoch: int, 
            global_step: int,
            device: torch.device,
            target_pad_token_id: int,
            model: Transformer,
            optimizer: Adam,
            loss_function: nn.CrossEntropyLoss,
            writer: SummaryWriter
            ) -> tuple[float, int]:
        """
            Training loop:
            1. Move data to device
            2. Clear gradients
            3. Forward propagation
            4. Calculate loss
            5. Backwaord propagation
            6. Update parameters
            7. Record training metrics
        """
        
        train_loss_sum = 0.0
        train_token_count = 0

        torch.cuda.empty_cache()
        model.train()

        # Train Loop
        batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}")
        for batch in batch_iterator:

            # 1, Move data to device
            encoder_input = batch["encoder_input"].to(device)   # (Batch, Seq_len)
            decoder_input = batch["decoder_input"].to(device)   # (Batch, Seq_len)
            encoder_mask = batch["encoder_mask"].to(device)     # (Batch, 1, 1, Seq_len)
            decoder_mask = batch["decoder_mask"].to(device)     # (Batch, 1, Seq_len, Seq_len)
            label = batch["label"].to(device)                   # (Batch, Seq_len)

            # 2. Clear gradients
            optimizer.zero_grad()

            # 3. Forward propagation
            encoder_output = model.encode(encoder_input, encoder_mask)                                  # (Batch, Seq_len, d_model)
            decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)    # (Batch, Seq_len, d_model)
            project_output = model.project(decoder_output)                                              # (Batch, Seq_len, Vocab_size)

            # 4. Compute loss
            # 真实输出：(Batch*Seq_len, Vocab_size)，预测输出：(Batch*Seq_len)，交叉熵默认取 mean
            train_batch_loss = loss_function(project_output.view(-1, project_output.size(-1)), label.view(-1))
            
            valid_token_count = (label != target_pad_token_id).sum().item()
            train_loss_sum += train_batch_loss.item() * valid_token_count
            train_token_count += valid_token_count
            
            # 5. Backward proagation
            train_batch_loss.backward()

            # 6. Update parameters
            optimizer.step()

            # 7. Record training metrics
            batch_iterator.set_postfix({"train_batch_loss": f"{train_batch_loss.item():6.3f}"}, refresh=False)
            writer.add_scalar('train/batch_loss', train_batch_loss.item(), global_step)
            writer.flush()
            
            global_step += 1

        return train_loss_sum / train_token_count, global_step