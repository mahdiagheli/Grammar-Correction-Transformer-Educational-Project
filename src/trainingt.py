import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.optim as optim
import os
from tqdm.auto import tqdm
from transformer_model import transformer_model,generate_square_subsequent_mask
import math
import time
from torch.utils.data import DataLoader
from dataset import GrammerDataset
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir(os.path.dirname(os.path.dirname(__file__)))
tokenizer_path="data/tokenizer/bpe_tokenizer.model"
train_json="data/processed/train_pair_clean.jsonl"
test_json="data/processed/test_pairs.jsonl"
dev_json="data/processed/dev_pairs.jsonl"
checkpoint_dir="models"
os.makedirs(checkpoint_dir,exist_ok=True)

vocab_size=8000
d_model=256
nhead=4
enc_layers=4
dec_layer=4
ffn=1024
dropout=0.1
max_len=128
batch_size=32
num_epochs=200
lr=1e-4
patience=6
CLIP=1.0
pad_idx=0
def padding_mask(seq,pad_idx=pad_idx):
    return seq.eq(pad_idx)

def collate_fn(batch):
    inputs=[item["input_ids"] for item in batch]
    targets=[item["target_ids"] for item in batch]
    inputs = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=pad_idx)
    targets = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=pad_idx)
    return{"src":inputs,"tgt":targets}
def train_epoch(model,dataloeder,optimizer,criterion,vocab_size,device):
    model.train()
    total_loss=0.0
    pbar=tqdm(dataloeder,desc="train",leave=False)
    for batch in pbar:
        src=batch["src"].to(device)
        tgt=batch["tgt"].to(device)
        tgt_input=tgt[:,:-1]
        tgt_label=tgt[:,1:]
        tgt_mask=generate_square_subsequent_mask(tgt_input.size(1)).to(device)
        src_padding_mask=padding_mask(src).to(device)
        tgt_padding_mask=padding_mask(tgt_input).to(device)
        optimizer.zero_grad()
        logits=model(
            src,
            tgt_input,
            src_mask=None,
            tgt_mask=tgt_mask,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt_padding_mask
        )
        loss=criterion(logits.view(-1,vocab_size),tgt_label.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        total_loss+=loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        pbar.set_postfix(loss=total_loss/(pbar.n+1))
    return total_loss/len(dataloeder)

def evaluate(model,dataloeder,criterion,vocab_size,device):
    model.eval()
    total_loss=0.0
    with torch.no_grad():
        pbar=tqdm(dataloeder,desc="eval",leave=False)
        for batch in pbar:
            src=batch["src"].to(device)
            tgt=batch["tgt"].to(device)
            tgt_input=tgt[:,:-1]
            tgt_label=tgt[:,1:]
            tgt_mask=generate_square_subsequent_mask(tgt_input.size(1)).to(device)
            src_padding_mask=padding_mask(src).to(device)
            tgt_padding=padding_mask(tgt_input).to(device)
            logits=model(
                src,
                tgt_input,
                src_mask=None,
                tgt_mask=tgt_mask,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=tgt_padding
            )
            loss=criterion(logits.view(-1,vocab_size),tgt_label.reshape(-1))
            total_loss+=loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            pbar.set_postfix(loss=total_loss/(pbar.n+1))
            
    return total_loss/len(dataloeder)

def greedy_decode(model,src,max_len,bos_idx,eos_idx,pad_idx=pad_idx,device=device):
    model.eval()
    src=src.to(device)
    src_mask=None
    src_padding_mask=padding_mask(src).to(device)
    with torch.no_grad():
        ys=torch.tensor([[bos_idx]],dtype=torch.long,device=device)
        for i in range(max_len):
            tgt_mask=generate_square_subsequent_mask(ys.size(1)).to(device)
            out=model(
                src,
                ys,
                src_mask=src_mask,
                tgt_mask=tgt_mask,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=padding_mask(ys).to(device)
            )
            prob=out[:,-1,:]
            next_token=torch.argmax(prob,dim=-1).unsqueeze(0)
            ys=torch.cat([ys,next_token],dim=1)
            if eos_idx is not None and next_token.item() ==eos_idx:
                 break
    return ys.squeeze(0).tolist()
def train_model_main():
    train_dataset=GrammerDataset(train_json,tokenizer_path,max_len)
    dev_dataset=GrammerDataset(dev_json,tokenizer_path,max_len)
    test_dataset=GrammerDataset(test_json,tokenizer_path,max_len)
    train_loeder=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    dev_loeder=DataLoader(dev_dataset,batch_size=batch_size,shuffle=False)
    test_loeder=DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
    model=transformer_model(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layer,
        dim_feedforward=ffn,
        dropout=dropout,
        max_len=max_len
    )
    model.to(device)
    criterion=nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer=optim.AdamW(model.parameters(),lr=lr)
    scheduler=optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=2,factor=0.7)
    best_dev=float("inf")
    patience_counter=0
    train_losses,dev_losses=[],[]
    save_path = os.path.join(checkpoint_dir, "best_model.pt")
    for epoch in range(num_epochs):
        print(f"\n== epoch {epoch+1} / {num_epochs} ===")
        t0=time.time()
        train_loss=train_epoch(model,train_loeder,optimizer,criterion,vocab_size,device)
        dev_loss=evaluate(model,dev_loeder,criterion,vocab_size,device)

        train_losses.append(train_loss)
        dev_losses.append(dev_loss)
        if dev_loss < best_dev and epoch>=5:
            best_dev=dev_loss
            patience_counter=0
            torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "dev_loss": dev_loss
        }, save_path)
            print(f"✅ Model improved! Saved at epoch {epoch+1} (dev loss={best_dev:.4f})")
        else:
            patience_counter+=1
            if patience_counter>= patience:
                print(f"early stopping triggered after {epoch+1} epochs")
                break
        scheduler.step(dev_loss)
    
    plt.figure(figsize=(7,4))
    plt.plot(train_losses, label="train")
    plt.plot(dev_losses, label="dev")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.title("Train vs Dev Loss")
    plt.grid(True)
    plt.show()

   
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    test_loss = evaluate(model, test_loeder, criterion, vocab_size, device)
    print(f"\n== Final test loss: {test_loss:.4f}")

    
if __name__ == "__main__":

    train_model_main()