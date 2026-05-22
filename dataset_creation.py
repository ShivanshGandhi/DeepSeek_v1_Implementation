from datasets import load_dataset
import tiktoken
import numpy as np
import torch

dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",   # 10B token slice, start with this
    split="train",
    streaming=True        # don't download everything at once
)
enc = tiktoken.get_encoding("cl100k_base")
def tokenize_and_save(dataset, enc, total_tokens=3_800_000_000, train_ratio=0.95):
    train_target = int(total_tokens * train_ratio)
    val_target = total_tokens - train_target
    train_tokens = 0
    val_tokens = 0
    doc_count = 0                       
    train_file = open("train.bin", "wb")
    val_file = open("val.bin", "wb")
    for item in dataset:
        text = item["text"]
        tokens = enc.encode_ordinary(text)
        tokens.append(enc.eot_token)
        if train_tokens < train_target:
            train_file.write(np.array(tokens, dtype=np.uint32).tobytes())
            train_tokens += len(tokens)              
        else:
            val_file.write(np.array(tokens, dtype=np.uint32).tobytes())
            val_tokens += len(tokens)                
        doc_count += 1                               
        if doc_count % 10000 == 0:                   
            print(f"{doc_count} docs | train: {train_tokens/1e9:.2f}B | val: {val_tokens/1e9:.2f}B")
        if train_tokens >= train_target and val_tokens >= val_target:
            break
    train_file.close()
    val_file.close()

class DeepSeekDataset(torch.utils.data.Dataset):
    def __init__(self, file_path, seq_len):
        self.file_path = file_path
        self.seq_len = seq_len
        self.data = np.memmap(file_path, dtype=np.uint32, mode="r")

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx:idx+self.seq_len]).long()
        y = torch.from_numpy(self.data[idx+1:idx+self.seq_len+1]).long()
        return x, y