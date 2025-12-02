import json
import os
os.chdir(os.path.dirname(os.path.dirname(__file__)))
import torch
from torch.utils.data import Dataset
import sentencepiece as spm
from preprocess import clean_text

class GrammerDataset(Dataset):
    def __init__(self,json_path,tokenizer_path,max_len):
        self.data=[json.loads(line) for line in open(json_path,"r",encoding="utf-8")]
        self.sp=spm.SentencePieceProcessor(model_file=tokenizer_path)
        self.max_len=max_len

    def __len__(self):
        return len(self.data)
    
    def encode_text(self,text):
        text=clean_text(text)
        ids=self.sp.encode(text,out_type=int)
        if len(ids)> self.max_len:
            ids=ids[:self.max_len]
        pad_id=0
        ids+=[pad_id]* (self.max_len - len(ids))
        return torch.tensor(ids)
    
    def __getitem__(self, idx):
        item=self.data[idx]
        input_ids=self.encode_text(item["input"])
        target_ids=self.encode_text(item["target"])
        return {"src": input_ids,"tgt": target_ids}
    
        

        
