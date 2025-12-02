import os
os.chdir(os.path.dirname(os.path.dirname(__file__)))
import re
import unicodedata
import sentencepiece as spm
from pathlib import Path
import json
from sklearn.model_selection import train_test_split

def clean_text(text:str,lowercase:bool=True) -> str:
    text=unicodedata.normalize("NFKC",text)
    text=re.sub(r"[^\x00-\x7f]+"," ",text)
    text=re.sub(r"\s+"," ",text).strip()
    if lowercase:
        text.lower()
    return text

def tokinizer(input_text,model_prefix="bpe_tokenizer"):
    Path(model_prefix).parent.mkdir(parents=True,exist_ok=True)
    spm.SentencePieceTrainer.Train(
        input=input_text,
        model_prefix=model_prefix,
        vocab_size=8000,
        character_coverage=1.0,
        model_type="bpe"
    )
    print(f"tokenizer traind and saved as {model_prefix}.model / .vocab")


def loed_token(model_path="bpe_tokenizer.model"):
    sp=spm.SentencePieceProcessor(model_file=model_path)
    return sp

def text_to_id(tokenizer,text:str,max_len=128):
    ids=tokenizer.encode(text,out_type=int)
    if len(ids)>len(max_len):
        ids=ids[:max_len]
    pad_id=0
    ids+=[pad_id]*(max_len-len(ids))
    return ids

def split_dataset(input_path,output_train,output_test):

    with open(input_path,"r",encoding="utf-8") as f:
        data=[json.loads(line) for line in f]

    train_data,test_data=train_test_split(data,test_size=0.1,random_state=42)
    with open(output_train,"w", encoding="utf-8") as f:
        for d in train_data:
            f.write(json.dumps(d,ensure_ascii=False) +"\n")
    with open(output_test,"w", encoding="utf-8") as f:
        for d in test_data:
            f.write(json.dumps(d,ensure_ascii=False) +"\n")

    print(f"train: {len(train_data)} | test: {len(test_data)} sample created.")

def prepare_pipline():
    data_dir="data/processed"
    train_fileorg=os.path.join(data_dir,"train_pairs.jsonl")
    train_clean=os.path.join(data_dir,"train_pair_clean.jsonl")
    test_file=os.path.join(data_dir,"test_pairs.jsonl")
    temp_clean=os.path.join(data_dir,"train_test.txt")


    print("spiliting tarin data to tarin/test...")
    split_dataset(train_fileorg,train_clean,test_file)
    print("cleaning training data...")
    with open(train_clean,"r",encoding="utf-8") as fin, open(temp_clean,"w",encoding="utf-8") as fout:
        for line in fin:
            sample=json.loads(line)
            src=clean_text(sample["input"])
            tgt=clean_text(sample["target"])
            fout.write(src + "\n" + tgt +"\n")
    print(f"cleand and save training text -> {temp_clean}")
    print("training tokenizer (bpe)...")
    tokinizer(temp_clean)
    print("data preparing complete")



