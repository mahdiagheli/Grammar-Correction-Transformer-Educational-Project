import os
import json
from tqdm import tqdm
os.chdir(os.path.dirname(os.path.dirname(__file__)))
def edit_to_text(text,edits):
    char=list(text)
    for start, end, correction in sorted(edits, key=lambda x:x[0],reverse=True):
        if correction in [None,""]:
            correction=""
        char[start:end]=list(correction)
    return"".join(char)

def process_json(input_path):
    pair=[]
    with open(input_path,"r",encoding="utf_8") as f:
        for line in f:
            if not line.strip():
                continue
            data=json.loads(line)
            text=data["text"]
            all_edit=[]
            for group in data.get("edits",[]):
                all_edit.extend(group[1])
            corrected=edit_to_text(text,all_edit)
            pair.append({"input": text.strip(),"target":corrected.strip()})
    return pair

def preprocces_json(json_dir,out_dir):
    os.makedirs(out_dir,exist_ok=True)
    sets={"train":[],"dev":[]}
    for file in tqdm(os.listdir(json_dir),desc="Reading JSON files"):
        if not file.endswith(".json"):
            continue
        path=os.path.join(json_dir,file)
        if "train" in file:
            subset="train"
        elif "dev" in file:
            subset="dev"
        else:
            continue
        pairs=process_json(path)
        sets[subset].extend(pairs)
        print(f" Proccesd {len(pairs)} pairs from {file}")

    for subset,data in sets.items():
        out_path=os.path.join(out_dir,f"{subset}_pairs.jsonl")
        with open(out_path,"w",encoding="utf_8") as out:
            for p in data:
                out.write(json.dumps(p,ensure_ascii=False)+"\n")
        print(f"saved {len(data)} pairs -> {out_path}")


if __name__=="__main__":
    preprocces_json("data/wi+locness/json","data/processed")
    
