import torch
import math
import torch.nn as nn
class Positional(nn.Module):
    def __init__(self, d_model,dropout,max_len=5000):
        super(Positional,self).__init__()
        self.dropout=nn.Dropout(p=dropout)
        pe=torch.zeros(max_len,d_model)
        position=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        pe=pe.unsqueeze(0)
        self.register_buffer("pe",pe)

    def forward(self,x):
        x=x+self.pe[:,:x.size(1),:]
        return self.dropout(x)
    
class transformer_model(nn.Module):
    def __init__(self, vocab_size,d_model=256,nhead=5,num_encoder_layers=5,
                 num_decoder_layers=5,dim_feedforward=2048,dropout=0.4,max_len=128):
        super(transformer_model,self).__init__()
        self.model_type="Transformer"
        self.embedding=nn.Embedding(vocab_size,d_model)
        self.pos_encoder=Positional(d_model,dropout,max_len)
        self.pos_decoder=Positional(d_model,dropout,max_len)
        self.emb_norm=nn.LayerNorm(d_model)
        self.transformer=nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True)
        self.final_norm=nn.LayerNorm(d_model)
        self.fc_out=nn.Linear(d_model,vocab_size)
        self.dropout=nn.Dropout(dropout)
    def forward(self,src,tgt,src_mask=None,tgt_mask=None,src_padding_mask=None,tgt_padding_mask=None):
        src_emb=self.dropout(self.pos_encoder(self.embedding(src)))
        tgt_emb=self.dropout(self.pos_decoder(self.embedding(tgt)))
        if tgt_mask is None:
            tgt_mask = generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)

        output=self.transformer(
            src_emb,tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask
            )
        logits=self.fc_out(self.final_norm(output))
        return logits
def generate_square_subsequent_mask(sz):
    mask = torch.triu(torch.ones(sz, sz), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask




