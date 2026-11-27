"""PRISM response architecture from the original training run."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_dense_batch

class DrugTokenEncoder(nn.Module):
    def __init__(self,dropout=.5):
        super().__init__()
        self.gat1=GATConv(334,334,heads=10,dropout=dropout)
        self.gat2=GATConv(3340,128,dropout=dropout)
        self.projection=nn.Linear(128,128)
        self.dropout=dropout
    def forward(self,g):
        x=F.elu(self.gat1(g.x,g.edge_index))
        x=F.dropout(x,p=self.dropout,training=self.training)
        x=F.relu(self.gat2(x,g.edge_index))
        x=F.relu(self.projection(x))
        return to_dense_batch(x,g.batch)

class CellTokenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.Sequential(nn.Conv1d(1,32,8),nn.ReLU(),nn.MaxPool1d(3),
            nn.Conv1d(32,64,8),nn.ReLU(),nn.MaxPool1d(3),
            nn.Conv1d(64,128,8),nn.ReLU(),nn.MaxPool1d(3))
    def forward(self,x): return self.blocks(x).transpose(1,2).contiguous()

def masked_mean(tokens,valid):
    assert valid.any(dim=1).all(), 'Every molecule must contain at least one atom.'
    return tokens.masked_fill(~valid[:,:,None],0).sum(1)/valid.sum(1,keepdim=True)

class BidirectionalCrossAttention(nn.Module):
    def __init__(self,dim=128,heads=8,dropout=.5):
        super().__init__()
        self.drug_queries_cell=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.cell_queries_drug=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.drug_norm=nn.LayerNorm(dim)
        self.cell_norm=nn.LayerNorm(dim)
    def forward(self,drug,cell,drug_valid,return_weights=False):
        assert drug.ndim==cell.ndim==3 and drug.shape[0]==cell.shape[0]
        assert drug_valid.dtype==torch.bool and drug_valid.shape==drug.shape[:2]
        assert drug_valid.any(dim=1).all()
        # Zero padded queries/values before attention, then ignore padded atom keys.
        drug=drug.masked_fill(~drug_valid[:,:,None],0)
        drug_context,dc=self.drug_queries_cell(drug,cell,cell,
            need_weights=return_weights,average_attn_weights=False)
        cell_context,cd=self.cell_queries_drug(cell,drug,drug,key_padding_mask=~drug_valid,
            need_weights=return_weights,average_attn_weights=False)
        drug=self.drug_norm(drug+drug_context).masked_fill(~drug_valid[:,:,None],0)
        cell=self.cell_norm(cell+cell_context)
        if return_weights:
            dc=dc.masked_fill(~drug_valid[:,None,:,None],0)
        return drug,cell,{'drug_queries_cell':dc,'cell_queries_drug':cd}

class TokenInteractionModel(nn.Module):
    def __init__(self,fusion='cross_attention'):
        super().__init__()
        assert fusion in ['cross_attention','concat']
        self.fusion_mode=fusion
        self.drug_encoder=DrugTokenEncoder()
        self.cell_encoder=CellTokenEncoder()
        if fusion=='cross_attention': self.fusion=BidirectionalCrossAttention()
        self.head=nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Dropout(.5),nn.Linear(128,1))
    def forward(self,g,e,return_weights=False):
        drug,valid=self.drug_encoder(g)
        cell=self.cell_encoder(e)
        weights={}
        if self.fusion_mode=='cross_attention':
            drug,cell,weights=self.fusion(drug,cell,valid,return_weights)
        fused=torch.cat([masked_mean(drug,valid),cell.mean(1)],dim=1)
        prediction=self.head(fused).squeeze(-1)
        if return_weights: return prediction,weights,valid,drug,cell
        return prediction
