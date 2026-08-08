import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, DataLoader,Batch
import scipy.io as sio
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import to_dense_adj
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.stats import mannwhitneyu
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
# ----------- load data -------------
def load_microstate_mat(mat_path,val_path):
    mat = sio.loadmat(mat_path)
    all_x = []
    for item in mat['data']:
        x = item[0][0][0][0]
        all_x.append(x)
    all_x = np.concatenate(all_x, axis=0)  
    ss = StandardScaler()
    ss.fit(all_x)
    data_list = []
    for item in mat['data']:  
        x = torch.tensor(item[0][0][0][0], dtype=torch.float)
        x_normalize = ss.transform(x)
        edge_index = torch.tensor(item[0][0][0][1], dtype=torch.long)
        edge_weight = torch.tensor(item[0][0][0][2], dtype=torch.float)
        y = torch.tensor(item[0][0][0][3].flatten() ,dtype=torch.long)
        data = Data(x=x_normalize, edge_index=edge_index, edge_weight=edge_weight, y=y)
        data_list.append(data)
    val = sio.loadmat(val_path)
    val_list = []
    for item in val['data']:  
        x = torch.tensor(item[0][0][0][0], dtype=torch.float)
        x_normalize = ss.transform(x)
        edge_index = torch.tensor(item[0][0][0][1], dtype=torch.long)
        edge_weight = torch.tensor(item[0][0][0][2], dtype=torch.float)
        y = torch.tensor(item[0][0][0][3].flatten() ,dtype=torch.long)
        data = Data(x=x_normalize, edge_index=edge_index, edge_weight=edge_weight, y=y)
        val_list.append(data)
    return data_list,val_list

class SingleBranchDataset(Dataset):
    def __init__(self, mat_path,val_path):
        data_list,_ = load_microstate_mat(mat_path,val_path)
        self.x  = [d.x for d in data_list]
        self.edge_index = [d.edge_index for d in data_list]
        self.edge_weight = [d.edge_weight for d in data_list]
        self.y  = [d.y for d in data_list]
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.x[idx], self.edge_index[idx], self.edge_weight[idx], self.y[idx]

def collate_single(batch):
    x_all, adj_all, y_all = [], [], []
    for x, edge_index, edge_weight, y in batch:
        x = torch.tensor(x, dtype=torch.float)
        y = y.clone().detach()
        x_all.append(x)
        edge_index = edge_index - 1 
        edge_weight = edge_weight.view(-1)
        adj = to_dense_adj(edge_index,  edge_attr=edge_weight).squeeze(0)
        adj_all.append(adj)
        y_all.append(y)
    x_all   = torch.stack(x_all)    
    adj_all = torch.stack(adj_all)  
    y_all   = torch.stack(y_all) 
    return x_all, adj_all, y_all

class SingleBranchDataset_val(Dataset):
    def __init__(self, mat_path,val_path):
        _,val_list = load_microstate_mat(mat_path,val_path)
        self.x_val  = [d.x for d in val_list]
        self.edge_index_val = [d.edge_index for d in val_list]
        self.edge_weight_val = [d.edge_weight for d in val_list]
        self.y_val  = [d.y for d in val_list]
    def __len__(self):
        return len(self.y_val)
    def __getitem__(self, idx):
        return self.x_val[idx], self.edge_index_val[idx], self.edge_weight_val[idx], self.y_val[idx]

def collate_single_val(batch):
    x_val_all, adj_val_all, y_val_all = [], [], []
    for x, edge_index, edge_weight, y in batch:
        x = torch.tensor(x, dtype=torch.float)
        y = y.clone().detach()
        x_val_all.append(x)
        edge_index = edge_index - 1 
        edge_weight = edge_weight.view(-1)
        adj = to_dense_adj(edge_index,  edge_attr=edge_weight).squeeze(0)
        adj_val_all.append(adj)
        y_val_all.append(y)
    x_val_all   = torch.stack(x_val_all)    
    adj_val_all = torch.stack(adj_val_all)  
    y_val_all   = torch.stack(y_val_all) 
    return x_val_all, adj_val_all, y_val_all

# ---------------- GAT network ----------------
class GATNet(nn.Module):
    def __init__(self, n_feat=40, n_hid=8, n_class=2, dropout=0.2, alpha=0.2, n_heads=4):
        super(GATNet, self).__init__()
        self.dropout = dropout 
        # define the graph attention layer of multi-head
        self.attentions = [GraphAttentionLayer(n_feat, n_hid, dropout=dropout, alpha=alpha, concat=True) for _ in range(n_heads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)   
        # output layer: the graph attention layer
        self.out_att = GraphAttentionLayer(n_hid * n_heads, n_class, dropout=dropout,alpha=alpha, concat=False)    
    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)   # prevent overfitting
        x = torch.cat([att(x, adj) for att in self.attentions], dim=2)  # concatenate the representations obtained from each head
        x = F.dropout(x, self.dropout, training=self.training)   
        x = F.elu(self.out_att(x, adj))   
        x = x.mean(dim=1)          # Pooling
        return F.log_softmax(x, dim=1)  


# ---------------- attention fusion module ----------------
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features   
        self.out_features = out_features   
        self.dropout = dropout    
        self.alpha = alpha     
        self.concat = concat   
        
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))  
        nn.init.xavier_uniform_(self.W.data, gain=1.414)  # xavier initialization
        self.a = nn.Parameter(torch.zeros(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)   
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)    
    
    def forward(self, inp, adj):
        h = torch.matmul(inp, self.W)    
        B, N, _ = h.shape

        h_i = h.unsqueeze(2).repeat(1, 1, N, 1)  
        h_j = h.unsqueeze(1).repeat(1, N, 1, 1) 
        a_input = torch.cat([h_i, h_j], dim=3)   
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(-1))  
        
        zero_vec = -1e12 * torch.ones_like(e)    
        attention = torch.where(adj>0, e, zero_vec)

        attention = F.softmax(attention, dim=-1)    
        self.last_attention = attention.detach().cpu() 
        attention = F.dropout(attention, self.dropout, training=self.training)  
        h_prime = torch.matmul(attention, h) 
        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime 
    
    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'


# --------- single-branch training function ---------
def train_single_branch(mat_path, val_path,save_path,
                        num_epochs, batch_size, 
                        lr, weight_decay):
    # data
    data_train = SingleBranchDataset(mat_path,val_path)
    data_val = SingleBranchDataset_val(mat_path,val_path)
    n_train = len(data_train) 
    n_val = len(data_val)
    train_loader = DataLoader(data_train, batch_size=batch_size, shuffle=True,  collate_fn=collate_single)
    val_loader = DataLoader(data_val, batch_size=batch_size, shuffle=True,  collate_fn=collate_single_val)
    # model and optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GATNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    # train
    for epoch in range(1, num_epochs+1):
        model.train()
        total_loss,correct = 0,0
        for x_bs, adj_bs, y_bs in train_loader:
            x_bs, adj_bs, y_bs = x_bs.to(device), adj_bs.to(device), y_bs.to(device) 
            y_bs = y_bs.squeeze(-1) 
            optimizer.zero_grad()
            out = model(x_bs, adj_bs)
            loss = criterion(out, y_bs)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y_bs.size(0)
            pred=out.argmax(dim=1)
            correct+=(pred==y_bs).sum().item()
        avg_loss = total_loss / n_train
        acc=correct/n_train*100
        
        model.eval()
        val_loss, val_total, val_correct = 0, 0, 0
        val_label, val_pred, val_prob = [], [], []
        with torch.no_grad():
            for x_bs, adj_bs, y_bs in val_loader:
                x_bs, adj_bs, y_bs = x_bs.to(device), adj_bs.to(device), y_bs.to(device) 
                y_bs = y_bs.squeeze(-1) 
                out = model(x_bs, adj_bs)
                loss = criterion(out, y_bs)
                val_loss += loss.item() * y_bs.size(0)
                pred=out.argmax(dim=1)
                val_correct+=(pred==y_bs).sum().item()
                val_total += y_bs.size(0)
                val_label.extend(y_bs.cpu().numpy())
                val_pred.extend(pred.cpu().numpy())
                val_prob.extend(torch.softmax(out, dim=1).cpu().numpy())

            val_label = np.array(val_label)
            val_pred = np.array(val_pred)
            val_prob = np.array(val_prob)

            val_avg_loss = val_loss / val_total
            acc_val = val_correct / val_total * 100
            f1_val = f1_score(val_label, val_pred) * 100
            auc_val = roc_auc_score(val_label, val_prob[:, 1]) * 100
            cm_val = confusion_matrix(val_label, val_pred)
            TN, FP, FN, TP = cm_val.ravel()
            sen_val = TP / (TP + FN + 1e-8) * 100
            spe_val = TN / (TN + FP + 1e-8) * 100 
    print(f"[GAT] Epoch {epoch:03d} | Val Loss: {val_avg_loss:.4f} | Acc: {acc_val:.2f}%| SEN: {sen_val:.2f}% | SPE: {spe_val:.2f}% | F1: {f1_val:.2f}% | AUC: {auc_val:.2f}%")

    # save the pretrained path
    return val_avg_loss,acc_val,sen_val,spe_val,f1_val,auc_val
    
# --------- attention fusion ---------
class MultiBranchDataset(Dataset):
    def __init__(self, mat_paths,val_paths):
        self.datasets = [SingleBranchDataset(p,q) for p, q in zip(mat_paths, val_paths)]
        self.length = len(self.datasets[0])
    def __len__(self):
        return self.length
    def __getitem__(self, idx):
        xs, adjs, ys = [], [], []
        for ds in self.datasets:
            x, edge_index, edge_weight, y = ds[idx]
            x = torch.tensor(x, dtype=torch.float)
            edge_index = edge_index - 1
            edge_weight = edge_weight.view(-1)
            adj = to_dense_adj(edge_index, edge_attr=edge_weight).squeeze(0)
            xs.append(x)
            adjs.append(adj)
            ys.append(y)
        return xs, adjs, ys[0]

def collate_multi(batch):
    batch_size = len(batch)
    num_branches = len(batch[0][0])
    x_list = [[] for _ in range(num_branches)]
    adj_list = [[] for _ in range(num_branches)]
    y_list = []
    for xs, adjs, y in batch:
        for i in range(num_branches):
            x_list[i].append(xs[i])
            adj_list[i].append(adjs[i])
        y_list.append(y.clone().detach())
    x_list = [torch.stack(xb) for xb in x_list]
    adj_list = [torch.stack(adj) for adj in adj_list]
    y = torch.stack(y_list).squeeze(-1)
    return x_list, adj_list, y

class MultiBranchDataset_val(Dataset):
    def __init__(self, mat_paths,val_paths):
        self.datasets_val = [SingleBranchDataset_val(p,q) for p, q in zip(mat_paths, val_paths)]
        self.length_val = len(self.datasets_val[0])
    def __len__(self):
        return self.length_val
    def __getitem__(self, idx):
        xs_val, adjs_val, ys_val = [], [], []
        for ds in self.datasets_val:
            x, edge_index, edge_weight, y = ds[idx]
            x = torch.tensor(x, dtype=torch.float)
            edge_index = edge_index - 1
            edge_weight = edge_weight.view(-1)
            adj = to_dense_adj(edge_index, edge_attr=edge_weight).squeeze(0)
            xs_val.append(x)
            adjs_val.append(adj)
            ys_val.append(y)
        return xs_val, adjs_val, ys_val[0]

def collate_multi_val(batch):
    batch_size = len(batch)
    num_branches = len(batch[0][0])
    x_val_list = [[] for _ in range(num_branches)]
    adj_val_list = [[] for _ in range(num_branches)]
    y_val_list = []
    for xs, adjs, y in batch:
        for i in range(num_branches):
            x_val_list[i].append(xs[i])
            adj_val_list[i].append(adjs[i])
        y_val_list.append(y.clone().detach())
    x_val_list = [torch.stack(xb) for xb in x_val_list]
    adj_val_list = [torch.stack(adj) for adj in adj_val_list]
    y_val = torch.stack(y_val_list).squeeze(-1)
    return x_val_list, adj_val_list, y_val

class FusionGAT(nn.Module):
    def __init__(self,
                 pretrained_paths: list,
                 out_channels: int=2,
                 num_classes: int=2):
        super(FusionGAT, self).__init__()
        self.num_branches = len(pretrained_paths)
        self.branches = nn.ModuleList()
        for pth in pretrained_paths:
            branch = GATNet()
            branch.load_state_dict(torch.load(pth, map_location='cpu'))
            for param in branch.parameters():
                param.requires_grad = False
            self.branches.append(branch)
        self.att_fc = nn.Linear(out_channels, 1, bias=False)
        self.classifier = nn.Linear(out_channels, num_classes)

    def forward(self, x_list, adj_list):
        branch_embs = []
        for i, gat in enumerate(self.branches):
            emb = gat(x_list[i], adj_list[i])  
            branch_embs.append(emb)
        stacked = torch.stack(branch_embs, dim=1) 
        scores = self.att_fc(stacked).squeeze(-1)  
        alpha  = F.softmax(scores, dim=-1)
        fused = torch.sum(alpha.unsqueeze(-1) * stacked, dim=1) 
        logits = self.classifier(fused)  
        return logits, alpha
 
def train_fusion_gat(pretrained_paths, mat_paths, val_paths,save_path,num_epochs, batch_size, lr, weight_decay):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_train = MultiBranchDataset(mat_paths,val_paths)
    data_val = MultiBranchDataset_val(mat_paths,val_paths)
    n_train = len(data_train) 
    n_val = len(data_val) 
    train_loader = DataLoader(data_train, batch_size=batch_size, shuffle=True, collate_fn=collate_multi)
    val_loader = DataLoader(data_val, batch_size=batch_size, shuffle=True, collate_fn=collate_multi_val)

    fusion = FusionGAT(pretrained_paths=pretrained_paths).to(device)
    optimizer = torch.optim.Adam(
        list(fusion.att_fc.parameters()) + list(fusion.classifier.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs+1):
        fusion.train()
        total_loss, total, correct = 0, 0, 0
        all_label, all_pred, all_prob = [], [], []
        for x_list, adj_list, y in train_loader:
            x_list = [x.to(device) for x in x_list]
            adj_list = [a.to(device) for a in adj_list]
            y = y.to(device)
            optimizer.zero_grad()
            logits, alpha = fusion(x_list, adj_list)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            all_label.extend(y.detach().cpu().numpy())
            all_pred.extend(pred.detach().cpu().numpy())
            all_prob.extend(torch.softmax(logits, dim=1).detach().cpu().numpy())
        all_label = np.array(all_label)
        all_pred = np.array(all_pred)
        all_prob = np.array(all_prob)

        # calculation indicators 
        avg_loss = total_loss / total
        acc = correct / total * 100
        f1 = f1_score(all_label, all_pred) * 100
        auc = roc_auc_score(all_label, all_prob[:, 1]) * 100
        cm = confusion_matrix(all_label, all_pred)
        TN, FP, FN, TP = cm.ravel()
        sen = TP / (TP + FN + 1e-8) * 100
        spe = TN / (TN + FP + 1e-8) * 100

        fusion.eval()
        all_alpha = []
        val_loss, val_total, val_correct = 0, 0, 0
        val_label, val_pred, val_prob = [], [], []
        with torch.no_grad():
            for x_list, adj_list, y in val_loader:
                x_list = [x.to(device) for x in x_list]
                adj_list = [a.to(device) for a in adj_list]
                y = y.to(device)
                logits, alpha = fusion(x_list, adj_list)
                all_alpha.append(alpha.cpu())
                loss = criterion(logits, y)
                val_loss += loss.item() * y.size(0)
                pred = logits.argmax(dim=1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)
                val_label.extend(y.cpu().numpy())
                val_pred.extend(pred.cpu().numpy())
                val_prob.extend(torch.softmax(logits, dim=1).cpu().numpy())
                
        val_label = np.array(val_label)
        val_pred = np.array(val_pred)
        val_prob = np.array(val_prob)

        val_avg_loss = val_loss / val_total
        acc_val = val_correct / val_total * 100
        f1_val = f1_score(val_label, val_pred) * 100
        auc_val = roc_auc_score(val_label, val_prob[:, 1]) * 100
        cm_val = confusion_matrix(val_label, val_pred)
        TN, FP, FN, TP = cm_val.ravel()
        sen_val = TP / (TP + FN + 1e-8) * 100
        spe_val = TN / (TN + FP + 1e-8) * 100        

        all_alpha = torch.cat(all_alpha, dim=0).numpy()
    torch.save(fusion.state_dict(), save_path)
    print(f"[FusionGAT] Epoch {epoch:03d} | Val Loss: {val_avg_loss:.4f} | Acc: {acc_val:.2f}%| SEN: {sen_val:.2f}% | SPE: {spe_val:.2f}% | F1: {f1_val:.2f}% | AUC: {auc_val:.2f}%")
 
    return all_alpha,val_avg_loss,acc_val,sen_val,spe_val,f1_val,auc_val

#--------- use the model ------------- 
def evaluate_trained_fusion_model(fusion_path,
                                  pretrained_paths,
                                  mat_paths,
                                  val_paths,
                                  batch_size=8):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_train = MultiBranchDataset(mat_paths,val_paths)
    data_val = MultiBranchDataset_val(mat_paths,val_paths)
    n_train = len(data_train) 
    n_val = len(data_val) 
    train_loader = DataLoader(data_train, batch_size=batch_size, shuffle=False, collate_fn=collate_multi)
    val_loader = DataLoader(data_val, batch_size=batch_size, shuffle=False, collate_fn=collate_multi_val)

    fusion = FusionGAT(pretrained_paths=pretrained_paths).to(device)
    fusion.load_state_dict(torch.load(fusion_path, map_location=device))
    fusion.eval()
    criterion = nn.CrossEntropyLoss()
   
    def evaluate(loader, n_samples):
        total_loss, correct = 0, 0
        all_alpha, all_label, all_pred, all_prob = [], [], [], []
        with torch.no_grad():
            for x_list, adj_list, y in loader:
                x_list = [x.to(device) for x in x_list]
                adj_list = [a.to(device) for a in adj_list]
                y = y.to(device)
                logits, alpha = fusion(x_list, adj_list)
                all_alpha.append(alpha.cpu())
                loss = criterion(logits, y)
                total_loss += loss.item() * y.size(0)

                probs = torch.softmax(logits, dim=1)[:, 1]  
                pred = logits.argmax(dim=1)

                correct += (pred == y).sum().item()
                all_label.extend(y.cpu().numpy())
                all_pred.extend(pred.cpu().numpy())
                all_prob.extend(probs.cpu().numpy())
                
        all_label = np.array(all_label)
        all_pred = np.array(all_pred)
        all_prob = np.array(all_prob)

        avg_loss = total_loss / n_samples
        acc = correct / n_samples * 100
        f1 = f1_score(all_label, all_pred) * 100
        auc = roc_auc_score(all_label, all_prob) * 100

        cm = confusion_matrix(all_label, all_pred)
        if cm.shape == (2, 2):
            TN, FP, FN, TP = cm.ravel()
            sen = TP / (TP + FN + 1e-8) * 100  
            spe = TN / (TN + FP + 1e-8) * 100  
        else:
            sen, spe = np.nan, np.nan  

        all_alpha = torch.cat(all_alpha, dim=0).numpy()

        return avg_loss, acc, sen, spe, f1, auc, all_alpha, all_label

    train_loss, train_acc,train_sen,train_spe,train_f1,train_auc,train_alpha,train_y = evaluate(train_loader, n_train)
    val_loss, val_acc,val_sen,val_spe,val_f1,val_auc,val_alpha,val_y = evaluate(val_loader, n_val)
    
    print(f" Val  Loss: {val_loss:.4f} |  Val  Acc: {val_acc:.2f}% | SEN: {val_sen:.2f}% | SPE: {val_spe:.2f}% | F1: {val_f1:.2f}% | AUC: {val_auc:.2f}%")

    return train_alpha,train_y,val_alpha,val_y

def evaluate_model(fusion_path,pretrained_paths,mat_paths,val_paths):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_val = MultiBranchDataset_val(mat_paths,val_paths)
    n_val = len(data_val) 
    val_loader = DataLoader(data_val, shuffle=False, collate_fn=collate_multi_val)

    fusion = FusionGAT(pretrained_paths=pretrained_paths).to(device)
    fusion.load_state_dict(torch.load(fusion_path, map_location=device))
    fusion.eval()
    criterion = nn.CrossEntropyLoss()
   
    val_loss, val_total, val_correct = 0, 0, 0
    val_label, val_pred, val_prob = [], [], []
    prob = []
    with torch.no_grad():
        for x_list, adj_list, y in val_loader:
            x_list = [x.to(device) for x in x_list]
            adj_list = [a.to(device) for a in adj_list]
            y = y.to(device)
            logits, alpha = fusion(x_list, adj_list)
            loss = criterion(logits, y)
            val_loss += loss.item() * y.size(0)

            pred = logits.argmax(dim=1)

            val_correct += (pred == y).sum().item()
            val_total += y.size(0)
            val_label.extend(y.cpu().numpy())
            val_pred.extend(pred.cpu().numpy())
            val_prob.extend(torch.softmax(logits, dim=1).cpu().numpy())
            prob.extend(torch.softmax(logits, dim=1)[:,1].cpu().numpy())

        val_label = np.array(val_label)
        val_pred = np.array(val_pred)
        val_prob = np.array(val_prob)
        prob = np.array(prob)
    
        val_avg_loss = val_loss / val_total
        acc_val = val_correct / val_total * 100
        f1_val = f1_score(val_label, val_pred) * 100
        auc_val = roc_auc_score(val_label, val_prob[:, 1]) * 100
        cm_val = confusion_matrix(val_label, val_pred)
        TN, FP, FN, TP = cm_val.ravel()
        sen_val = TP / (TP + FN + 1e-8) * 100
        spe_val = TN / (TN + FP + 1e-8) * 100 
        fpr, tpr, _ = roc_curve(val_label, val_prob[:, 1])

    return val_label,val_pred,prob



    
