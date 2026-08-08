import torch
from torch_geometric.utils import to_dense_adj, to_networkx
import matplotlib.pyplot as plt
import networkx as nx
import os
import numpy as np
from torch_geometric.utils import to_dense_adj
from scipy.stats import mannwhitneyu
from math import pi
from matplotlib.lines import Line2D
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
#-------------------------------
channel_labels = ['Fp1', 'Fp2', 'F3', 'Fz', 'F4', 'C3', 'Cz', 'C4', 'P3', 'Pz', 'P4',
                  'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6']
feature_names = ['δ_deg', 'δ_cc', 'δ_loc_eff', 'δ_eig_cen','δ_bc', 'δ_str', 'δ_T', 'δ_S',
                 'θ_deg', 'θ_cc', 'θ_loc_eff', 'θ_eig_cen','θ_bc', 'θ_str', 'θ_T', 'θ_S',
                 'α_deg', 'α_cc', 'α_loc_eff', 'α_eig_cen','α_bc', 'α_str', 'α_T', 'α_S',
                 'β_deg', 'β_cc', 'β_loc_eff', 'β_eig_cen','β_bc', 'β_str', 'β_T', 'β_S',
                 'γ_deg', 'γ_cc', 'γ_loc_eff', 'γ_eig_cen','γ_bc', 'γ_str', 'γ_T', 'γ_S'
                 ]
cols = [f'{ch}_{feat}' for ch in channel_labels for feat in feature_names]

#-------------------------------
# plot A
val_label,val_pred,prob = evaluate_model(fusion_path,pretrained_paths,mat_paths,val_paths)

def plot_panel_A(ax, i, threshold = 0.5):
    p = prob[i] * 100
    th = threshold * 100
    pred = "TD" if prob[i] >= threshold else "HC"
    
    ax.set_title("A. Decision", pad=15,fontsize=15)
    
    # HC 
    ax.barh(0, th, left=0, height=0.35, alpha=0.25)
    # TD 
    ax.barh(0, 100-th, left=th, height=0.35, alpha=0.12)
    
    ax.vlines(th, -0.25, 0.25, linestyles="--", linewidth=2)
    ax.text(th, 0.35, f"Threshold {th:.0f}%", ha="center", fontsize=10)    
    ax.vlines(p, -0.18, 0.18, linewidth=4, color='green')
    ax.scatter([p], [0.22], s=140, marker="v")

    ax.text(0.5, 0.9, f"Pred: {pred}",
            transform=ax.transAxes, ha="center", va="center", fontsize=15)
    ax.text(th/2, -0.45, "HC region", ha="center", fontsize=10)
    ax.text(th+(100-th)/2, -0.45, "TD region", ha="center", fontsize=10)
    
    if p >= 95:
        dx, ha = -12, "right"  
    elif p <= 5:
        dx, ha = 12, "left"     
    else:
        dx, ha = 0, "center"
    
    ax.annotate(f"{p:.2f}%",
                xy=(p, 0.22), xycoords="data",
                xytext=(dx, 8), textcoords="offset points",
                ha=ha, va="bottom", fontsize=10)
    
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.9, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("p(TD|x) (%)", fontsize=15)
    ax.set_box_aspect(0.3) 

#-------------------------------    
# plot B
_, _, val_alpha, val_y = evaluate_trained_fusion_model(fusion_path,
                                  pretrained_paths,
                                  mat_paths,
                                  val_paths)

def plot_panel_B(ax, i):
    weight = val_alpha[i]
    ax.set_title("B. Microstate weight", pad=15,fontsize=15)
    bars = ax.bar(["A", "B", "C", "D"], weight, color="#c6dcec")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis='x', labelsize=15)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylabel("weight (%)", fontsize=15)
     
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.02, f"{h*100:.2f}",
                 ha="center", va="bottom", fontsize=10)

#-------------------------------    
# plot C
def edge_attention(pth_path, mat_path,val_path):
    model = GATNet()
    model.load_state_dict(torch.load(pth_path, map_location='cpu'))
    model.eval()

    data_list,val_list= load_microstate_mat(mat_path,val_path)
    all_att = []
    val_att = []
    val_y = []
    for data in data_list:
        x = torch.tensor(data.x, dtype=torch.float).unsqueeze(0)  
        edge_index = data.edge_index
        if edge_index.shape[0] != 2:
            edge_index = edge_index.t()
        edge_weight = data.edge_weight.view(-1)
        adj = to_dense_adj(edge_index - 1, edge_attr=edge_weight).squeeze(0).unsqueeze(0)  
        with torch.no_grad():
            _ = model(x, adj)
            att = model.attentions[0].last_attention.squeeze(0).numpy() 
            model.attentions[0].last_attention.shape
            att = (att + att.T) / 2
            all_att.append(att)
    all_att=np.mean(np.stack(all_att), axis=0) 
    for data_val in val_list:
        x = torch.tensor(data_val.x, dtype=torch.float).unsqueeze(0)  
        y = torch.tensor(data_val.y, dtype=torch.long)
        val_y.append(y)
        edge_index = data_val.edge_index
        if edge_index.shape[0] != 2:
            edge_index = edge_index.t()
        edge_weight = data_val.edge_weight.view(-1)
        adj = to_dense_adj(edge_index - 1, edge_attr=edge_weight).squeeze(0).unsqueeze(0)  
        with torch.no_grad():
            _ = model(x, adj)
            att = model.attentions[0].last_attention.squeeze(0).numpy()  
            model.attentions[0].last_attention.shape
            att = (att + att.T) / 2
            val_att.append(att)

    return all_att,val_att,val_y

node_A,val_A,val_y = edge_attention(pth_path="xx",mat_path="xx",val_path="xx")
node_B,val_B,_ = edge_attention(pth_path="xx",mat_path="xx",val_path="xx")
node_C,val_C,_ = edge_attention(pth_path="xx",mat_path="xx",val_path="xx")
node_D,val_D,_ = edge_attention(pth_path="xx",mat_path="xx",val_path="xx")

def topk_edges(att, K):
    N = att.shape[0]
    iu = np.triu_indices(N, k=1)
    vals = att[iu]
    idx = np.argsort(vals)[-K:][::-1]
    return [(iu[0][t], iu[1][t], vals[t]) for t in idx]

def plot_panel_C(ax, i):
    weight = val_alpha[i]
    att = weight[0]*np.stack(val_A)[i]+ weight[1]*np.stack(val_B)[i] + weight[2]*np.stack(val_C)[i] + weight[3]*np.stack(val_D)[i]
    att = np.asarray(att)
    edges = topk_edges(att,K=10)
    N = len(channel_labels)
    
    att_top = np.zeros_like(att)
    for i, j, v in edges:
        att_top[i, j] = v
        att_top[j, i] = v
    
    G = nx.from_numpy_array(att_top)    
    scale = 0.85   
    pos = nx.circular_layout(G)
    pos = {k: scale * v for k, v in pos.items()}
    
    w = np.array([v for _, _, v in edges])
    w = (w - w.min()) / (w.ptp() + 1e-12)
    widths = 1 + 8 * w
    
    ax.set_title("C. Edge attention (Top 10)", pad=15, fontsize=15)
    nx.draw_networkx_nodes(G, pos,node_size=80,alpha=0.85,ax=ax)
    
    for k, (i, j, v) in enumerate(edges):
        ax.plot([pos[i][0], pos[j][0]],[pos[i][1], pos[j][1]],lw=widths[k],alpha=0.8,color="black",zorder=2)
    
    label_pos = {i: (pos[i][0]*1.12, pos[i][1]*1.12) for i in pos}
    for i, lab in enumerate(channel_labels):
        ax.text(label_pos[i][0],label_pos[i][1],lab,ha="center",va="center",fontsize=10)
    
    ax.set_aspect("equal")
    ax.axis("off")

#-------------------------------
# plot D
def feature_importance_val(mat_paths,val_paths,pretrained_paths, fusion_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_val = MultiBranchDataset_val(mat_paths,val_paths)
    val_loader = DataLoader(data_val)

    model = FusionGAT(pretrained_paths=pretrained_paths).to(device)
    model.load_state_dict(torch.load(fusion_path, map_location=device))
    model.eval()

    feat_sum = [[] for _ in range(4)]

    for x_list, adj_list, y in val_loader:
        x_list = [x.to(device).requires_grad_(True) for x in x_list]
        adj_list = [a.to(device) for a in adj_list]

        logits, fusion_alpha = model(x_list, adj_list)
        score = logits[0, 1]
        model.zero_grad()
        score.backward()

        #Gradient × Input
        for i, x in enumerate(x_list):
            grads = x.grad.detach()
            importance = (x * grads).cpu().detach().numpy() 
            importance = np.mean(importance,axis=0)
            feat_sum[i].append(importance)

        for x in x_list:
            if x.grad is not None:
                x.grad.detach_()
                x.grad.zero_()

    feature_importance = {f"branch_{i+1}": feat_sum[i] 
                              for i in range(4)}

    return feature_importance

feature_importance=feature_importance_val(mat_paths,val_paths,pretrained_paths, fusion_path)
    
fea_A = feature_importance["branch_1"]  
fea_B = feature_importance["branch_2"]
fea_C = feature_importance["branch_3"]
fea_D = feature_importance["branch_4"]

def plot_panel_D(ax, i):
    weight = val_alpha[i]
    fea_indival=weight[0]*np.stack(fea_A)[i]+ weight[1]*np.stack(fea_B)[i] + weight[2]*np.stack(fea_C)[i] + weight[3]*np.stack(fea_D)[i]
    fea_indival=fea_indival.reshape(-1) 
    top_idx = np.argsort(np.abs(fea_indival))[-10:][::-1]
    top_features = np.array(cols)[top_idx]
    top_values   = fea_indival[top_idx]
  
    order = np.argsort(np.abs(top_values))
    vals  = top_values[order]
    names = top_features[order]
    
    ax.axvline(0, color='black', lw=1)
    
    colors = ['#fde6d5' if v > 0 else '#cfe3f1' for v in vals]
    ax.barh(range(len(vals)), vals, color=colors, alpha=0.85)
    ax.tick_params(axis='x', labelsize=10)
    
    ax.set_yticks(range(len(vals)), names, fontsize=10)
    ax.set_xlabel("Contribution to TD\n(+ push TD, − push HC)", fontsize=15)
    ax.set_title("D. Feature Importance (Top 10)", pad=15,fontsize=15)

#-------------------------------
# all  
fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=500)
plot_panel_A(axes[0, 0], i)
plot_panel_B(axes[0, 1], i)
plot_panel_C(axes[1, 0], i)
plot_panel_D(axes[1, 1], i)
plt.tight_layout()
plt.show()
 