import os
import numpy as np
import scipy.io as sio
from sklearn.model_selection import StratifiedKFold
from scipy.stats import mannwhitneyu
import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, roc_curve
#--------------
# 5-fold
def load_items_and_labels(mat_path):
    mat = sio.loadmat(mat_path)
    data = mat['data']   
    labels = np.array([int(item[0][0][0][3]) for item in data], dtype=int)
    return data, labels

def save_fold_mat(items, indices, out_path):
    subset = [items[i][0] for i in indices]
    mat_cell = np.empty((len(subset), 1), dtype=object)
    for j, item in enumerate(subset):
        mat_cell[j, 0] = item
    sio.savemat(out_path, {"data": mat_cell})

def split_5fold_stratified(mat_paths, out_dir):
    # the index is determined by microstate A, maintaining subject consistency
    os.makedirs(out_dir, exist_ok=True)
    items_ref, labels = load_items_and_labels(mat_paths[0])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(labels)), labels))

    for mat_path in mat_paths:
        items, labels_check = load_items_and_labels(mat_path)
        base = os.path.splitext(os.path.basename(mat_path))[0]

        for fold_id, (train_idx, test_idx) in enumerate(folds, 1):            
            train_out = os.path.join(out_dir, f"{base}_train_fold{fold_id}.mat")
            test_out   = os.path.join(out_dir, f"{base}_test_fold{fold_id}.mat")
            save_fold_mat(items, train_idx, train_out)
            save_fold_mat(items, test_idx,   test_out)

#------------------
# train
def print_metric_std(name, values,confidence=0.95):
    arr = np.array(values)
    mean = arr.mean()
    std  = arr.std()
    n = len(arr)
    sem  = stats.sem(arr) 
    ci_low, ci_high = stats.t.interval(
        confidence,
        df=n - 1,
        loc=mean,
        scale=sem
    )
    # if the upper bound > 1, then the value = 1
    if ci_high > 100:
        ci_high = 100        
    print(f"{name:<6}: {mean:.4f} ({ci_low:.4f}, {ci_high:.4f})")
    
root = "xx"   
root_weigh="xx"  
metrics_test = {'ACC': [], 'SEN': [], 'SPE': [],'F1': [], 'AUROC': []}
branch=['A','B','C','D']
for fold in range(1, 6):
    pretrained_paths=[]
    mat_paths=[]
    val_paths=[]
    fusion_path=rf"{root_weigh}/fusion_fold{fold}.pth"
    for b in branch:
        mat_path = rf"{root}/GCN_data_{b}_train_fold{fold}.mat"
        val_path   = rf"{root}/GCN_data_{b}_test_fold{fold}.mat"
        pretrained_path  = rf"{root_weigh}/gat_{b}_fold{fold}.pth"        
        mat_paths.append(mat_path)
        val_paths.append(val_path)
        pretrained_paths.append(pretrained_path)    
        train_single_branch(mat_path, val_path, pretrained_path)        
        _,_,acc_val,sen_val,spe_val,f1_val,auc_val=train_fusion_gat(pretrained_paths, mat_paths, val_paths, save_path=fusion_path)
    
    metrics_test['ACC'].append(acc_val)
    metrics_test['SEN'].append(sen_val)
    metrics_test['SPE'].append(spe_val)
    metrics_test['F1'].append(f1_val)
    metrics_test['AUROC'].append(auc_val)

for key in metrics_test.keys():
    print_metric_std(key, metrics_test[key])
    

