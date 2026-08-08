# An Interpretable Multi-branch Graph Attention Network for Precise Predicting Tic Disorders in Children Based on EEG Microstates



## Usage



### Step 1. Preprocessing (MATLAB)

Run the MATLAB scripts to preprocess EEG and extract features:  

```matlab

run('eeg_preprocessing.m')

run('feature_extraction.m')

```



### Step 2. Modeling (Python)

Train and evaluate the model:  

```bash

python GAT.py 

python train.py 

```



### Step 3. Interpretation (Python)

Interpretation of each subject:  

```bash

python interpretation.py 

```




