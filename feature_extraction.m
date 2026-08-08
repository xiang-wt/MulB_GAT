eeglab;
load('xx', 'common_prototypes'); % load microstate template
n_channels = 19;
freqBands = {
        'delta', [0.5 4];
        'theta', [4 8];
        'alpha', [8 13];
        'beta',  [13 30];
        'gamma', [30 70];
    };
micro = {'A','B','C','D'}; % identify the microstates A,B,C and D based on the EEG clustering results
n_bands = length(freqBands);

for ms = 1:length(micro)
    GCN_data{ms} = struct('node_feat', [], 'edge_index', [], 'edge_weight', []); 
end
% divide data into different microstates
EEG = pop_loadset('filename',xx,'filepath',xx);
data = EEG.data;
n_epochs = size(data,3);
EEG_cont = EEG;
EEG_cont.data = reshape(EEG.data,EEG.nbchan,EEG.pnts*EEG.trials);
EEG_cont.pnts=size(EEG_cont.data,2);
EEG_cont.trials=1;
EEG_cont.times=(0:EEG_cont.pnts-1)/EEG_cont.srate;
EEG_cont.microstate.prototypes = common_prototypes;   
EEG_cont = pop_micro_fit( EEG_cont, 'polarity', 0 );
EEG_cont = pop_micro_smooth( EEG_cont, 'label_type', 'backfit', 'smooth_type', 'reject segments', 'minTime', 30, 'polarity', 0 ); 
labels = EEG_cont.microstate.fit.labels;
labels_epoch = reshape(labels,EEG.pnts,EEG.trials);
% plv calculation     
plv_results = cell(1, length(n_epochs));   
for ms = 1:4
    band_plvs = struct();   
    for b = 1:n_bands
        band_name = freqBands{b,1};
        band_range = freqBands{b,2};    
        plv_list = {};  
        for ep = 1:n_epochs
            data_epoch = data(:,:,ep);  % [channels x time]
            mask = labels_epoch(:,ep)==ms;%Select out the points corresponding to each microstate
            %250ms, ensuring that theta has a complete cycle
            if sum(mask)<65 %This epoch does not contain the data of this micro-state.
                continue
            end
            % Filtering
            [b,a] = butter(4,band_range/(EEG.srate/2),'bandpass');
            filt_data = filtfilt(b, a, double(data_epoch'));%IIR Filtering
            % Phase calculation
            analytic_signal = hilbert(filt_data)';
            phase_data = angle(analytic_signal);   
            % Calculate PLV
            phase_ms=phase_data(:,mask);%All time points in the same microstate of 2S epoch
            plv_matrix = zeros(n_channels); 
            for ch1 = 1:n_channels
                for ch2 = 1:n_channels
                    phase_diff = phase_ms(ch1,:) - phase_ms(ch2,:);
                    plv_matrix(ch1, ch2) = abs(mean(exp(1i * phase_diff)));
                end
            end     
            plv_list{end+1} = plv_matrix;
        end    
        band_plvs.(band_name) = plv_list;
    end    
    plv_results{ms} = band_plvs;
end
% feature extraction based on PLV
for ms = 1:length(plv_results)
    freq_struct = plv_results{ms};
    fea=[];
    edge_accum = zeros(19, 19); 
    for f = 1:n_bands
        band = freqBands{f,1};
        FCs = freq_struct.(band);  
        v = length(FCs);  
        matrix_size = size(FCs{1});
        plv_sum = zeros(matrix_size);
        for k = 1:v
            plv_sum = plv_sum + FCs{k};
        end
        plv_ave = plv_sum / v;
        W = abs(plv_ave);               
        W(1:size(W,1)+1:end) = 0;
        edge_accum=edge_accum + plv_ave;
        
        % retain the top 30% of maximum connections
        threshold = 0.3;
        W = threshold_proportional(W, threshold);
        deg = degrees_und(W);% Degree
        cc = clustering_coef_wu(W);% Clustering coefficient
        loc_eff = efficiency_wei(W, 1);  % Local efficiency
        eig_cent = eigenvector_centrality_und(W);% Eigenvector centrality
        D = weight_conversion(W, 'lengths');  % convert the weights to distances to avoid Inf or Nan
        bc = betweenness_wei(D);% Betweenness centrality
        str = strengths_und(W);% Strength

        T = zeros(n_channels,1);% Time variability
        S = zeros(n_channels,1);% Spatial variability
        for i = 1:n_channels
            F_i = zeros(v, n_channels - 1);
            Fsij = zeros(n_channels - 1,v);
            for k = 1:v
                row = FCs{k}(i, :);% FC: all segments, v: number of segments
                row(i) = [];  % remove the diagonal
                F_i(k,:) = row;
                column = FCs{k}(:,i);
                column(i) = [];                      
                Fsij(:,k) = column; 
            end
            % corrcoef
            Rt = corrcoef(F_i');  % [v x v]
            upper_tri_t = triu(Rt,1);  
            T(i) = 1 - mean(upper_tri_t(upper_tri_t~=0), 'omitnan');
            Rs = corrcoef(Fsij'); % [18 x 18]
            upper_tri_s = triu(Rs,1);
            S(i) = 1 - mean(upper_tri_s(upper_tri_s~=0), 'omitnan');    
        end
        
        features = [deg', cc, loc_eff, eig_cent, bc, str',T,S];   % 19×8
        fea = [fea,features];
    end

    avg_W = edge_accum / n_bands;
    [row, col] = find(triu(avg_W,1));
    edge_idx = [row'; col'];  % [2 × 171]
    edge_val = avg_W(sub2ind([19,19], row, col))';  % [1 × 171]
    gcn_sample.node_fea = fea;  % [19 × 40]delta*8,theta*8,alpha*8,beta*8,gamma*8
    gcn_sample.edge_index = edge_idx;          % [2 × 171]
    gcn_sample.edge_attr  = edge_val;          % [1 × 171]

    GCN_data{ms} = gcn_sample;
end