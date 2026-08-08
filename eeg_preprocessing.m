% EEG preprocessing
% 1. Channel selection
% 2. Channel location
% 3. Resampling
% 4. Filtering
% 5. Bad channel detection and automatic interpolation
% 6. Re-reference
% 7. ICA + ICLabel
% 8. Remove electromyography
% 9. Select middle 5min eyes-closed EEG
% 10. Divide into non-overlapping 2s epochs
% 11. Automatic bad epoch rejection

EEG = pop_importNeuracle(filename);
EEG = eeg_checkset( EEG );
% 1. Channel selection
EEG = pop_select( EEG, 'rmchannel',{'A1','A2','Oz','CB1','CB2','FC1','FC2','FC3','FC4','FC5','FC6','FT7','FT8'}); 
EEG = eeg_checkset( EEG );
% 2. Channel location
EEG = pop_chanedit(EEG, 'lookup','D:\\MATLAB\\R2023b\\eeglab\\plugins\\dipfit\\standard_BEM\\elec\\standard_1005.elc','load',{'D:\\MATLAB\\R2023b\\eeglab\\19.ced'},'filetype','autodetect'); 
EEG = eeg_checkset( EEG );
% 3. Resampling
EEG = pop_resample( EEG, 256); 
EEG = eeg_checkset( EEG );
% 4. Filtering
EEG = pop_basicfilter( EEG,  1:19 , 'Boundary', 'boundary', 'Cutoff', [ 0.5 70], 'Design', 'butter', 'Filter', 'bandpass', 'Order',  2 );
EEG = pop_basicfilter( EEG,  1:19 , 'Cutoff',  50, 'Design', 'notch', 'Filter', 'PMnotch', 'Order',  180 ); 
EEG = eeg_checkset( EEG );
stru = EEG.chanlocs;
% 5. Bad channel detection and automatic interpolation
EEG = pop_rejchan(EEG, 'elec',1:19 ,'threshold',5,'norm','on','measure','kurt'); 
EEG = pop_interp(EEG, stru, 'spherical');
EEG = eeg_checkset( EEG );
% 6. Re-reference
EEG = pop_reref( EEG, []); 
EEG = eeg_checkset( EEG );
% 7.ICA
EEG = pop_runica(EEG, 'icatype', 'runica', 'extended',1,'interrupt','on');
EEG = eeg_checkset( EEG );
% ICLabel
EEG = pop_iclabel(EEG, 'default');
EEG = eeg_checkset(EEG);
EEG = pop_icflag(EEG,[NaN NaN; 0.9 1; 0.9 1; 0.9 1; NaN NaN; NaN NaN; NaN NaN]);
% Brain; Muscle; Eye; Heart; Line noise; Channel noise; Other
badIC = find(EEG.reject.gcompreject);
if ~isempty(badIC)
    EEG = pop_subcomp(EEG, badIC, 0);
end
EEG = eeg_checkset(EEG);
% 8. Remove electromyography
EEG = pop_autobssemg( EEG, 6, 6, 'bsscca', {'eigratio', 1000000}, 'emg_psd', {'ratio', 10,'fs', 256,'femg', 15,'estimator',spectrum.welch({'Hamming'}, 128),'range', [0  9]});
EEG = eeg_checkset( EEG );
% 9. Select middle 5min eyes-closed EEG
middleIndex = round(n/2);% n:time of duration
if n <= 300
    a=n;
    EEG = pop_epoch( EEG, {  '闭眼'  }, [0 a]); % if less than 5min, extract all.
    EEG = eeg_checkset( EEG );
else
    startIndex = middleIndex - round(300 / 2);
    endIndex = startIndex + 300;
    a=[startIndex endIndex];
    EEG = pop_epoch( EEG, {  '闭眼'  }, a); 
    EEG = eeg_checkset( EEG );
end
% 10. Divide into non-overlapping 2s epochs
EEG = eeg_regepochs(EEG, 'recurrence', 2, 'limits', [0 2], 'rmbase', NaN); 
EEG = eeg_checkset( EEG );
% 11. Automatic bad epoch rejection
nepochs = EEG.trials;
bad_epoch  = false(1, nepochs);
for ep = 1:nepochs   
    x = double(EEG.data(:,:,ep));   
    if max(abs(x(:))) > 200
        bad_epoch(ep) = true;
    end
end
EEG = pop_rejepoch(EEG, bad_epoch, 0);
EEG = eeg_checkset(EEG);
% It is necessary to conduct a visual inspection of the processed data.
pop_eegplot( EEG, 1, 1, 1);
% save
EEG = pop_saveset( EEG, 'filename','filename','filepath',' ');
EEG = eeg_checkset( EEG );