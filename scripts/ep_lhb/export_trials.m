function export_trials(pattern)
% Run from the repository root. Original data remain read-only.
root=fullfile(pwd,'Results','ep_lhb');
files=dir(fullfile(root,'cache',pattern));
for k=1:numel(files)
    path=fullfile(files(k).folder,files(k).name);
    [~,stem]=fileparts(path);
    fprintf('Reading %s\n',stem)
    if startsWith(stem,'analysis_'), data=load(path,'analysis'); else, data=load(path,'combined_animals'); end
    if isfield(data,'combined_animals'), rows=data.combined_animals;
    else, rows=data.analysis; end

    parts={}; skips={};
    cols={'TrialNumber','CueTime','OutcomeTime','ITI','NextCue','isStim','isTone','isReward','isPunishment',...
        'RewardSize','PunishSize','performing','nAnticipatoryLicks','nBaselineLicks','ReactionTime','isStim2'};
    for i=1:numel(rows)
        r=rows(i);
        if ~strcmpi(r.name,'dLight'), continue; end
        if ~any(strcmpi(r.event,{'Stim only','Pair','Tone only','Water','Airpuff','Stim','Tone','Stim omission','Pair omission'})),continue;end
        n=size(r.data,1);
        if ~isfield(r,'session')
            r.session='';
            starts=r.options.startIdx.session{1};
        else
            starts=1;
        end
        if n==0 || ~isfield(r.trialInfo,'trialTable') || height(r.trialInfo.trialTable)~=n
            skips{end+1}=sprintf('%s %s %d missing table or mismatched length',r.session,r.event,n);
            continue
        end
        T=r.trialInfo.trialTable;

        a=table(repmat(string(r.animal),n,1),repmat(string(r.session),n,1),...
            repmat(string(r.task),n,1),repmat(string(r.event),n,1),'VariableNames',{'animal','session','task','event'});
        for j=1:numel(cols)
            name=cols{j};
            ind=find(strcmpi(T.Properties.VariableNames,name),1);
            if ~isempty(ind) && (isnumeric(T{:,ind}) || islogical(T{:,ind}))
                a.(name)=double(T{:,ind});
            else
                a.(name)=nan(n,1);
            end
        end
        a.segment=cumsum(ismember((1:n)',starts));
        if isempty(r.session)
            names=unique(string(r.options.sessionList(:)),'stable');
            if length(names)==length(starts)
                a.session=names(a.segment);
            else
                fprintf('Unresolved session order %s %s %s\n',r.animal,r.task,r.event);
            end
        end
        for col={'SessionName'}
            if ismember(col{1},T.Properties.VariableNames)
                a.session=string(T.(col{1}));
            end
        end
        a.recordedTrial=r.trialInfo.trialNumber(:);
        t=r.timestamp(:)';
        a.peak=getAmplitude(r.stageMax.data(:,2),r.stageMin.data(:,2));
        a.pre=mean(r.data(:,t>=-.5 & t<0),2,'omitnan');
        a.preEarly=mean(r.data(:,t>=-1 & t<-.5),2,'omitnan');
        a.evoked=mean(r.data(:,t>=0 & t<.5),2,'omitnan')-a.pre;
        if isempty(r.options.stageTime)
            r.options.stageTime=nan(2,2);
        end
        a.windowStart=repmat(r.options.stageTime(2,1),n,1);
        a.windowEnd=repmat(r.options.stageTime(2,2),n,1);
        for delay=[.5 1 1.5 2]
            a.(sprintf('post%d',delay*1000))=mean(r.data(:,t>=delay & t<delay+.5),2,'omitnan')-mean(r.data(:,t>=delay-.5 & t<delay),2,'omitnan');
        end
        parts{end+1}=a;
    end
    disp(skips(1:min(end,8)))
    if ~isempty(parts)
        out=vertcat(parts{:});
        writetable(out,fullfile(root,[stem,'.csv']))
        fprintf('Saved %d events, skipped %d rows\n',height(out),numel(skips))
    end
    clear data rows
end
end
