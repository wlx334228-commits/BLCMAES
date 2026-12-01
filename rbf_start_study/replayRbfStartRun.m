function states=replayRbfStartRun(source,smd,run)
old=load(fullfile(source,sprintf('SMD%d/A4_run%03d.mat',smd,run)));
log=old.ins.predictionInjectionLog; p=krigingTaylorOptions;
states=cell(max(0,numel(log)-10),1);
for t=10:numel(log)-1
    e=log(t); orig=e.next_prediction_model; assert(orig.fitValid);
    X=orig.selectedSamples(:,3:4); UF=orig.selectedSamples(:,end);
    ref=orig.reference; scale=orig.scale;
    region=struct('scale',scale,'radius',1,'lower',old.BI.u_lb,'upper',old.BI.u_ub);
    timer=tic; model=fitInjectionResponse(X,UF,ref,scale,'rbf',orig.seed); fitSec=toc(timer);
    timer=tic; pool=rbfStartCandidatePool(2,(region.lower-ref)/scale,(region.upper-ref)/scale,1,200,orig.seed);
    vals=nonlinearInjectionResponse(model,pool); poolSec=toc(timer);
    [~,best]=max(e.population_UF); [~,histBest]=max(UF);
    ctx=struct('limit',3,'populationBest',e.joint_for_cma_update(best,1:2), ...
        'trainingBest',X(histBest,:),'reference',ref,'scale',scale);
    state=struct('generation',t,'UFE',e.UFE,'reference',ref,'scale',scale, ...
        'progress',(e.UFE-log(10).UFE)/(log(end).UFE-log(10).UFE),'region',region, ...
        'pool',pool,'values',vals,'model',model,'training',orig.selectedSamples,'fits',fitSec);
    blank=orig; blank.valid=false; blank.points=zeros(0,2); blank.valuesF=[]; blank.starts=[];
    blank.mergedPairs=0; blank.convergedPairs=0; blank.acceptedStarts=[]; blank.distinctCount=0;
    blank.x_pred=NaN(1,2); blank.predictedUF=NaN;
    for k=1:3
        name="B"+k; ctx.strategy=name;
        out=searchInjectionResponse(blank,model,region,p,pool,vals,poolSec,ctx);
        assert(numel(out.starts)==5 && all([out.starts.evaluations]<=90) && all([out.starts.updates]<=30));
        assert(isequal(vertcat(out.starts.start),cell2mat(arrayfun(@(s)s.path(1,:),out.starts(:),'UniformOutput',false))));
        if k==1
            dx=max(abs(vertcat(out.starts.z)-vertcat(orig.starts.z)),[],'all');
            assert(isequal(vertcat(out.starts.start),vertcat(orig.starts.start)) && dx<1e-8 ...
                && isequal(out.acceptedStarts,orig.acceptedStarts) && out.distinctCount==orig.distinctCount ...
                && size(out.points,1)==log(t+1).injected_count,'A4 replay mismatch SMD%d run%d gen%d error %.4g',smd,run,t,dx);
            state.replayError=dx;
        end
        state.(name)=out;
    end
    states{t-9}=state;
end
end
