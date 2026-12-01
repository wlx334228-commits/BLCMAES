function D=compareStartStrategiesToA0(folder,outputFile)
% Two-sided independent-sample rank-sum tests on the four terminal metrics.
% Each problem contributes 20 seeds per strategy. Lower values are better.
if nargin<1 || isempty(folder)
    root=fileparts(fileparts(mfilename('fullpath')));
    folder=fullfile(root,'results_rbf_start_strategies','SMD1-8_20runs','full');
end
if nargin<2, outputFile=fullfile(folder,'A0_ranksum_unadjusted_005.csv'); end
R=readtable(fullfile(folder,'runs.csv'),'TextType','string');
P=readtable(fullfile(folder,'paired_terminal.csv'),'TextType','string');
assert(height(R)==800); rows={};
for i=1:8
  baseline=sortrows(R(R.SMD==i & R.variant=="A0",:),'seed');
  for v=["A1","B1","B2","B3"]
    grp=sortrows(R(R.SMD==i & R.variant==v,:),'seed');
    assert(height(grp)==20 && numel(unique(grp.seed))==20 && isequal(grp.seed,baseline.seed));
    for m=["upper_error","lower_error","UFE","LFE"]
      x=grp.(m); y=baseline.(m);
      assert(all(isfinite([x;y])));
      p=ranksum(x,y,'method','approximate','tail','both');
      cmp=x-y'; win=mean((cmp(:)<0)+0.5*(cmp(:)==0));
      flag="=";
      if p<.05
          if win>.5
              flag="+";
          else
              flag="-";
          end
      end
      q=P(P.SMD==i & P.variant==v & P.reference=="A0" & P.subset=="all" & P.metric==m,:);
      assert(height(q)==1 && q.n==20);
      rows(end+1,:)={i,v,m,20,median(x),median(y),p,flag,win,q.p,sum(grp.joint_success),sum(baseline.joint_success)};
    end
  end
end
D=cell2table(rows,'VariableNames',{'SMD','variant','metric','n_per_group','median_variant','median_A0','ranksum_p_two_sided','mark','probability_lower_with_half_ties','paired_signedrank_p_two_sided','variant_joint_success_count','A0_joint_success_count'});
writetable(D,outputFile);
end
