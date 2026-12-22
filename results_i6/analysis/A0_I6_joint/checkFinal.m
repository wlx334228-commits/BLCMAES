function checkFinal()
out=fileparts(mfilename('fullpath'));
items=zeros(960,11);j=0;
for d=[5 10 20]
for s=1:8
for r=1:20
for v=[0 6]
if v==6
 f=sprintf('results_i6/D%d_SMD%d_run%02d_I6.mat',d,s,r);
elseif d==5
 f=sprintf('results_cooperative_rbf/SMD1_2_3_4_5_6_7_8_20runs/SMD%d_A0_run%02d.mat',s,r);
else
 f=sprintf('results_i2/high_dim/D%d_SMD%d_run%02d_A0.mat',d,s,r);
end
a=load(f,'ins','BI','meta');i=a.ins; b=a.BI;
assert(a.meta.seed==(s-1)*20+r && b.dim==d && b.l_ftol==1e-6 && b.u_ftol==1e-6);
% Conditional minimum of the unnegated SMD lower objective.
% Lower-only and coupling terms can attain zero at every feasible upper point.
x=i.UX(:);x1=x(1:ceil(b.u_dim/2));
if s==7, base=sum(x1.^3);elseif s==8,base=sum(abs(x1));else,base=sum(x1.^2);end
gap=-i.LF-base;
assert(gap>=-1e-10);
j=j+1;
items(j,:)=[d s r v abs(i.UF-b.u_fopt) abs(i.LF-b.l_fopt) i.UFEs i.LFEs b.UmaxFEs base max(0,gap)];
end
end
end
disp([d j])
end
writetable(array2table(items,'VariableNames',{'dimension','SMD','run','id','u_mat','l_mat','ufe_mat','lfe_mat','budget','lower_min_given_x','lower_gap'}),fullfile(out,'audit.csv'));
end
