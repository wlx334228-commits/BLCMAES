function c=i7Config(d)
% I7 uses the A1 fit and a common radius for between-region deduplication.
if nargin<1,d=2;end
p=(d+1)*(d+2)/2;
c=struct('warmup',10,'minSamples',2*p,'maxTraining',max(40,2*p), ...
    'maxPoints',4,'dedup',.01);
end
