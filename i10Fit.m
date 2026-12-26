function [q,reason,valid]=i10Fit(h,ids,center,t,lo,hi,c,opt)
% Both trial and formal fits return predicted UF in original units.
opt.useAllHistory=true;
opt.sampleCount=min(c.maxTraining,numel(ids));
q=fitLocalUpperQuadratic([h.generation(ids) h.slot(ids) h.X(ids,:) h.UF(ids)],center,t,opt);
reason=q.reason;valid=false;
if ~q.valid,return;end
if ~isfinite(q.predictedUF)
    reason='nonfinite_prediction';
elseif any(q.x_pred<=lo | q.x_pred>=hi)
    reason='outside_or_on_region';
else
    valid=true;reason='valid';
end
end
