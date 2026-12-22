function c=i6Config(profile)
% Keep the I2 tree, model and injection settings except for these three changes.
c=i2Config();
c.variant='I6';
c.useParentLabels=true;    % Read the actual mu before lower-level evaluation.
c.eliteFraction=floor(profile.populationSize/2)/profile.populationSize;
c.minQuality=c.eliteFraction;
d=profile.upperDim;
coefficients=(d+1)*(d+2)/2;
c.minTraining=max(20,ceil(1.5*coefficients));
c.maxTraining=profile.sampleCount;
assert(c.maxTraining>=c.minTraining,'Training cap below the I6 minimum.');
c.minChild=c.minTraining;
c.minParent=2*c.minChild;
c.allowCrossLeaf=true;
end
