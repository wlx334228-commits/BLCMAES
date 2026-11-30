function o=krigingTaylorOptions
%KRIGINGTAYLOROPTIONS Fixed first-round protocol; no surrogate optimizer.
o=standaloneSurrogateQualityOptions(5);
o.kernel='squaredexponential'; o.meanFunction='constant';
o.noiseSigma=.01; o.hessianConditionMax=1e10;
o.meanCheckTolerance=1e-7; o.minScaleRelative=1e-12;
o.nearDuplicateTolerance=1e-6; o.feasibilityTolerance=1e-8;
end
