function keep=keepCooperativeRbfPoint(previous,point,scale,threshold)
% Models arrive in priority order; compare geometry only.
keep=all(vecnorm(previous-point,2,2)/scale>threshold);
end
