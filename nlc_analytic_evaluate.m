function out = nlc_analytic_evaluate(weights, K, X, param, config)
%NLC_ANALYTIC_EVALUATE Direct 2-6-1 evaluation shared by diagnostics.
arguments
    weights (1,1) struct
    K
    X (2,:) double
    param (1,1) struct
    config (1,1) struct
end
if isa(K,'dlarray')
    K = double(gather(extractdata(K)));
else
    K = double(K);
end
K = reshape(K, 1, 2);
Z = weights.W1*X + weights.b1;
H = tanh(Z);
preOutput = weights.W2*H + weights.b2;
VRaw = tanh(preOutput);
VCert = VRaw - weights.VRawAtOrigin;

% dV/dx=(1-Vraw^2).*W2*diag(1-h^2)*W1, vectorized by sample.
outputSlope = 1 - VRaw.^2;
hiddenSlope = 1 - H.^2;
weightedHidden = weights.W2.' .* outputSlope .* hiddenSlope;
gradV = weights.W1.' * weightedHidden;

u = K*X;
f = [X(2,:); ...
    (param.m*param.g*param.L*sin(X(1,:)) - param.b*X(2,:) + u) / ...
    (param.m*param.L^2)];
Vdot = sum(gradV .* f, 1);
normSq = sum(X.^2, 1);

out.VRaw = VRaw;
out.VCert = VCert;
out.gradV = gradV;
out.Vdot = Vdot;
out.u = u;
out.f = f;
out.normSq = normSq;
out.positiveScore = config.cV*normSq - VCert;
out.decreaseScore = Vdot + config.cD*normSq;
end
