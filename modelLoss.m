function [loss, gradientsNet, gradientK, diagnostics] = modelLoss(net, K, X, params)
%MODELLOSS Lyapunov risk and gradients for a batch of pendulum states.
%
% Inputs:
%   net:    dlnetwork implementing NN_theta.
%   K:      trainable dlarray of size 1-by-2.
%   X:      dlarray, size 2-by-B, format 'CB'. Columns are samples.
%   params: struct with pendulum and loss parameters.
%
% Outputs:
%   loss:         scalar dlarray.
%   gradientsNet: gradients for net.Learnables.
%   gradientK:    gradient for K.
%   diagnostics:  numeric scalar training statistics.

V = lyapunovValue(net, X, params.c);

% Because samples are independent columns, d/dX sum_i V(x_i) gives the
% per-column gradients grad V(x_i).
gradV = dlgradient(sum(V, 'all'), X, 'EnableHigherDerivatives', true);

Xraw = stripdims(X);
Kraw = stripdims(K);
u = Kraw * Xraw;
f = pendulumDynamics(Xraw, u, params);
gradVraw = stripdims(gradV);
Vdot = sum(gradVraw .* f, 1);

lossPos = mean(positivePart(-V), 'all');
lossDeriv = mean(positivePart(Vdot), 'all');

Xorigin = dlarray(zeros(2, 1, 'single'), 'CB');
Vorigin = lyapunovValue(net, Xorigin, params.c);
lossOrigin = Vorigin.^2;
lossControl = params.controllerReg * mean(u.^2, 'all');

loss = lossPos + lossDeriv + lossOrigin + lossControl;

[gradientsNet, gradientK] = dlgradient(loss, net.Learnables, K);

diagnostics.meanV = double(gather(extractdata(mean(V, 'all'))));
diagnostics.maxVdot = double(gather(extractdata(max(Vdot, [], 'all'))));
diagnostics.minV = double(gather(extractdata(min(V, [], 'all'))));
diagnostics.lossPos = double(gather(extractdata(lossPos)));
diagnostics.lossDeriv = double(gather(extractdata(lossDeriv)));
end

function V = lyapunovValue(net, X, c)
Y = forward(net, X);

batchSize = size(X, 2);
x0Data = zeros(2, batchSize, 'like', extractdata(X));
X0 = dlarray(x0Data, 'CB');
Y0 = forward(net, X0);

V = Y - Y0 + c * sum(X.^2, 1);
end

function y = positivePart(x)
% Smoothness is not needed here; max is MATLAB's ReLU-equivalent primitive.
y = max(x, 0);
end
