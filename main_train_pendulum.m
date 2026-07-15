%% Neural Lyapunov Control for an inverted pendulum
% Reproducible MATLAB-only implementation inspired by:
% "Neural Lyapunov Control", NeurIPS 2019.
%
% State convention:
%   x = [theta; omega], stored as 2-by-B arrays.
%   dlarray data use format 'CB': C = state channel, B = batch/sample.

clear; clc; close all;
rng(0);

resultsDir = fullfile(pwd, 'results');
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

params.g = 9.81;
params.m = 1.0;
params.l = 1.0;
params.c = 0.01;
params.eps_ball = 1e-4;
params.controllerReg = 1e-4;

train.numIterations = 3000;
train.batchSize = 512;
train.learnRate = 1e-3;
train.gradDecay = 0.9;
train.sqGradDecay = 0.999;
train.falsifierPeriod = 200;
train.maxBufferSize = 5000;
train.bufferFraction = 0.25;

domain.theta = [-2, 2];
domain.omega = [-3, 3];

net = createLyapunovNet();

% K is trainable and has size 1-by-2 so that u = K*x gives 1-by-B.
K = dlarray(single([-20, -8]));

trailingAvgNet = [];
trailingAvgSqNet = [];
trailingAvgK = [];
trailingAvgSqK = [];

lossHistory = zeros(train.numIterations, 1);
meanVHistory = zeros(train.numIterations, 1);
maxVdotHistory = zeros(train.numIterations, 1);
minVHistory = zeros(train.numIterations, 1);
counterexampleBuffer = zeros(2, 0, 'single');

fprintf('Training Neural Lyapunov controller for inverted pendulum...\n');

for iter = 1:train.numIterations
    X = sampleStates(train.batchSize, domain);

    if ~isempty(counterexampleBuffer)
        nBuf = min(size(counterexampleBuffer, 2), ...
            max(1, round(train.bufferFraction * train.batchSize)));
        idx = randi(size(counterexampleBuffer, 2), [1, nBuf]);
        X(:, 1:nBuf) = counterexampleBuffer(:, idx);
    end

    dlX = dlarray(X, 'CB');
    [loss, gradientsNet, gradientK, diagnostics] = dlfeval( ...
        @modelLoss, net, K, dlX, params);

    [net, trailingAvgNet, trailingAvgSqNet] = adamupdate( ...
        net, gradientsNet, trailingAvgNet, trailingAvgSqNet, iter, ...
        train.learnRate, train.gradDecay, train.sqGradDecay);

    [K, trailingAvgK, trailingAvgSqK] = adamupdate( ...
        K, gradientK, trailingAvgK, trailingAvgSqK, iter, ...
        train.learnRate, train.gradDecay, train.sqGradDecay);

    lossHistory(iter) = double(gather(extractdata(loss)));
    meanVHistory(iter) = diagnostics.meanV;
    maxVdotHistory(iter) = diagnostics.maxVdot;
    minVHistory(iter) = diagnostics.minV;

    if mod(iter, train.falsifierPeriod) == 0 || iter == 1
        falsifierOptions.numRandom = 4000;
        falsifierOptions.gridSize = 61;
        falsifierOptions.maxNewSamples = 512;
        falsifierOptions.verbose = false;
        report = samplingFalsifier(net, K, params, domain, falsifierOptions);

        if ~isempty(report.violatingStates)
            counterexampleBuffer = [counterexampleBuffer, report.violatingStates]; %#ok<AGROW>
            if size(counterexampleBuffer, 2) > train.maxBufferSize
                counterexampleBuffer = counterexampleBuffer(:, end-train.maxBufferSize+1:end);
            end
        end

        fprintf(['Iter %4d | loss %.4e | min V %.4e | max Vdot %.4e | ' ...
            'K = [%.4f %.4f] | violations %d | buffer %d\n'], ...
            iter, lossHistory(iter), diagnostics.minV, diagnostics.maxVdot, ...
            double(extractdata(K(1))), double(extractdata(K(2))), ...
            report.numViolations, size(counterexampleBuffer, 2));
    end
end

results.lossHistory = lossHistory;
results.meanVHistory = meanVHistory;
results.maxVdotHistory = maxVdotHistory;
results.minVHistory = minVHistory;
results.K = double(extractdata(K));
results.counterexampleBuffer = counterexampleBuffer;
results.domain = domain;

fprintf('Training complete. Final K = [%.6f %.6f]\n', results.K(1), results.K(2));

results.finalVerification = verifyDenseGrid(net, K, params, domain, 201);
fprintf('\nFinal dense verification grid (%d x %d):\n', ...
    results.finalVerification.gridSize, results.finalVerification.gridSize);
fprintf('  min V: %.6e\n', results.finalVerification.minV);
fprintf('  max Vdot: %.6e\n', results.finalVerification.maxVdot);
fprintf('  number of V violations: %d\n', results.finalVerification.numVViolations);
fprintf('  number of Vdot violations: %d\n', results.finalVerification.numVdotViolations);
fprintf('  total violations: %d\n', results.finalVerification.totalViolations);

trainedNet = net;
controllerK = results.K;
save(fullfile(resultsDir, 'trained_pendulum_controller.mat'), ...
    'trainedNet', 'controllerK', 'results', 'params', 'domain', 'train');

plotResults(net, K, params, domain, results, resultsDir);

function X = sampleStates(batchSize, domain)
% Return a 2-by-B single array with columns x_i = [theta_i; omega_i].
theta = domain.theta(1) + diff(domain.theta) * rand(1, batchSize, 'single');
omega = domain.omega(1) + diff(domain.omega) * rand(1, batchSize, 'single');
X = [theta; omega];
end

function stats = verifyDenseGrid(net, K, params, domain, gridSize)
theta = single(linspace(domain.theta(1), domain.theta(2), gridSize));
omega = single(linspace(domain.omega(1), domain.omega(2), gridSize));
[Theta, Omega] = meshgrid(theta, omega);
X = [Theta(:)'; Omega(:)'];

[V, Vdot] = evaluateGrid(net, K, X, params);
normSq = sum(X.^2, 1);
isOutsideOrigin = normSq > params.eps_ball;
isVViolation = isOutsideOrigin & (V <= 0);
isVdotViolation = isOutsideOrigin & (Vdot >= 0);

stats.gridSize = gridSize;
stats.thetaRange = domain.theta;
stats.omegaRange = domain.omega;
stats.numChecked = numel(V);
stats.minV = double(min(V(isOutsideOrigin)));
stats.maxVdot = double(max(Vdot(isOutsideOrigin)));
stats.numVViolations = nnz(isVViolation);
stats.numVdotViolations = nnz(isVdotViolation);
stats.totalViolations = nnz(isVViolation | isVdotViolation);
end

function [V, Vdot] = evaluateGrid(net, K, X, params)
chunkSize = 4096;
numSamples = size(X, 2);
V = zeros(1, numSamples, 'single');
Vdot = zeros(1, numSamples, 'single');

for startIdx = 1:chunkSize:numSamples
    stopIdx = min(startIdx + chunkSize - 1, numSamples);
    Xchunk = dlarray(X(:, startIdx:stopIdx), 'CB');
    [Vchunk, VdotChunk] = dlfeval(@evaluateVAndVdot, net, K, Xchunk, params);
    V(startIdx:stopIdx) = gather(extractdata(Vchunk));
    Vdot(startIdx:stopIdx) = gather(extractdata(VdotChunk));
end
end

function [V, Vdot] = evaluateVAndVdot(net, K, X, params)
V = localLyapunovValue(net, X, params.c);
gradV = dlgradient(sum(V, 'all'), X, 'EnableHigherDerivatives', true);
Xraw = stripdims(X);
Kraw = stripdims(K);
u = Kraw * Xraw;
f = pendulumDynamics(Xraw, u, params);
gradVraw = stripdims(gradV);
Vdot = sum(gradVraw .* f, 1);
end

function V = localLyapunovValue(net, X, c)
Y = forward(net, X);
batchSize = size(X, 2);
X0 = dlarray(zeros(2, batchSize, 'like', extractdata(X)), 'CB');
Y0 = forward(net, X0);
V = Y - Y0 + c * sum(X.^2, 1);
end
