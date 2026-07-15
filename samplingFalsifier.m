function report = samplingFalsifier(net, K, params, domain, options)
%SAMPLINGFALSIFIER Sampling-based search for Lyapunov violations.
%
% This is not formal verification. It checks a mixed random/grid set and
% returns samples where norm(x)^2 > eps_ball and either V(x) <= 0 or
% Vdot(x) >= 0.

if nargin < 5 || isempty(options)
    options = struct();
end
options = setDefaultOption(options, 'numRandom', 10000);
options = setDefaultOption(options, 'gridSize', 81);
options = setDefaultOption(options, 'maxNewSamples', 1024);
options = setDefaultOption(options, 'verbose', true);

thetaRandom = domain.theta(1) + diff(domain.theta) * rand(1, options.numRandom, 'single');
omegaRandom = domain.omega(1) + diff(domain.omega) * rand(1, options.numRandom, 'single');
Xrandom = [thetaRandom; omegaRandom];

thetaGrid = single(linspace(domain.theta(1), domain.theta(2), options.gridSize));
omegaGrid = single(linspace(domain.omega(1), domain.omega(2), options.gridSize));
[Theta, Omega] = meshgrid(thetaGrid, omegaGrid);
Xgrid = [Theta(:)'; Omega(:)'];

Xall = [Xrandom, Xgrid];

chunkSize = 4096;
numSamples = size(Xall, 2);
Vall = zeros(1, numSamples, 'single');
VdotAll = zeros(1, numSamples, 'single');

for startIdx = 1:chunkSize:numSamples
    stopIdx = min(startIdx + chunkSize - 1, numSamples);
    Xchunk = dlarray(Xall(:, startIdx:stopIdx), 'CB');
    [Vchunk, VdotChunk] = dlfeval(@evaluateVAndVdot, net, K, Xchunk, params);
    Vall(startIdx:stopIdx) = gather(extractdata(Vchunk));
    VdotAll(startIdx:stopIdx) = gather(extractdata(VdotChunk));
end

normSq = sum(Xall.^2, 1);
isOutsideOrigin = normSq > params.eps_ball;
isViolation = isOutsideOrigin & (Vall <= 0 | VdotAll >= 0);
violationIdx = find(isViolation);

if numel(violationIdx) > options.maxNewSamples
    [~, order] = sort(max(-Vall(violationIdx), VdotAll(violationIdx)), 'descend');
    violationIdx = violationIdx(order(1:options.maxNewSamples));
end

report.violatingStates = Xall(:, violationIdx);
report.numViolations = nnz(isViolation);
report.numChecked = numSamples;
report.minV = double(min(Vall(isOutsideOrigin)));
report.maxVdot = double(max(VdotAll(isOutsideOrigin)));

if options.verbose
    fprintf('Falsifier checked %d samples, found %d violations.\n', ...
        report.numChecked, report.numViolations);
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

function options = setDefaultOption(options, fieldName, defaultValue)
if ~isfield(options, fieldName) || isempty(options.(fieldName))
    options.(fieldName) = defaultValue;
end
end
