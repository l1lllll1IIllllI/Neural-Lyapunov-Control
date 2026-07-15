function report = verify_neural_network_equivalence(netV, K, param, config)
%VERIFY_NEURAL_NETWORK_EQUIVALENCE Compare dlnetwork AD and analytic formulas.
% With no inputs, a deterministic 2-6-1 candidate is created. The test must
% pass before any concrete weights are exported to a dReal expression.
if nargin == 0
    config = neural_lyapunov_config(true);
    [netV, K, param] = nlc_create_candidate(config);
elseif nargin ~= 4
    error('NLC:BadInput', 'Provide either zero inputs or netV, K, param, config.');
end
validateattributes(config.equivalenceSamples, {'numeric'}, {'scalar','integer','>=',100});

rng(config.randomSeed + 17, 'twister');
X = -config.stateBound + 2*config.stateBound*rand(2, config.equivalenceSamples);
dlX = dlarray(single(X), 'CB');
[VRawDL, VCertDL, gradDL, VdotDL] = dlfeval(@evaluateWithAD, netV, K, dlX, param);

weights = nlc_extract_parameters(netV);
analytic = nlc_analytic_evaluate(weights, K, X, param, config);
report.numSamples = config.equivalenceSamples;
report.maxAbsVRawError = max(abs(double(extractdata(VRawDL)) - analytic.VRaw), [], 'all');
report.maxAbsVCertError = max(abs(double(extractdata(VCertDL)) - analytic.VCert), [], 'all');
report.maxAbsGradError = max(abs(double(extractdata(gradDL)) - analytic.gradV), [], 'all');
report.maxAbsVdotError = max(abs(double(extractdata(VdotDL)) - analytic.Vdot), [], 'all');
report.toleranceV = 1e-6;
report.toleranceGrad = 1e-5;
report.toleranceVdot = 1e-4;
report.passed = report.maxAbsVRawError < report.toleranceV && ...
    report.maxAbsVCertError < report.toleranceV && ...
    report.maxAbsGradError < report.toleranceGrad && ...
    report.maxAbsVdotError < report.toleranceVdot;
report.VRawAtOrigin = weights.VRawAtOrigin;

projectRoot = fileparts(mfilename('fullpath'));
resultsDir = fullfile(projectRoot, 'results');
if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
save(fullfile(resultsDir, 'network_equivalence_test.mat'), 'report');
textPath = fullfile(resultsDir, 'network_equivalence_test.txt');
fid = fopen(textPath, 'w');
if fid < 0, error('NLC:WriteFailed', 'Cannot write %s.', textPath); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, 'Neural network analytic equivalence test\n');
fprintf(fid, 'samples: %d\nV_raw max abs error: %.17g\n', report.numSamples, report.maxAbsVRawError);
fprintf(fid, 'V_cert max abs error: %.17g\ngradV max abs error: %.17g\n', ...
    report.maxAbsVCertError, report.maxAbsGradError);
fprintf(fid, 'Vdot max abs error: %.17g\npassed: %d\n', report.maxAbsVdotError, report.passed);

fprintf('Equivalence: V %.3e, Vcert %.3e, grad %.3e, Vdot %.3e; passed=%d\n', ...
    report.maxAbsVRawError, report.maxAbsVCertError, report.maxAbsGradError, ...
    report.maxAbsVdotError, report.passed);
if ~report.passed
    error('NLC:EquivalenceFailed', ...
        'Analytic evaluator differs from dlnetwork; dReal export is blocked.');
end
end

function [VRaw, VCert, gradV, Vdot] = evaluateWithAD(netV, K, X, param)
VRaw = forward(netV, X);
X0 = dlarray(zeros(size(X), 'like', extractdata(X)), 'CB');
VRaw0 = forward(netV, X0);
VCert = VRaw - VRaw0;
gradV = dlgradient(sum(VCert, 'all'), X, EnableHigherDerivatives=true);
Xraw = stripdims(X);
Kraw = stripdims(K);
u = Kraw*Xraw;
f = [Xraw(2,:); ...
    (param.m*param.g*param.L*sin(Xraw(1,:)) - param.b*Xraw(2,:) + u) / ...
    (param.m*param.L^2)];
Vdot = sum(stripdims(gradV).*f, 1);
end
