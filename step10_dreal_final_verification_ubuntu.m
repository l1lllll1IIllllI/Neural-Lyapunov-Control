function result = step10_dreal_final_verification_ubuntu(config)
%STEP10_DREAL_FINAL_VERIFICATION_UBUNTU Formal learner-falsifier for Ubuntu.
% The certified object is the concrete double-precision network encoded in
% each generated Python query, not an abstract neural-network architecture.
if nargin < 1, config = neural_lyapunov_config(false); end
projectRoot = fileparts(mfilename('fullpath'));
dirs = prepareDirectories(projectRoot);
[pythonExecutable, environment] = checkEnvironment(projectRoot, dirs, config);
rng(config.randomSeed, 'twister');

[netV, K, param, sourceFile] = loadOrCreateCandidate(projectRoot, config);
fprintf('Candidate source: %s\n', sourceFile);
equivalence = verify_neural_network_equivalence(netV, K, param, config);
counterexampleBuffer = loadContinuousCounterexamples(projectRoot, config);

formalHistory = struct([]);
certified = false;
for formalIteration = 1:config.maxFormalIterations
    weights = nlc_extract_parameters(netV);
    positive = runDRealQuery('positive', formalIteration, weights, K, param, ...
        config, pythonExecutable, dirs.dreal);
    decrease = runDRealQuery('decrease', formalIteration, weights, K, param, ...
        config, pythonExecutable, dirs.dreal);
    formalHistory(formalIteration).iteration = formalIteration; %#ok<AGROW>
    formalHistory(formalIteration).positive = positive;
    formalHistory(formalIteration).decrease = decrease;
    formalHistory(formalIteration).weights = weights;

    if strcmp(positive.status, 'UNSAT') && strcmp(decrease.status, 'UNSAT')
        certified = true;
        fprintf('Formal iteration %d: both counterexample queries are UNSAT.\n', formalIteration);
        break;
    end

    newPoints = zeros(2, 0);
    for query = {positive, decrease}
        q = query{1};
        if strcmp(q.status, 'DELTA_SAT') && all(isfinite(q.midpoint))
            newPoints(:,end+1) = q.midpoint(:); %#ok<AGROW>
        elseif strcmp(q.status, 'ERROR')
            error('NLC:DRealQueryFailed', ...
                'dReal %s query failed. See %s.', q.kind, q.outputFile);
        end
    end
    if isempty(newPoints)
        warning('NLC:NoCounterexamples', ...
            'No usable DELTA_SAT midpoint was returned; stopping unverified.');
        break;
    end
    % Do not mutate the candidate after its final formal check.  Otherwise
    % the saved network would not be the concrete network described by the
    % last dReal query and formalHistory weights.
    if formalIteration == config.maxFormalIterations
        warning('NLC:FormalIterationLimit', ...
            'Formal iteration limit reached; saving the last queried candidate unverified.');
        break;
    end
    counterexampleBuffer = augmentBuffer(counterexampleBuffer, newPoints, config);
    [netV, K, trainReport] = retrainCandidate(netV, K, param, config, counterexampleBuffer);
    formalHistory(formalIteration).retraining = trainReport;
    checkpoint = fullfile(dirs.checkpoints, sprintf('formal_%02d_candidate.mat', formalIteration));
    save(checkpoint, 'netV', 'K', 'param', 'config', 'counterexampleBuffer', ...
        'formalHistory', 'equivalence');
end

KFinal = double(gather(extractdata(K)));
verification = struct('equivalence', equivalence, 'environment', environment);
certificateDefinition = config.certificateDefinition;
weights = nlc_extract_parameters(netV);
VRawAtOrigin = weights.VRawAtOrigin;
dRealStatus = finalStatus(formalHistory, certified);
delta = config.delta;
epsilon = config.epsilon;
stateBound = config.stateBound;
denseGridReport = struct();
trajectoryReport = struct();

result = struct('netV', netV, 'KFinal', KFinal, 'param', param, 'config', config, ...
    'verification', verification, 'certificateDefinition', certificateDefinition, ...
    'VRawAtOrigin', VRawAtOrigin, 'formalHistory', formalHistory, ...
    'dRealStatus', dRealStatus, 'delta', delta, 'epsilon', epsilon, ...
    'stateBound', stateBound, 'counterexampleBuffer', counterexampleBuffer, ...
    'denseGridReport', denseGridReport, 'trajectoryReport', trajectoryReport, ...
    'certified', certified);

if certified
    outputFile = fullfile(projectRoot, 'step10_dreal_certified_neural_lyapunov.mat');
else
    outputFile = fullfile(projectRoot, 'step10_dreal_unverified_candidate.mat');
end
save(outputFile, 'netV', 'KFinal', 'param', 'config', 'verification', ...
    'certificateDefinition', 'VRawAtOrigin', 'formalHistory', 'dRealStatus', ...
    'delta', 'epsilon', 'stateBound', 'counterexampleBuffer', ...
    'denseGridReport', 'trajectoryReport', 'certified');
result.outputFile = outputFile;
fprintf('Formal stage finished: %s; certified=%d\n', dRealStatus, certified);
end

function dirs = prepareDirectories(root)
dirs.results = fullfile(root, 'results');
dirs.dreal = fullfile(dirs.results, 'dreal');
dirs.plots = fullfile(dirs.results, 'plots');
dirs.checkpoints = fullfile(dirs.results, 'checkpoints');
names = struct2cell(dirs);
for i = 1:numel(names)
    if ~exist(names{i}, 'dir') && ~mkdir(names{i})
        error('NLC:DirectoryCreateFailed', 'Cannot create directory %s.', names{i});
    end
end
probe = fullfile(dirs.results, '.write_probe');
fid = fopen(probe, 'w');
if fid < 0, error('NLC:NotWritable', 'Project results directory is not writable.'); end
fclose(fid); delete(probe);
end

function [python, report] = checkEnvironment(root, dirs, config)
fprintf('MATLAB %s on %s\n', version, computer);
required = {'Neural_Network_Toolbox','Control_Toolbox','Optimization_Toolbox'};
labels = {'Deep Learning Toolbox','Control System Toolbox','Optimization Toolbox'};
available = false(size(required));
for i = 1:numel(required)
    available(i) = license('test', required{i});
    if ~available(i), error('NLC:MissingToolbox', '%s license is unavailable.', labels{i}); end
end
candidates = {fullfile(root,'.venv-dreal','bin','python'), 'python3', 'python'};
python = '';
for i = 1:numel(candidates)
    candidate = candidates{i};
    if contains(candidate, filesep)
        okay = isfile(candidate);
    else
        [status,~] = system(sprintf('command -v %s >/dev/null 2>&1', candidate));
        okay = status == 0;
    end
    if okay, python = candidate; break; end
end
if isempty(python), error('NLC:NoPython', 'No Python executable was found.'); end
importCommand = sprintf('"%s" -c "from dreal import *; print(''DREAL_IMPORT_OK'')" 2>&1', python);
[status, output] = system(importCommand);
fid = fopen(fullfile(dirs.dreal, 'environment_check.txt'), 'w');
if fid >= 0
    fprintf(fid, 'MATLAB=%s\nPython=%s\nToolboxes=%s\ndReal status=%d\n%s\n', ...
        version, python, strjoin(labels(available), ','), status, output);
    fclose(fid);
end
if status ~= 0 || ~contains(output, 'DREAL_IMPORT_OK')
    error('NLC:DRealUnavailable', ...
        ['dReal Python import failed with %s. Run scripts/install_dreal_ubuntu.sh. ' ...
         'Loader output: %s'], python, strtrim(output));
end
report = struct('matlabVersion',version,'computer',computer,'python',python, ...
    'toolboxes',{labels},'dRealImportOutput',strtrim(output),'dryRun',config.dryRun);
end

function [netV, K, param, source] = loadOrCreateCandidate(root, config)
preferred = {'step08_falsifier_trained_neural_lyapunov.mat', ...
    'step06_trained_neural_lyapunov.mat'};
for i = 1:numel(preferred)
    path = fullfile(root, preferred{i});
    if isfile(path)
        info = whos('-file', path);
        names = string({info.name});
        if any(names == "netV")
            S = load(path, 'netV', 'K', 'KFinal', 'param');
            netV = S.netV;
            if isfield(S,'K'), K = dlarray(single(S.K)); else, K = dlarray(single(S.KFinal)); end
            if isfield(S,'param'), param = S.param; else, [~,~,param] = nlc_create_candidate(config); end
            nlc_extract_parameters(netV); % architecture assertion
            source = path;
            return;
        end
    end
end
[netV, K, param] = nlc_create_candidate(config);
source = 'deterministic new 2-6-1 candidate (no compatible Step 06/08 MAT file found)';
end

function buffer = loadContinuousCounterexamples(root, config)
buffer = zeros(2,0);
path = fullfile(root, 'step09_continuous_falsifier_results.mat');
if ~isfile(path), return; end
S = load(path);
fields = fieldnames(S);
for i = 1:numel(fields)
    value = S.(fields{i});
    if isnumeric(value) && ismatrix(value)
        if size(value,1) == 2, buffer = [buffer double(value)]; end %#ok<AGROW>
        if size(value,2) == 2, buffer = [buffer double(value.')]; end %#ok<AGROW>
    end
end
inside = all(abs(buffer) <= config.stateBound,1);
buffer = buffer(:,inside);
end

function query = runDRealQuery(kind, iteration, weights, K, param, config, python, outDir)
base = sprintf('formal_%02d_%s', iteration, kind);
scriptFile = fullfile(outDir, [base '.py']);
outputFile = fullfile(outDir, [base '.txt']);
writeDRealScript(scriptFile, kind, weights, K, param, config);
command = sprintf('"%s" "%s" 2>&1', python, scriptFile);
[status, output] = system(command);
fid = fopen(outputFile, 'w');
if fid < 0, error('NLC:WriteFailed', 'Cannot write %s.', outputFile); end
fprintf(fid, '%s', output); fclose(fid);
query = parseDRealOutput(kind, status, output, scriptFile, outputFile, ...
    weights, K, param, config);
fprintf('dReal %s iteration %d: %s\n', kind, iteration, query.status);
end

function writeDRealScript(path, kind, w, K, p, c)
K = double(gather(extractdata(K))); K = reshape(K,1,2);
fid = fopen(path, 'w');
if fid < 0, error('NLC:WriteFailed', 'Cannot write dReal query %s.', path); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '#!/usr/bin/env python3\n');
fprintf(fid, '# Auto-generated concrete certificate query. Do not edit.\n');
fprintf(fid, 'from dreal import And, CheckSatisfiability, Variable, sin, tanh\n');
fprintf(fid, 'x1, x2 = Variable("x1"), Variable("x2")\n');
fprintf(fid, 'h = []\n');
for i = 1:6
    fprintf(fid, 'h.append(tanh(%.17g*x1 + %.17g*x2 + %.17g))\n', ...
        w.W1(i,1), w.W1(i,2), w.b1(i));
end
fprintf(fid, 'pre = %.17g', w.b2);
for i = 1:6, fprintf(fid, ' + %.17g*h[%d]', w.W2(i), i-1); end
fprintf(fid, '\nVraw = tanh(pre)\nVcert = Vraw - %.17g\n', w.VRawAtOrigin);
fprintf(fid, 'out_slope = 1 - Vraw*Vraw\n');
fprintf(fid, 'd1 = out_slope*(');
for i=1:6, fprintf(fid, '%+.17g*(1-h[%d]*h[%d])*%.17g', w.W2(i),i-1,i-1,w.W1(i,1)); end
fprintf(fid, ')\nd2 = out_slope*(');
for i=1:6, fprintf(fid, '%+.17g*(1-h[%d]*h[%d])*%.17g', w.W2(i),i-1,i-1,w.W1(i,2)); end
fprintf(fid, ')\n');
fprintf(fid, 'u = %.17g*x1 + %.17g*x2\n', K(1), K(2));
fprintf(fid, 'f2 = (%.17g*sin(x1) - %.17g*x2 + u)/%.17g\n', ...
    p.m*p.g*p.L, p.b, p.m*p.L^2);
fprintf(fid, 'norm2 = x1*x1 + x2*x2\nVdot = d1*x2 + d2*f2\n');
fprintf(fid, 'domain = And(x1 >= %.17g, x1 <= %.17g, x2 >= %.17g, x2 <= %.17g, norm2 >= %.17g)\n', ...
    -c.stateBound,c.stateBound,-c.stateBound,c.stateBound,c.epsilon);
if strcmp(kind,'positive')
    fprintf(fid, 'counterexample = Vcert < %.17g*norm2\n', c.cV);
else
    fprintf(fid, 'counterexample = Vdot > -%.17g*norm2\n', c.cD);
end
fprintf(fid, 'result = CheckSatisfiability(And(domain, counterexample), %.17g)\n', c.delta);
fprintf(fid, 'if result is None:\n    print("DREAL_STATUS=UNSAT")\nelse:\n');
fprintf(fid, '    print("DREAL_STATUS=DELTA_SAT")\n');
fprintf(fid, '    for name, var in (("x1", x1), ("x2", x2)):\n');
fprintf(fid, '        interval = result[var]\n');
fprintf(fid, '        print("DREAL_INTERVAL %%s %%.17g %%.17g" %% (name, interval.lb(), interval.ub()))\n');
end

function query = parseDRealOutput(kind, processStatus, output, scriptFile, outputFile, w, K, p, c)
query = struct('kind',kind,'status','ERROR','processStatus',processStatus, ...
    'scriptFile',scriptFile,'outputFile',outputFile,'rawOutput',output, ...
    'intervals',nan(2,2),'midpoint',nan(2,1),'numericEvaluation',struct());
if processStatus ~= 0, return; end
if contains(output,'DREAL_STATUS=UNSAT')
    query.status = 'UNSAT'; return;
elseif ~contains(output,'DREAL_STATUS=DELTA_SAT')
    return;
end
query.status = 'DELTA_SAT';
for i = 1:2
    token = regexp(output, sprintf('DREAL_INTERVAL x%d ([^ ]+) ([^\\r\\n]+)',i), 'tokens','once');
    if isempty(token), query.status = 'ERROR'; return; end
    query.intervals(i,:) = [str2double(token{1}), str2double(token{2})];
end
query.midpoint = mean(query.intervals,2);
points = [query.midpoint, query.intervals(:,1), query.intervals(:,2)];
query.numericEvaluation = nlc_analytic_evaluate(w, K, points, p, c);
end

function buffer = augmentBuffer(buffer, points, config)
jittered = repelem(points, 1, config.jitterPerCounterexample) + ...
    config.jitterStd*randn(2, size(points,2)*config.jitterPerCounterexample);
jittered = max(-config.stateBound, min(config.stateBound, jittered));
buffer = [buffer, points, jittered];
if size(buffer,2) > config.maxBufferSize
    buffer = buffer(:,end-config.maxBufferSize+1:end);
end
end

function [netV, K, report] = retrainCandidate(netV, K, param, config, buffer)
avgNet=[]; avgSqNet=[]; avgK=[]; avgSqK=[];
losses = zeros(config.retrainIterations,1);
for iteration = 1:config.retrainIterations
    X = -config.stateBound + 2*config.stateBound*rand(2,config.batchSize,'single');
    count = round(config.counterexampleFraction*config.batchSize);
    if ~isempty(buffer) && count > 0
        % randi samples with replacement, so a small buffer is always valid.
        indices = randi(size(buffer,2),1,count);
        X(:,1:count) = single(buffer(:,indices));
    end
    dlX = dlarray(X,'CB');
    [loss,gradNet,gradK] = dlfeval(@trainingLoss,netV,K,dlX,param,config);
    [netV,avgNet,avgSqNet] = adamupdate(netV,gradNet,avgNet,avgSqNet, ...
        iteration,config.learningRateNet);
    if config.updateController
        [K,avgK,avgSqK] = adamupdate(K,gradK,avgK,avgSqK,iteration,config.learningRateK);
    end
    losses(iteration) = double(gather(extractdata(loss)));
end
report = struct('iterations',config.retrainIterations,'lossHistory',losses, ...
    'initialLoss',losses(1),'finalLoss',losses(end),'updateController',config.updateController);
end

function [loss,gradNet,gradK] = trainingLoss(netV,K,X,param,c)
VRaw = forward(netV,X);
X0 = dlarray(zeros(size(X),'like',extractdata(X)),'CB');
VCert = VRaw-forward(netV,X0);
gradV = dlgradient(sum(VCert,'all'),X,EnableHigherDerivatives=true);
Xr=stripdims(X); Kr=stripdims(K); u=Kr*Xr;
f=[Xr(2,:);(param.m*param.g*param.L*sin(Xr(1,:))-param.b*Xr(2,:)+u)/(param.m*param.L^2)];
Vdot=sum(stripdims(gradV).*f,1); normSq=sum(Xr.^2,1);
loss=mean(max(c.cV*normSq-stripdims(VCert),0),'all') + ...
    mean(max(Vdot+c.cD*normSq,0),'all');
[gradNet,gradK]=dlgradient(loss,netV.Learnables,K);
end

function status = finalStatus(history, certified)
if certified, status='UNSAT_BOTH'; return; end
if isempty(history), status='NOT_RUN'; return; end
status=sprintf('positive=%s,decrease=%s',history(end).positive.status,history(end).decrease.status);
end
