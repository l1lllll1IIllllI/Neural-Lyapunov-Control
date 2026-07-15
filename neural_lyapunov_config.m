function config = neural_lyapunov_config(dryRun)
%NEURAL_LYAPUNOV_CONFIG Reproducible configuration for the Ubuntu pipeline.
if nargin < 1
    dryRun = strcmpi(getenv('NLC_DRY_RUN'), '1');
end
validateattributes(dryRun, {'logical','numeric'}, {'scalar'});

config.randomSeed = 0;
config.stateBound = 2.0;
config.smallBallRadius = 0.05;
config.epsilon = config.smallBallRadius^2;
config.cV = 1e-3;
config.cD = 1e-3;
config.delta = 1e-4;
config.gridSize = 401;
config.equivalenceSamples = 100;
config.maxFormalIterations = 5;
config.retrainIterations = 1200;
config.batchSize = 2048;
config.counterexampleFraction = 0.60;
config.learningRateNet = 2e-4;
config.learningRateK = 1e-5;
config.jitterPerCounterexample = 200;
config.jitterStd = 0.01;
config.maxBufferSize = 8000;
config.updateController = false;
config.dryRun = logical(dryRun);
config.trajectoryFinalTime = 10;
config.convergenceTolerance = 5e-2;
config.certificateDefinition = ...
    'V_cert(x)=V_raw(x)-V_raw(0); margins V_cert>=cV||x||^2 and Vdot<=-cD||x||^2';

if config.dryRun
    config.maxFormalIterations = 1;
    config.retrainIterations = 5;
    config.batchSize = 256;
    config.gridSize = 101;
    config.jitterPerCounterexample = 10;
end
end
