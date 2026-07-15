function [netV, K, param] = nlc_create_candidate(config)
%NLC_CREATE_CANDIDATE Create the required 2-6-1 tanh network and LQR gain.
arguments
    config (1,1) struct
end
param.g = 9.81;
param.m = 0.15;
param.L = 0.5;
param.b = 0.1;
param.Q = diag([10 1]);
param.R = 1;

% Linearization at the upright equilibrium. MATLAB lqr returns u=-Klqr*x;
% this project stores u=K*x, hence K0=-Klqr.
A = [0 1; param.g/param.L, -param.b/(param.m*param.L^2)];
B = [0; 1/(param.m*param.L^2)];
if license('test', 'Control_Toolbox')
    Klqr = lqr(A, B, param.Q, param.R);
    K = -Klqr;
else
    error('NLC:MissingControlToolbox', ...
        'Control System Toolbox is required to compute the LQR initialization.');
end

rng(config.randomSeed, 'twister');
layers = [
    featureInputLayer(2, Normalization='none', Name='state')
    fullyConnectedLayer(6, Name='fc1')
    tanhLayer(Name='tanh_hidden')
    fullyConnectedLayer(1, Name='fc2')
    tanhLayer(Name='tanh_output')];
netV = dlnetwork(layers);
K = dlarray(single(reshape(K, 1, 2)));
end
