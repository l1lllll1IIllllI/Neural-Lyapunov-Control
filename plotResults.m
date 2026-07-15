function plotResults(net, K, params, domain, results, resultsDir)
%PLOTRESULTS Generate loss, V, Vdot, and closed-loop trajectory plots.

if nargin < 6 || isempty(resultsDir)
    resultsDir = pwd;
end
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

Knum = double(gather(extractdata(K)));

figLoss = figure('Name', 'Training Loss');
semilogy(results.lossHistory, 'LineWidth', 1.5);
grid on;
xlabel('Iteration');
ylabel('Loss');
title(sprintf('Lyapunov Risk Loss, final K = [%.3f %.3f]', Knum(1), Knum(2)));
saveFigure(figLoss, resultsDir, 'loss_curve');

gridSize = 101;
theta = single(linspace(domain.theta(1), domain.theta(2), gridSize));
omega = single(linspace(domain.omega(1), domain.omega(2), gridSize));
[Theta, Omega] = meshgrid(theta, omega);
X = [Theta(:)'; Omega(:)'];

[V, Vdot] = evaluateGrid(net, K, X, params);
Vgrid = reshape(V, gridSize, gridSize);
VdotGrid = reshape(Vdot, gridSize, gridSize);

figV = figure('Name', 'Lyapunov Function V');
surf(double(Theta), double(Omega), double(Vgrid), 'EdgeColor', 'none');
view(45, 30);
colorbar;
grid on;
xlabel('\theta');
ylabel('\omega');
zlabel('V(\theta,\omega)');
title('Neural Lyapunov Candidate');
saveFigure(figV, resultsDir, 'V_surface');

figVdot = figure('Name', 'Vdot Contour');
contourf(double(Theta), double(Omega), double(VdotGrid), 40, 'LineColor', 'none');
hold on;
contour(double(Theta), double(Omega), double(VdotGrid), [0 0], 'k', 'LineWidth', 2);
colorbar;
grid on;
xlabel('\theta');
ylabel('\omega');
title('Vdot(\theta,\omega), black contour is zero');
saveFigure(figVdot, resultsDir, 'Vdot_contour');

initialConditions = [
    -1.5, -2.0
    -1.0,  2.0
     1.0, -2.0
     1.5,  2.0
     0.8,  0.0
    -0.8,  0.0]';

figTrajectories = figure('Name', 'Closed-loop Trajectories');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
hold on;
for i = 1:size(initialConditions, 2)
    sim = simulateClosedLoop(K, initialConditions(:, i), params, [0 8]);
    plot(sim.x(:, 1), sim.x(:, 2), 'LineWidth', 1.4);
    plot(sim.x(1, 1), sim.x(1, 2), 'o', 'MarkerSize', 4);
end
plot(0, 0, 'kx', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('\theta');
ylabel('\omega');
title('Phase Portrait');

nexttile;
hold on;
for i = 1:size(initialConditions, 2)
    sim = simulateClosedLoop(K, initialConditions(:, i), params, [0 8]);
    plot(sim.t, sim.x(:, 1), 'LineWidth', 1.3);
end
grid on;
xlabel('Time (s)');
ylabel('\theta(t)');
title('Angle Trajectories');
saveFigure(figTrajectories, resultsDir, 'closed_loop_trajectories');
end

function saveFigure(figHandle, resultsDir, baseName)
drawnow;
saveas(figHandle, fullfile(resultsDir, [baseName '.png']));
savefig(figHandle, fullfile(resultsDir, [baseName '.fig']));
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
