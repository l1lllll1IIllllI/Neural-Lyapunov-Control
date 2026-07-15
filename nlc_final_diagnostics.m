function [dense, trajectories] = nlc_final_diagnostics(netV, K, param, config, projectRoot)
%NLC_FINAL_DIAGNOSTICS Dense-grid and simulation diagnostics (not a proof).
arguments
    netV (1,1) dlnetwork
    K
    param (1,1) struct
    config (1,1) struct
    projectRoot (1,:) char
end
resultsDir = fullfile(projectRoot,'results');
plotsDir = fullfile(resultsDir,'plots');
if ~exist(plotsDir,'dir'), mkdir(plotsDir); end
weights = nlc_extract_parameters(netV);

axisValues = linspace(-config.stateBound,config.stateBound,config.gridSize);
[Theta,Omega] = meshgrid(axisValues,axisValues);
X = [Theta(:).';Omega(:).'];
evaluation = nlc_analytic_evaluate(weights,K,X,param,config);
outside = evaluation.normSq >= config.epsilon;
dense.gridSize = config.gridSize;
dense.numChecked = nnz(outside);
dense.minimumVCert = min(evaluation.VCert(outside));
dense.maximumVdot = max(evaluation.Vdot(outside));
[dense.worstPositiveScore,ip] = max(evaluation.positiveScore(outside));
[dense.worstDecreaseScore,id] = max(evaluation.decreaseScore(outside));
outsideIndices = find(outside);
dense.worstPositivePoint = X(:,outsideIndices(ip));
dense.worstDecreasePoint = X(:,outsideIndices(id));
dense.positiveViolationRatio = mean(evaluation.positiveScore(outside)>0);
dense.decreaseViolationRatio = mean(evaluation.decreaseScore(outside)>0);
dense.note = 'Dense-grid diagnostic only; it does not replace dReal UNSAT.';

shape = size(Theta);
saveSurface(Theta,Omega,reshape(evaluation.VCert,shape), ...
    'V_{cert}','V_{cert}(\theta,\omega)',fullfile(resultsDir,'final_V_surface.png'));
saveContour(Theta,Omega,reshape(evaluation.VCert,shape), ...
    'V_{cert}(\theta,\omega)',fullfile(resultsDir,'final_V_contour.png'));
saveSurface(Theta,Omega,reshape(evaluation.Vdot,shape), ...
    'Vdot','Vdot(theta, omega)',fullfile(resultsDir,'final_Vdot_surface.png'));
saveHeatmap(Theta,Omega,reshape(evaluation.positiveScore,shape), ...
    'c_V||x||^2-V_{cert}',fullfile(resultsDir,'final_positive_score.png'));
saveHeatmap(Theta,Omega,reshape(evaluation.decreaseScore,shape), ...
    'Vdot + c_D ||x||^2',fullfile(resultsDir,'final_decrease_score.png'));
violationMap = reshape((evaluation.positiveScore>0)+2*(evaluation.decreaseScore>0),shape);
saveHeatmap(Theta,Omega,violationMap,'Violation map: 1=positive, 2=decrease, 3=both', ...
    fullfile(resultsDir,'final_violation_map.png'));

initialConditions = [0.2 0.0;0.8 0.0;1.2 0.0;1.5 0.5;-1.0 -0.5;-1.5 0.8].';
if isa(K,'dlarray'), Knum=double(gather(extractdata(K))); else, Knum=double(K); end
Knum=reshape(Knum,1,2);
trajectories = repmat(struct(),1,size(initialConditions,2));
for i=1:size(initialConditions,2)
    x0=initialConditions(:,i);
    options=odeset('RelTol',1e-8,'AbsTol',1e-10);
    [t,x]=ode45(@(t,x) rhs(x,Knum,param),[0 config.trajectoryFinalTime],x0,options); %#ok<ASGLU>
    ev=nlc_analytic_evaluate(weights,Knum,x.',param,config);
    trajectories(i).initialState=x0;
    trajectories(i).t=t;
    trajectories(i).x=x;
    trajectories(i).u=ev.u.';
    trajectories(i).VCert=ev.VCert.';
    trajectories(i).Vdot=ev.Vdot.';
    trajectories(i).finalNorm=norm(x(end,:));
    trajectories(i).converged=trajectories(i).finalNorm <= config.convergenceTolerance;
    trajectories(i).note='Simulation convergence is not formal verification.';
    saveTrajectoryPlot(trajectories(i),fullfile(plotsDir,sprintf('trajectory_%02d.png',i)));
end
save(fullfile(resultsDir,'final_diagnostics.mat'),'dense','trajectories');
fprintf(['Dense grid: min Vcert %.3e, max Vdot %.3e, worst scores [%.3e %.3e], ' ...
    'ratios [%.3g %.3g]\n'],dense.minimumVCert,dense.maximumVdot, ...
    dense.worstPositiveScore,dense.worstDecreaseScore, ...
    dense.positiveViolationRatio,dense.decreaseViolationRatio);
end

function dx=rhs(x,K,p)
u=K*x(:);
dx=[x(2);(p.m*p.g*p.L*sin(x(1))-p.b*x(2)+u)/(p.m*p.L^2)];
end

function saveSurface(X,Y,Z,zlabelText,titleText,path)
f=figure('Visible','off'); cleanup=onCleanup(@()close(f)); %#ok<NASGU>
surf(X,Y,Z,'EdgeColor','none'); xlabel('\theta');ylabel('\theta dot');zlabel(zlabelText);
title(titleText);colorbar;grid on;exportgraphics(f,path,'Resolution',180);
end
function saveContour(X,Y,Z,titleText,path)
f=figure('Visible','off'); cleanup=onCleanup(@()close(f)); %#ok<NASGU>
contourf(X,Y,Z,40,'LineColor','none');xlabel('\theta');ylabel('\theta dot');
title(titleText);colorbar;grid on;exportgraphics(f,path,'Resolution',180);
end
function saveHeatmap(X,Y,Z,titleText,path)
f=figure('Visible','off'); cleanup=onCleanup(@()close(f)); %#ok<NASGU>
imagesc(X(1,:),Y(:,1),Z);axis xy;xlabel('\theta');ylabel('\theta dot');
title(titleText);colorbar;exportgraphics(f,path,'Resolution',180);
end
function saveTrajectoryPlot(r,path)
f=figure('Visible','off','Position',[100 100 1000 650]);cleanup=onCleanup(@()close(f)); %#ok<NASGU>
tiledlayout(2,3,'TileSpacing','compact');
nexttile;plot(r.t,r.x(:,1));grid on;title('\theta(t)');
nexttile;plot(r.t,r.x(:,2));grid on;title('\theta dot(t)');
nexttile;plot(r.t,r.u);grid on;title('u(t)');
nexttile;plot(r.t,r.VCert);grid on;title('V_{cert}(t)');
nexttile;plot(r.t,r.Vdot);grid on;title('Vdot(t)');
nexttile;plot(r.x(:,1),r.x(:,2));grid on;title('phase');xlabel('\theta');ylabel('\theta dot');
exportgraphics(f,path,'Resolution',160);
end
