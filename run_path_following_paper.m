function run_path_following_paper
%RUN_PATH_FOLLOWING_PAPER Reproduce and audit the paper path-following case.
root=fileparts(mfilename('fullpath'));
c=path_following_paper_config;
outDir=fullfile(root,'results','path_following');
if ~exist(outDir,'dir'), mkdir(outDir); end

paperFormal=verify_path_following_paper_dreal(c,false,root);
legacyFormal=verify_path_following_paper_dreal(c,true,root);
paperGrid=gridReport(c,false);
legacyGrid=gridReport(c,true);
paperTrajectories=simulateAll(c,false);
legacyTrajectories=simulateAll(c,true);
candidateAtOrigin=path_following_paper_evaluate(zeros(2,1),c,false);
legacyAtOrigin=path_following_paper_evaluate(zeros(2,1),c,true);
originTolerance=1e-12;
paperFormal.originIsEquilibrium=norm([candidateAtOrigin.f1;candidateAtOrigin.f2])<=originTolerance;
legacyFormal.originIsEquilibrium=norm([legacyAtOrigin.f1;legacyAtOrigin.f2])<=originTolerance;
paperFormal.VAtOriginIsZero=abs(candidateAtOrigin.V)<=originTolerance;
legacyFormal.VAtOriginIsZero=abs(legacyAtOrigin.V)<=originTolerance;
paperFormal.stabilityCertified=paperFormal.queryPairUnsat && ...
    paperFormal.originIsEquilibrium && paperFormal.VAtOriginIsZero;
legacyFormal.stabilityCertified=legacyFormal.queryPairUnsat && ...
    legacyFormal.originIsEquilibrium && legacyFormal.VAtOriginIsZero;
sourceNote=['Primary mode uses Appendix equation (4). Legacy mode reproduces the ' ...
    'official notebook, whose curvature term omits the speed multiplier.'];
save(fullfile(outDir,'path_following_paper_audit.mat'),'c','paperFormal', ...
    'legacyFormal','paperGrid','legacyGrid','paperTrajectories', ...
    'legacyTrajectories','candidateAtOrigin','legacyAtOrigin','sourceNote');
fprintf('V(0)=%.9g\n',candidateAtOrigin.V);
fprintf('f_paper(0)=[%.9g %.9g], f_legacy(0)=[%.9g %.9g]\n', ...
    candidateAtOrigin.f1,candidateAtOrigin.f2,legacyAtOrigin.f1,legacyAtOrigin.f2);
fprintf('query-pair UNSAT: paper=%d, legacy=%d\n', ...
    paperFormal.queryPairUnsat,legacyFormal.queryPairUnsat);
fprintf('stability certified: paper=%d, legacy=%d\n', ...
    paperFormal.stabilityCertified,legacyFormal.stabilityCertified);
end

function r=gridReport(c,legacy)
a=linspace(-c.ballUpper,c.ballUpper,c.gridSize);
[D,T]=meshgrid(a,a); X=[D(:).';T(:).']; y=path_following_paper_evaluate(X,c,legacy);
inside=y.normSq>=c.ballLower^2 & y.normSq<=c.ballUpper^2;
r=struct('minimumV',min(y.V(inside)),'maximumVdot',max(y.Vdot(inside)), ...
    'positiveViolationRatio',mean(y.positiveViolation(inside)), ...
    'decreaseViolationRatio',mean(y.decreaseViolation(inside)), ...
    'numChecked',nnz(inside),'note','Finite-grid diagnostic; not a proof.');
end

function trajectories=simulateAll(c,legacy)
template=struct('x0',[],'t',[],'x',[],'finalNorm',NaN,'stayedInside',false);
trajectories=repmat(template,1,size(c.initialConditions,2));
for i=1:size(c.initialConditions,2)
    x0=c.initialConditions(:,i);
    [t,x]=ode45(@(~,x)rhs(x,c,legacy),[0 c.simulationTime],x0, ...
        odeset('RelTol',1e-9,'AbsTol',1e-11));
    trajectories(i)=struct('x0',x0,'t',t,'x',x,'finalNorm',norm(x(end,:)), ...
        'stayedInside',all(vecnorm(x,2,2)<=c.ballUpper+1e-9));
end
end

function dx=rhs(x,c,legacy)
y=path_following_paper_evaluate(double(x(:)),c,legacy);
dx=[y.f1;y.f2];
end
