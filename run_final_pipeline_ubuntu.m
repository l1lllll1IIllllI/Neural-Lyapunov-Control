function run_final_pipeline_ubuntu
%RUN_FINAL_PIPELINE_UBUNTU One-command Ubuntu Neural Lyapunov pipeline.
projectRoot=fileparts(mfilename('fullpath'));
addpath(projectRoot);
% With no explicit argument the NLC_DRY_RUN environment variable is honored.
config=neural_lyapunov_config();
logDir=fullfile(projectRoot,'results');
if ~exist(logDir,'dir'),mkdir(logDir);end
logPath=fullfile(logDir,'final_pipeline.log');
diary(logPath); cleanup=onCleanup(@()diary('off')); %#ok<NASGU>
fprintf('Pipeline started %s; dryRun=%d\n',char(datetime('now')),config.dryRun);
try
    result=step10_dreal_final_verification_ubuntu(config);
    [denseGridReport,trajectoryReport]=nlc_final_diagnostics( ...
        result.netV,result.KFinal,result.param,result.config,projectRoot);
    certified=result.certified;
    save(result.outputFile,'denseGridReport','trajectoryReport','certified','-append');
    fprintf('Trajectories converged: %d/%d\n',nnz([trajectoryReport.converged]),numel(trajectoryReport));
    fprintf('FINAL certified=%d, dReal=%s, output=%s\n', ...
        result.certified,result.dRealStatus,result.outputFile);
catch exception
    partialFile=fullfile(logDir,'pipeline_failure.mat');
    save(partialFile,'config','exception');
    fprintf(2,'PIPELINE_FAILED [%s]: %s\nPartial state: %s\n', ...
        exception.identifier,exception.message,partialFile);
    rethrow(exception);
end
end
