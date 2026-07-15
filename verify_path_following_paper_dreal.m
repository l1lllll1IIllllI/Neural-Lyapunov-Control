function report = verify_path_following_paper_dreal(c,legacyOfficialCode,projectRoot)
%VERIFY_PATH_FOLLOWING_PAPER_DREAL Check the rounded Appendix candidate.
arguments
    c (1,1) struct
    legacyOfficialCode (1,1) logical
    projectRoot (1,:) char = fileparts(mfilename('fullpath'))
end
mode='paper_dynamics';
if legacyOfficialCode, mode='legacy_official_code'; end
outDir=fullfile(projectRoot,'results','path_following','dreal');
if ~exist(outDir,'dir'), mkdir(outDir); end
python=fullfile(projectRoot,'.venv-dreal','bin','python');
if ~isfile(python), error('NLC:DRealUnavailable','Missing %s.',python); end

kinds={'positive','decrease'};
report=struct('mode',mode,'candidateSource','Appendix B rounded coefficients');
for i=1:numel(kinds)
    kind=kinds{i};
    scriptFile=fullfile(outDir,sprintf('%s_%s.py',mode,kind));
    outputFile=fullfile(outDir,sprintf('%s_%s.txt',mode,kind));
    writeQuery(scriptFile,kind,c,legacyOfficialCode);
    [processStatus,raw]=system(sprintf('"%s" "%s" 2>&1',python,scriptFile));
    fid=fopen(outputFile,'w'); fprintf(fid,'%s',raw); fclose(fid);
    status='ERROR';
    if processStatus==0 && contains(raw,'DREAL_STATUS=UNSAT'), status='UNSAT'; end
    if processStatus==0 && contains(raw,'DREAL_STATUS=DELTA_SAT'), status='DELTA_SAT'; end
    report.(kind)=struct('status',status,'processStatus',processStatus, ...
        'scriptFile',scriptFile,'outputFile',outputFile,'rawOutput',raw);
    fprintf('%s %s: %s\n',mode,kind,status);
end
report.queryPairUnsat=strcmp(report.positive.status,'UNSAT') && ...
    strcmp(report.decrease.status,'UNSAT');
end

function writeQuery(path,kind,c,legacy)
fid=fopen(path,'w');
if fid<0, error('NLC:WriteFailed','Cannot write %s.',path); end
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'from dreal import And, CheckSatisfiability, Variable, sin, cos, tan, tanh\n');
fprintf(fid,'de, th = Variable("de"), Variable("thetae")\n');
fprintf(fid,'h=[]\n');
for i=1:6
    fprintf(fid,'h.append(tanh(%.17g*de + %.17g*th + %.17g))\n', ...
        c.W1(i,1),c.W1(i,2),c.b1(i));
end
fprintf(fid,'pre=%.17g',c.b2);
for i=1:6, fprintf(fid,' %+.17g*h[%d]',c.W2(i),i-1); end
fprintf(fid,'\nV=tanh(pre)\ns=1-V*V\n');
fprintf(fid,'d_de=s*(');
for i=1:6, fprintf(fid,'%+.17g*(1-h[%d]*h[%d])*%.17g',c.W2(i),i-1,i-1,c.W1(i,1)); end
fprintf(fid,')\nd_th=s*(');
for i=1:6, fprintf(fid,'%+.17g*(1-h[%d]*h[%d])*%.17g',c.W2(i),i-1,i-1,c.W1(i,2)); end
fprintf(fid,')\n');
fprintf(fid,'u=%.17g*de %+.17g*th\n',c.K(1),c.K(2));
fprintf(fid,'f1=%.17g*sin(th)\n',c.speed);
if legacy
    fprintf(fid,'f2=%.17g*tan(u)/%.17g-cos(th)/(1-de)\n',c.speed,c.wheelbase);
else
    fprintf(fid,'f2=%.17g*tan(u)/%.17g-%.17g*cos(th)/(1-%.17g*de)\n', ...
        c.speed,c.wheelbase,c.speed*c.curvature,c.curvature);
end
fprintf(fid,'Vdot=d_de*f1+d_th*f2\nr2=de*de+th*th\n');
fprintf(fid,'domain=And(r2>=%.17g,r2<=%.17g)\n',c.ballLower^2,c.ballUpper^2);
if strcmp(kind,'positive')
    fprintf(fid,'bad=V<0\n');
else
    fprintf(fid,'bad=Vdot>%.17g\n',c.lieUpperBound);
end
fprintf(fid,'result=CheckSatisfiability(And(domain,bad),%.17g)\n',c.delta);
fprintf(fid,'print("DREAL_STATUS=UNSAT" if result is None else "DREAL_STATUS=DELTA_SAT")\n');
fprintf(fid,'if result is not None:\n print(result)\n');
end
