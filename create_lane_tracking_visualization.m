function create_lane_tracking_visualization
%CREATE_LANE_TRACKING_VISUALIZATION Plot/video for corrected circle tracking.
root=fileparts(mfilename('fullpath'));
outDir=fullfile(root,'results','path_following');
if ~exist(outDir,'dir'), mkdir(outDir); end
c=path_following_paper_config;

% x=[path arc length s; lateral error de; heading error thetae].
x0=[0;0.55;-0.35];
tspan=linspace(0,4,401);
[t,z]=ode45(@(~,z)dynamics(z,c),tspan,x0, ...
    odeset('RelTol',1e-9,'AbsTol',1e-11));
[px,py,heading,steering]=globalPose(z,c);

plotFile=fullfile(outDir,'lane_tracking_plot.png');
f=figure('Visible','off','Position',[100 100 1200 520]);
cleanup=onCleanup(@()close(f)); %#ok<NASGU>
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile; hold on; axis equal; grid on;
a=linspace(0,2*pi,500); laneHalfWidth=0.12;
plot((1-laneHalfWidth)*cos(a),(1-laneHalfWidth)*sin(a),'k--','LineWidth',1);
plot(cos(a),sin(a),'b-','LineWidth',1.8);
plot((1+laneHalfWidth)*cos(a),(1+laneHalfWidth)*sin(a),'k--','LineWidth',1);
plot(px,py,'r-','LineWidth',2);
plot(px(1),py(1),'ro','MarkerFaceColor','r');
plot(px(end),py(end),'gs','MarkerFaceColor','g');
xlabel('X'); ylabel('Y'); title('Corrected unit-circle lane tracking');
legend('lane boundary','reference path','lane boundary','vehicle path', ...
    'start','finish','Location','bestoutside');
nexttile; hold on; grid on;
plot(t,z(:,2),'LineWidth',1.8);
plot(t,z(:,3),'LineWidth',1.8);
plot(t,steering,'LineWidth',1.4);
yline(0,'k:'); xlabel('Time (s)');
legend('lateral error d_e (m)','heading error \theta_e (rad)', ...
    'steering \delta (rad)','Location','best');
title(sprintf('Final errors: d_e=%.2e, theta_e=%.2e',z(end,2),z(end,3)));
exportgraphics(f,plotFile,'Resolution',180);

videoFile=fullfile(outDir,'lane_tracking_animation.avi');
writer=VideoWriter(videoFile,'Motion JPEG AVI'); writer.FrameRate=30; writer.Quality=95;
open(writer); writerCleanup=onCleanup(@()close(writer)); %#ok<NASGU>
vf=figure('Visible','off','Position',[100 100 720 720]);
videoFigureCleanup=onCleanup(@()close(vf)); %#ok<NASGU>
frameIndices=round(linspace(1,numel(t),121));
for k=frameIndices
    clf(vf); hold on; axis equal; grid on;
    plot((1-laneHalfWidth)*cos(a),(1-laneHalfWidth)*sin(a),'k--');
    plot(cos(a),sin(a),'b-','LineWidth',1.6);
    plot((1+laneHalfWidth)*cos(a),(1+laneHalfWidth)*sin(a),'k--');
    plot(px(1:k),py(1:k),'r-','LineWidth',2);
    drawVehicle(px(k),py(k),heading(k));
    xlim([-1.75 1.75]); ylim([-1.75 1.75]);
    xlabel('X'); ylabel('Y');
    title(sprintf('Lane tracking  t=%.2f s   d_e=%+.3f m   theta_e=%+.3f rad', ...
        t(k),z(k,2),z(k,3)));
    drawnow; writeVideo(writer,getframe(vf));
end
fprintf('Saved %s\nSaved %s\nFinal error norm %.6g\n', ...
    plotFile,videoFile,norm(z(end,2:3)));
end

function dz=dynamics(z,c)
de=z(2); thetae=z(3);
feedback=c.K*[de;thetae];
deltaFF=atan(c.wheelbase*c.curvature);
delta=deltaFF+feedback;
sdot=c.speed*cos(thetae)/(1-de*c.curvature);
dedot=c.speed*sin(thetae);
thetaDot=c.speed*tan(delta)/c.wheelbase-c.curvature*sdot;
dz=[sdot;dedot;thetaDot];
end

function [x,y,heading,delta]=globalPose(z,c)
s=z(:,1); de=z(:,2); thetae=z(:,3);
radius=1/c.curvature;
x=(radius-de).*cos(c.curvature*s);
y=(radius-de).*sin(c.curvature*s);
pathHeading=c.curvature*s+pi/2;
heading=pathHeading+thetae;
delta=atan(c.wheelbase*c.curvature)+c.K*z(:,2:3).';
delta=delta(:);
end

function drawVehicle(x,y,heading)
L=0.22; W=0.11;
corners=[ L/2  W/2; L/2 -W/2; -L/2 -W/2; -L/2 W/2].';
R=[cos(heading) -sin(heading);sin(heading) cos(heading)];
p=R*corners+[x;y];
patch(p(1,:),p(2,:),[0.95 0.25 0.15],'EdgeColor','k','LineWidth',1.2);
quiver(x,y,0.18*cos(heading),0.18*sin(heading),0,'Color','k','LineWidth',1.4);
end
