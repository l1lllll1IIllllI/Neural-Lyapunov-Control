function y = path_following_paper_evaluate(X,c,legacyOfficialCode)
%PATH_FOLLOWING_PAPER_EVALUATE Evaluate published candidate and dynamics.
arguments
    X (2,:) double
    c (1,1) struct
    legacyOfficialCode (1,1) logical = false
end
de=X(1,:); thetae=X(2,:);
h=tanh(c.W1*X+c.b1);
pre=c.W2*h+c.b2;
y.V=tanh(pre);
outSlope=1-y.V.^2;
hiddenSlope=1-h.^2;
y.gradV=outSlope.*(c.W1.'*(c.W2.'.*hiddenSlope));
y.u=c.K*X;
y.f1=c.speed*sin(thetae);
if legacyOfficialCode
    curvatureTerm=cos(thetae)./(1-de);
else
    curvatureTerm=c.speed*c.curvature*cos(thetae)./(1-de*c.curvature);
end
y.f2=c.speed*tan(y.u)/c.wheelbase-curvatureTerm;
y.Vdot=y.gradV(1,:).*y.f1+y.gradV(2,:).*y.f2;
y.normSq=sum(X.^2,1);
y.positiveViolation=y.V < 0;
y.decreaseViolation=y.Vdot > c.lieUpperBound;
end
