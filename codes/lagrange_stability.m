Om = @(x,y) 0.5*(x^2+y^2) + (1-mu)/sqrt((x+mu)^2+y^2) ...
                               + mu/sqrt((x-1+mu)^2+y^2);
h = 1e-4;
P = [L1 0; L2 0; L3 0; 0.5-mu sqrt(3)/2];
for i = 1:4
    x = P(i,1);  y = P(i,2);
    Oxx = (Om(x+h,y) - 2*Om(x,y) + Om(x-h,y)) / h^2;
    Oyy = (Om(x,y+h) - 2*Om(x,y) + Om(x,y-h)) / h^2;
    Oxy = (Om(x+h,y+h) - Om(x+h,y-h) ...
         - Om(x-h,y+h) + Om(x-h,y-h)) / (4*h^2);
    b = 4 - Oxx - Oyy;   c = Oxx*Oyy - Oxy^2;
    s = roots([1 b c]);
    lambda = sqrt(s)
end
