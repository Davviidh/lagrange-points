mu = 3.003e-6;
f = @(x) x - (1-mu)*(x+mu)./abs(x+mu).^3 ...
          - mu*(x-1+mu)./abs(x-1+mu).^3;

e  = 1e-9;
L1 = fzero(f, [0.5, 1-mu-e]);
L2 = fzero(f, [1-mu+e, 1.5]);
L3 = fzero(f, [-1.5, -mu-e]);
