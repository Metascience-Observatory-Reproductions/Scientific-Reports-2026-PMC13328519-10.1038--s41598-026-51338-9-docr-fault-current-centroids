% Regenerate the 112 plotted values of Figure 4(b) with MATLAB's default Mersenne Twister stream
% seeded with 77 (rng(77); rand), and compare them with the values read from the article PDF.
% Runs in MATLAB and GNU Octave: MATLAB's rng(77) stream is NumPy's RandomState(77); Octave loads
% that state from mt19937_seed77_state.txt (624 words, then 1).
%
%   rng(77);
%   SG1 = 0.75 + 0.15 * rand(1, 28);     % draws   1-28
%   SG2 = 0.55 + 0.12 * rand(1, 28);     % draws  29-56
%   SG3 = 0.32 + 0.10 * rand(1, 28);     % draws  57-84
%   SG4 = 0.18 + 0.08 * rand(1, 28);     % draws  85-112
%
% Plotted points have no printed digits (PDF coordinates are stored to 0.001 pt = 1e-5 p.u.), so the
% tolerance is 2e-5 p.u. instead of a printed rounding step.

tol = 2e-5;
if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed77_state.txt'));
else
  rng(77);
end
u = rand(112, 1);
lo = [0.75 0.55 0.32 0.18];
width = [0.15 0.12 0.10 0.08];
names = {'SG1', 'SG2', 'SG3', 'SG4'};

fid = fopen('Scientific-Reports-2026-PMC13328519-10.1038--s41598-026-51338-9-docr-fault-current-centroids.csv');
fgetl(fid);                                   % header
ok = 0; n = 0; worst = 0;
line = fgetl(fid);
while ischar(line)
  p = strsplit(line, ',');
  s = find(strcmp(p{1}, names));
  k = str2double(p{2});
  pub = str2double(p{5});
  gen = lo(s) + width(s) * u((s - 1) * 28 + k);
  worst = max(worst, abs(pub - gen));
  ok = ok + (abs(pub - gen) <= tol);
  n = n + 1;
  line = fgetl(fid);
end
fclose(fid);
fprintf('largest |published - generated| = %.2e p.u.\n', worst);
fprintf('%d of %d plotted values of Figure 4(b) within %g p.u. of rng(77) rand draws in MATLAB/Octave\n', ok, n, tol);
if ok ~= n
  exit(1);
end
