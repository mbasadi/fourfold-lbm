// D2Q9 Shan-Chen, TRT, Guo source, periodic N x N box: relaxation of a disturbed flat slab, as in the test of Guo, Zheng and Shi (2011).
// The density of the slab is multiplied by 1 + 0.01 r, r uniform in (-1/2, 1/2) at every node.
// usage: flat_relax N a b tau_plus Lambda G rho_l rho_v steps   (normal (a, b); prints t, max |u|, its steady and its alternating part, plateau densities;
// environment: SEED, NOISE = amplitude of the disturbance, 0.01)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static const int cx[9] = {0, 1, 0, 1, -1, -1, 0, -1, 1}, cy[9] = {0, 0, 1, 1, 1, 0, -1, -1, -1};
int main(int c, char **v) {
  int N = atoi(v[1]), a = atoi(v[2]), b = atoi(v[3]); double tp = atof(v[4]), La = atof(v[5]), G = atof(v[6]), rl = atof(v[7]), rv = atof(v[8]); long T = atol(v[9]);
  double op = 1 / tp, om = 1 / (.5 + La / (tp - .5)), w[9]; for (int i = 0; i < 9; i++) { int q = cx[i] * cx[i] + cy[i] * cy[i]; w[i] = q == 0 ? 4. / 9 : q == 1 ? 1. / 9 : 1. / 36; }
  double *f = malloc(72L * N * N), *g = malloc(72L * N * N), *r = malloc(8L * N * N), *p = malloc(8L * N * N); double h = sqrt(a * a + b * b), *U = calloc(4L * N * N, 8); srand(getenv("SEED") ? atoi(getenv("SEED")) : 1); double noise = getenv("NOISE") ? atof(getenv("NOISE")) : .01;
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { double n = ((a * x + b * y) % N + N) % N, d = (fabs(n - N / 2.) - N / 4.) / h, ro = .5 * (rl + rv) - .5 * (rl - rv) * tanh(d / 1.4);
    ro *= 1 + noise * (rand() / (double)RAND_MAX - .5); for (int i = 0; i < 9; i++) f[9L * (y * N + x) + i] = w[i] * ro; }
  for (long t = 0; t <= T; t++) { double um = 0;
    for (int n = 0; n < N * N; n++) { double s = 0; for (int i = 0; i < 9; i++) s += f[9L * n + i]; r[n] = s; p[n] = 1 - exp(-s); }
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { int n = y * N + x; double *q = f + 9L * n, sx = 0, sy = 0, ux = 0, uy = 0, ro = r[n];
      for (int i = 1; i < 9; i++) { double ps = p[(y + cy[i] + N) % N * N + (x + cx[i] + N) % N]; sx += w[i] * cx[i] * ps; sy += w[i] * cy[i] * ps; ux += cx[i] * q[i]; uy += cy[i] * q[i]; }
      double Fx = -G * p[n] * sx, Fy = -G * p[n] * sy; ux = (ux + .5 * Fx) / ro; uy = (uy + .5 * Fy) / ro; double m = hypot(ux, uy); if (m > um) um = m; double *z = U + 4L * n; z[2] = z[0]; z[3] = z[1]; z[0] = ux; z[1] = uy;
      double uu = 1.5 * (ux * ux + uy * uy), uF = 3 * (ux * Fx + uy * Fy), o[9]; o[0] = q[0] - op * (q[0] - w[0] * ro * (1 - uu)) - (1 - .5 * op) * w[0] * uF;
      for (int i = 1; i < 5; i++) { double e = cx[i] * ux + cy[i] * uy, eF = cx[i] * Fx + cy[i] * Fy, P = .5 * (q[i] + q[i + 4]), D = .5 * (q[i] - q[i + 4]);
        P += -op * (P - w[i] * ro * (1 + 4.5 * e * e - uu)) + (1 - .5 * op) * w[i] * (9 * e * eF - uF); D += -om * (D - 3 * w[i] * ro * e) + (1 - .5 * om) * 3 * w[i] * eF; o[i] = P + D; o[i + 4] = P - D; }
      for (int i = 0; i < 9; i++) g[9L * ((y + cy[i] + N) % N * N + (x + cx[i] + N) % N) + i] = o[i]; }
    if (t && t % (T / 10) == 0) { double lo = 1e9, hi = 0, us = 0, ua = 0; for (int n = 0; n < N * N; n++) { double *z = U + 4L * n; us = fmax(us, hypot(z[0] + z[2], z[1] + z[3]) / 2); ua = fmax(ua, hypot(z[0] - z[2], z[1] - z[3]) / 2); } for (int n = 0; n < N * N; n++) { if (r[n] < lo) lo = r[n]; if (r[n] > hi) hi = r[n]; } printf("%ld max|u| %.3e steady %.3e alternating %.3e rho %.6f %.6f\n", t, um, us, ua, hi, lo); fflush(stdout); }
    double *z = f; f = g; g = z; }
}
