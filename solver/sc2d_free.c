// D2Q9 Shan-Chen, TRT, Guo forcing on the full periodic box, without any imposed symmetry: a drop that is free to move. Same scheme as sc2d_sym.c.
// Start: the populations after a collision written by sc2d_sym.c (POPS), that is the steady state of the drop held by symmetry, plus random noise
// of the density of relative size <noise> (no momentum). The run shows whether this state is stable and where a free drop goes.
// usage: sc2d_free L pops.bin noise seed max_steps tol out.bin tau_plus Lambda G   (STENCIL as in sc2d_sym.c)
// every 10000 steps: center of the drop (periodic centroid of rho - rho_min), its displacement since the last output, max |u|, max |rho(t) - rho(t - 10000)|.
// stops when this change is below tol, or at a density that is not finite; writes rho, ux, uy, Fx, Fy.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const int cx[9] = {0, 1, 0, 1, -1, -1, 0, -1, 1}, cy[9] = {0, 0, 1, 1, 1, 0, -1, -1, -1};
static int L, V;  // rim of two nodes: index (y + 2) * V + x + 2, V = L + 4
static void rim(double *p, int n) {
  for (int y = 0; y < L; y++) { double *q = p + (y + 2L) * V + 2; for (int k = 1; k <= n; k++) q[-k] = q[L - k], q[L - 1 + k] = q[k - 1]; }
  for (int k = 1; k <= n; k++) memcpy(p + (2L - k) * V, p + (L + 2L - k) * V, 8 * V), memcpy(p + (L + 1L + k) * V, p + (1L + k) * V, 8 * V);
}
static double centre(const double *r, int ax) {  // periodic centroid along x (0) or y (1)
  double lo = 1e9, a = 0, b = 0; for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) lo = fmin(lo, r[(y + 2L) * V + x + 2]);
  for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) { double w = r[(y + 2L) * V + x + 2] - lo, t = 2 * M_PI * (ax ? y : x) / L; if (w > .5) a += w * cos(t), b += w * sin(t); }
  double t = atan2(b, a) * L / (2 * M_PI); return t < 0 ? t + L : t; }
int main(int n_, char **v) {
  if (n_ < 11) return fprintf(stderr, "see the usage line\n"), 1;
  L = atoi(v[1]); V = L + 4; long N = (long)V * V, T = atol(v[5]); double noise = atof(v[3]), tol = atof(v[6]), tp = atof(v[8]), La = atof(v[9]), G = atof(v[10]);
  srand(atoi(v[4]));
  double w[9]; for (int i = 0; i < 9; i++) { int q = cx[i] * cx[i] + cy[i] * cy[i]; w[i] = q == 0 ? 4. / 9 : q == 1 ? 1. / 9 : 1. / 36; }
  double op = 1 / tp, om = 1 / (.5 + La / (tp - .5)), pp = 1 - .5 * op, pm = 1 - .5 * om;
  double b1 = 1. / 9, b2 = 1. / 36, b4 = 0, b5 = 0, b8 = 0; char *st = getenv("STENCIL");
  if (st) { if (sscanf(st, "%lf %lf %lf %lf %lf", &b1, &b2, &b4, &b5, &b8) != 5) return 1; b1 /= 3; b2 /= 3; b4 /= 3; b5 /= 3; b8 /= 3; }
  double *f[9], *g[9], *rho = calloc(N, 8), *psi = calloc(N, 8), *old = calloc(N, 8), *X[4], *z = malloc(8L * L * L);
  for (int i = 0; i < 9; i++) f[i] = calloc(N, 8), g[i] = calloc(N, 8);
  for (int k = 0; k < 4; k++) X[k] = calloc(N, 8);
  FILE *h = fopen(v[2], "rb"); if (!h) return fprintf(stderr, "cannot read the populations\n"), 1;
  for (int i = 0; i < 9; i++) { if (fread(z, 8, (long)L * L, h) != (size_t)L * L) return 1; for (int y = 0; y < L; y++) memcpy(f[i] + (y + 2L) * V + 2, z + (long)y * L, 8 * L); }
  fclose(h);
  for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) { long n = (y + 2L) * V + x + 2; double s = 0; for (int i = 0; i < 9; i++) s += f[i][n];
    double e = noise * s * (2. * rand() / RAND_MAX - 1); for (int i = 0; i < 9; i++) f[i][n] += w[i] * e; }
  double px = 0, py = 0;
  for (long t = 1;; t++) {
    for (int i = 0; i < 9; i++) rim(f[i], 1);
    for (int y = 2; y < L + 2; y++) { double *restrict r = rho + (long)y * V, *restrict p = psi + (long)y * V; for (int x = 2; x < L + 2; x++) r[x] = 0;
      for (int i = 0; i < 9; i++) { double *restrict a = g[i] + (long)y * V; const double *restrict b = f[i] + (long)(y - cy[i]) * V - cx[i]; for (int x = 2; x < L + 2; x++) a[x] = b[x], r[x] += b[x]; }
      for (int x = 2; x < L + 2; x++) p[x] = 1 - exp(-r[x]); }
    rim(psi, 2);
    int out = t % 10000 == 0, last = 0;
    for (int y = 2; y < L + 2; y++) {
      const double *restrict q0 = psi + (long)y * V, *restrict q1 = q0 + V, *restrict q2 = q1 + V, *restrict m1 = q0 - V, *restrict m2 = m1 - V, *restrict r = rho + (long)y * V;
      double *restrict g0 = g[0] + (long)y * V, *restrict g1 = g[1] + (long)y * V, *restrict g2 = g[2] + (long)y * V, *restrict g3 = g[3] + (long)y * V, *restrict g4 = g[4] + (long)y * V,
             *restrict g5 = g[5] + (long)y * V, *restrict g6 = g[6] + (long)y * V, *restrict g7 = g[7] + (long)y * V, *restrict g8 = g[8] + (long)y * V;
      double *restrict ox = X[0] + (long)y * V, *restrict oy = X[1] + (long)y * V, *restrict ofx = X[2] + (long)y * V, *restrict ofy = X[3] + (long)y * V;
#pragma GCC ivdep
      for (int x = 2; x < L + 2; x++) {
#define DX(q, k) (q[x + k] - q[x - k])
#define SP(q, k) (q[x + k] + q[x - k])
        double sx = b1 * DX(q0, 1) + b2 * (DX(q1, 1) + DX(m1, 1)) + 2 * b4 * DX(q0, 2) + b5 * (2 * (DX(q1, 2) + DX(m1, 2)) + DX(q2, 1) + DX(m2, 1)) + 2 * b8 * (DX(q2, 2) + DX(m2, 2));
        double sy = b1 * (q1[x] - m1[x]) + b2 * (SP(q1, 1) - SP(m1, 1)) + 2 * b4 * (q2[x] - m2[x]) + b5 * (2 * (SP(q2, 1) - SP(m2, 1)) + SP(q1, 2) - SP(m1, 2)) + 2 * b8 * (SP(q2, 2) - SP(m2, 2));
        double Fx = -G * q0[x] * sx, Fy = -G * q0[x] * sy, ro = r[x], ir = 1 / ro;
        double u = (g1[x] - g5[x] + g3[x] - g7[x] + g8[x] - g4[x] + .5 * Fx) * ir, q = (g2[x] - g6[x] + g3[x] - g7[x] + g4[x] - g8[x] + .5 * Fy) * ir;
        ox[x] = u; oy[x] = q; ofx[x] = Fx; ofy[x] = Fy;
        double uu = 1.5 * (u * u + q * q), uF = 3 * (u * Fx + q * Fy);
        g0[x] += -op * (g0[x] - 4. / 9 * ro * (1 - uu)) - pp * 4. / 9 * uF;
#define PAIR(a, b, wt, eu, eF) { double E = eu, H = eF, P = .5 * (a[x] + b[x]), D = .5 * (a[x] - b[x]); \
          double P2 = P - op * (P - wt * ro * (1 + 4.5 * E * E - uu)) + pp * wt * (9 * E * H - uF), D2 = D - om * (D - 3 * wt * ro * E) + pm * 3 * wt * H; a[x] = P2 + D2; b[x] = P2 - D2; }
        PAIR(g1, g5, (1. / 9), u, Fx) PAIR(g2, g6, (1. / 9), q, Fy) PAIR(g3, g7, (1. / 36), (u + q), (Fx + Fy)) PAIR(g4, g8, (1. / 36), (q - u), (Fy - Fx)) } }
    if (out || t == 1) { double d = 0, um = 0, s = 0; for (int y = 2; y < L + 2; y++) for (int x = 2; x < L + 2; x++) { long n = (long)y * V + x; d = fmax(d, fabs(rho[n] - old[n])); s += rho[n]; um = fmax(um, hypot(X[0][n], X[1][n])); old[n] = rho[n]; }
      double ax = centre(rho, 0), ay = centre(rho, 1), dx = remainder(ax - px, L), dy = remainder(ay - py, L);
      printf("%s t %ld center %.4f %.4f moved %.3e umax %.5f change %.2e mass %.10f\n", v[7], t, ax, ay, t > 1 ? hypot(dx, dy) : 0., um, t > 1 ? d : 0., s); fflush(stdout); px = ax; py = ay;
      if (!(s < 1e300 && s > -1e300) || um > .9 || (t > 1 && d < tol) || t >= T) last = 1; }
    if (last) break;
    for (int i = 0; i < 9; i++) { double *q = f[i]; f[i] = g[i]; g[i] = q; }
  }
  double *S[5] = {rho, X[0], X[1], X[2], X[3]}; h = fopen(v[7], "wb");
  for (int k = 0; k < 5; k++) for (int y = 0; y < L; y++) fwrite(S[k] + (y + 2L) * V + 2, 8, L, h);
  fclose(h); return 0; }
