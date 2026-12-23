// D2Q9 Shan-Chen, TRT, Guo forcing: one quadrant of a periodic box with mirror symmetry about x = 0 and y = 0.
// The symmetry about the diagonal x = y is restored every 500 steps, so rounding errors cannot grow into a cos 2theta mode.
// The drop is held on a lattice symmetry point (centre 0: node, 1: plaquette centre), so it cannot migrate and an
// average over initial radii a quarter apart samples the lattice offsets uniformly. Same scheme as sc2d.c; the mirror
// planes at 0 and L/2 make the quadrant equivalent to the full box for symmetric fields.
// usage: sc2d_sym L R centre(0|1) max_steps tol out.bin tau_plus Lambda G rho_l rho_v
// stops when max |rho(t) - rho(t - 10000)| < tol; writes the full box (rho, ux, uy, Fx, Fy) as sc2d.c does,
// with the drop at node L/2 (centre 0) or L/2 - 1/2 (centre 1).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const int cx[9] = {0, 1, 0, 1, -1, -1, 0, -1, 1}, cy[9] = {0, 0, 1, 1, 1, 0, -1, -1, -1};  // opposite of i is i + 4
static int M, W, c;
static int mir(int cxv, int cyv) { for (int i = 0; i < 9; i++) if (cx[i] == cxv && cy[i] == cyv) return i; return -1; }
static void ghost(double **f) {  // mirror the post-collision populations into the ghost rim
  int s0 = c ? 1 : 2, s1 = c ? M : M - 1;  // images of the ghost columns 0 and M + 1 (interior is 1..M)
  for (int i = 0; i < 9; i++) { int j = mir(-cx[i], cy[i]); for (int y = 1; y <= M; y++) { f[i][y * W] = f[j][y * W + s0]; f[i][y * W + M + 1] = f[j][y * W + s1]; } }
  for (int i = 0; i < 9; i++) { int j = mir(cx[i], -cy[i]); memcpy(f[i], f[j] + s0 * W, 8 * W); memcpy(f[i] + (M + 1) * W, f[j] + s1 * W, 8 * W); }
}
static void ghosts(double *p) {
  int s0 = c ? 1 : 2, s1 = c ? M : M - 1;
  for (int y = 1; y <= M; y++) { p[y * W] = p[y * W + s0]; p[y * W + M + 1] = p[y * W + s1]; }
  memcpy(p, p + s0 * W, 8 * W); memcpy(p + (M + 1) * W, p + s1 * W, 8 * W);
}
static void diag(double **f) {  // average with the image under x <-> y
  for (int i = 0; i < 9; i++) { int j = mir(cy[i], cx[i]); if (j < i) continue;
    for (int y = 1; y <= M; y++) for (int x = 1; x <= (i == j ? y : M); x++) { double *a = f[i] + y * W + x, *b = f[j] + x * W + y; *a = *b = .5 * (*a + *b); } }
}
int main(int n_, char **v) {
  int L = atoi(v[1]); double R = atof(v[2]); c = atoi(v[3]); long T = atol(v[4]); double tol = atof(v[5]); char *out = v[6];
  double tp = atof(v[7]), La = atof(v[8]), G = atof(v[9]), rl = atof(v[10]), rv = atof(v[11]);
  M = c ? L / 2 : L / 2 + 1; W = M + 2; int N = W * W;
  double w[9]; for (int i = 0; i < 9; i++) { int q = cx[i] * cx[i] + cy[i] * cy[i]; w[i] = q == 0 ? 4. / 9 : q == 1 ? 1. / 9 : 1. / 36; }
  double op = 1 / tp, om = 1 / (.5 + La / (tp - .5)), pp = 1 - .5 * op, pm = 1 - .5 * om;
  double *f[9], *g[9], *rho = calloc(N, 8), *psi = calloc(N, 8), *old = calloc(N, 8), *X[4];
  for (int i = 0; i < 9; i++) f[i] = calloc(N, 8), g[i] = calloc(N, 8);
  for (int k = 0; k < 4; k++) X[k] = calloc(N, 8);
  for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) {
    double a = x - 1 + .5 * c, b = y - 1 + .5 * c, r = .5 * (rl + rv) - .5 * (rl - rv) * tanh((sqrt(a * a + b * b) - R) / 1.4);
    for (int i = 0; i < 9; i++) f[i][y * W + x] = w[i] * r; old[y * W + x] = r; }
  ghost(f);
  for (long t = 1;; t++) {
    for (int y = 1; y <= M; y++) {
      double *restrict r = rho + y * W, *restrict p = psi + y * W;
      for (int x = 1; x <= M; x++) r[x] = 0;
      for (int i = 0; i < 9; i++) { double *restrict a = g[i] + y * W; const double *restrict b = f[i] + (y - cy[i]) * W - cx[i];
        for (int x = 1; x <= M; x++) { a[x] = b[x]; r[x] += b[x]; } }
      for (int x = 1; x <= M; x++) p[x] = 1 - exp(-r[x]); }
    ghosts(psi);
    int last = 0;
    if (t % 10000 == 0) { double d = 0; for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) { int n = y * W + x; d = fmax(d, fabs(rho[n] - old[n])); old[n] = rho[n]; }
      if (t % 50000 == 0) printf("%s t %ld change %.2e\n", out, t, d), fflush(stdout);
      if (d < tol || t >= T) last = 1, printf("%s stop t %ld change %.2e\n", out, t, d); }
    for (int y = 1; y <= M; y++) {
      const double *restrict p = psi + y * W, *restrict pu = p + W, *restrict pd = p - W, *restrict r = rho + y * W;
      double *restrict g0 = g[0] + y * W, *restrict g1 = g[1] + y * W, *restrict g2 = g[2] + y * W, *restrict g3 = g[3] + y * W, *restrict g4 = g[4] + y * W,
             *restrict g5 = g[5] + y * W, *restrict g6 = g[6] + y * W, *restrict g7 = g[7] + y * W, *restrict g8 = g[8] + y * W;
      double *restrict ox = X[0] + y * W, *restrict oy = X[1] + y * W, *restrict ofx = X[2] + y * W, *restrict ofy = X[3] + y * W;
#pragma GCC ivdep
      for (int x = 1; x <= M; x++) {
        double sx = (p[x + 1] - p[x - 1]) / 9 + (pu[x + 1] + pd[x + 1] - pu[x - 1] - pd[x - 1]) / 36;
        double sy = (pu[x] - pd[x]) / 9 + (pu[x + 1] + pu[x - 1] - pd[x + 1] - pd[x - 1]) / 36;
        double Fx = -G * p[x] * sx, Fy = -G * p[x] * sy, ro = r[x], ir = 1 / ro;
        double u = (g1[x] - g5[x] + g3[x] - g7[x] + g8[x] - g4[x] + .5 * Fx) * ir, q = (g2[x] - g6[x] + g3[x] - g7[x] + g4[x] - g8[x] + .5 * Fy) * ir;
        ox[x] = u; oy[x] = q; ofx[x] = Fx; ofy[x] = Fy;
        double uu = 1.5 * (u * u + q * q), uF = 3 * (u * Fx + q * Fy);
        g0[x] += -op * (g0[x] - 4. / 9 * ro * (1 - uu)) - pp * 4. / 9 * uF;
#define PAIR(a, b, wt, eu, eF) { double E = eu, H = eF, P = .5 * (a[x] + b[x]), D = .5 * (a[x] - b[x]); \
          double P2 = P - op * (P - wt * ro * (1 + 4.5 * E * E - uu)) + pp * wt * (9 * E * H - uF), D2 = D - om * (D - 3 * wt * ro * E) + pm * 3 * wt * H; a[x] = P2 + D2; b[x] = P2 - D2; }
        PAIR(g1, g5, (1. / 9), u, Fx) PAIR(g2, g6, (1. / 9), q, Fy) PAIR(g3, g7, (1. / 36), (u + q), (Fx + Fy)) PAIR(g4, g8, (1. / 36), (q - u), (Fy - Fx)) } }
    if (last) break;
    if (t % 500 == 0) diag(g);
    ghost(g);
    for (int i = 0; i < 9; i++) { double *q = f[i]; f[i] = g[i]; g[i] = q; }
  }
  double *Z = malloc(40L * L * L); double *S[5] = {rho, X[0], X[1], X[2], X[3]};
  for (int k = 0; k < 5; k++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
    int a = x - L / 2, b = y - L / 2, sa = 1, sb = 1;  // image in the quadrant; centre 1: x >= L/2 is a >= 0 -> a + 1/2
    if (a < 0) { a = c ? -a - 1 : -a; sa = -1; } if (b < 0) { b = c ? -b - 1 : -b; sb = -1; }
    Z[(k * (long)L + y) * L + x] = S[k][(b + 1) * W + a + 1] * (k == 1 || k == 3 ? sa : k == 2 || k == 4 ? sb : 1); }
  FILE *h = fopen(out, "wb"); fwrite(Z, 8, 5L * L * L, h); fclose(h); return 0; }
