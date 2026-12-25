// D2Q9 two-phase schemes in which a drop can come to rest, for one fluid (double-well free energy), and the standard scheme as a control.
//   E0 = beta (rho - rv)^2 (rho - rl)^2, mu = dE0/drho - kappa lap(rho), kappa = beta D^2 (rl - rv)^2/8 (interface profile tanh(2z/D))
//   scheme 0: classical equilibrium and Guo source with F = cs^2 grad(rho) - rho grad(mu)  [the standard LBE of Guo (2021), Eqs. (2)-(6)]
//   scheme 1: well-balanced LBE of Guo, Phys. Fluids 33, 031709 (2021), Eqs. (24)-(28) with rho_0 = 0
//   scheme 2: potential form with mixed differences of Lee and Fischer, Phys. Rev. E 74, 046709 (2006), Eqs. (2.14)-(2.20); their tau is tau_plus - 1/2
// Gradients and Laplacian: isotropic central differences with the lattice weights, as in both papers. Schemes 0 and 1: TRT (BGK if Lambda = (tau_plus - 1/2)^2);
// scheme 2: BGK, Lambda is ignored. One quadrant with mirror symmetry about x = 0 and y = 0 and symmetry about the diagonal, as in sc2d_sym.c.
// usage: rest2d scheme L R centre(0|1) max_steps tol out.bin tau_plus Lambda D rl rv beta [noise]
// Stops when max |rho(t) - rho(t - 1000)| < tol and prints the largest velocity and the spread of mu. Output as in sc2d_sym.c. Environment RRE=<spacing>:
// reduced rank extrapolation as in sc2d_sym.c. INIT=<output file>: start at rest from its density.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const int cx[9] = {0, 1, 0, 1, -1, -1, 0, -1, 1}, cy[9] = {0, 0, 1, 1, 1, 0, -1, -1, -1};  // opposite of i is i + 4
static int M, W, V, c;
static int mir(int a, int b) { for (int i = 0; i < 9; i++) if (cx[i] == a && cy[i] == b) return i; return -1; }
static int im(int k) { return k < 1 ? (c ? 1 - k : 2 - k) : k > M ? (c ? 2 * M + 1 - k : 2 * M - k) : k; }
static void ghost(double **f) {
  int s0 = c ? 1 : 2, s1 = c ? M : M - 1;
  for (int i = 0; i < 9; i++) { int j = mir(-cx[i], cy[i]); for (int y = 1; y <= M; y++) { f[i][y * W] = f[j][y * W + s0]; f[i][y * W + M + 1] = f[j][y * W + s1]; } }
  for (int i = 0; i < 9; i++) { int j = mir(cx[i], -cy[i]); memcpy(f[i], f[j] + s0 * W, 8 * W); memcpy(f[i] + (M + 1) * W, f[j] + s1 * W, 8 * W); }
}
static void rim(double *P) {  // two ghost nodes on each side of a scalar field, index (y + 1) V + x + 1
  for (int y = 1; y <= M; y++) { double *r = P + (y + 1) * V + 1; for (int k = 0; k < 2; k++) { r[-k] = r[im(-k)]; r[M + 1 + k] = r[im(M + 1 + k)]; } }
  for (int k = 0; k < 2; k++) { memcpy(P + (1 - k) * V, P + (im(-k) + 1) * V, 8 * V); memcpy(P + (M + 2 + k) * V, P + (im(M + 1 + k) + 1) * V, 8 * V); }
}
static void diag(double **f) {
  for (int i = 0; i < 9; i++) { int j = mir(cy[i], cx[i]); if (j < i) continue;
    for (int y = 1; y <= M; y++) for (int x = 1; x <= (i == j ? y : M); x++) { double *a = f[i] + y * W + x, *b = f[j] + x * W + y; *a = *b = .5 * (*a + *b); } }
}
#define KR 12
static double *snap[KR + 1];
static void rre(double **f, int k) {
  if (!snap[k]) snap[k] = malloc(9L * W * W * 8);
  for (int i = 0; i < 9; i++) memcpy(snap[k] + (long)i * W * W, f[i], 8L * W * W);
  if (k < KR) return;
  double A[KR][KR + 1]; long n = 9L * W * W;
  for (int a = 0; a < KR; a++) for (int b = a; b < KR; b++) { double z = 0, *p = snap[a], *q = snap[a + 1], *r = snap[b], *u = snap[b + 1];
    for (long j = 0; j < n; j++) z += (q[j] - p[j]) * (u[j] - r[j]);
    A[a][b] = A[b][a] = z; }
  double tr = 0; for (int a = 0; a < KR; a++) tr += A[a][a];
  for (int a = 0; a < KR; a++) { A[a][KR] = 1; A[a][a] += 1e-14 * tr; }
  for (int a = 0; a < KR; a++) { int m = a; for (int b = a + 1; b < KR; b++) if (fabs(A[b][a]) > fabs(A[m][a])) m = b;
    for (int j = 0; j <= KR; j++) { double z = A[a][j]; A[a][j] = A[m][j]; A[m][j] = z; }
    for (int b = 0; b < KR; b++) if (b != a) { double z = A[b][a] / A[a][a]; for (int j = a; j <= KR; j++) A[b][j] -= z * A[a][j]; } }
  double g[KR], sum = 0; for (int a = 0; a < KR; a++) sum += g[a] = A[a][KR] / A[a][a];
  for (int i = 0; i < 9; i++) for (long j = 0; j < (long)W * W; j++) { double z = 0; for (int a = 0; a < KR; a++) z += g[a] / sum * snap[a + 1][i * (long)W * W + j]; f[i][j] = z; }
}
int main(int n_, char **v) {
  if (n_ < 14) return fprintf(stderr, "usage: rest2d scheme L R centre max_steps tol out.bin tau_plus Lambda D rl rv beta [noise]\n"), 1;
  int sch = atoi(v[1]), L = atoi(v[2]); double R = atof(v[3]); c = atoi(v[4]); long T = atol(v[5]); double tol = atof(v[6]); char *out = v[7];
  double tp = atof(v[8]), La = atof(v[9]), Dw = atof(v[10]), rl = atof(v[11]), rv = atof(v[12]), beta = atof(v[13]), noise = n_ > 14 ? atof(v[14]) : 0;
  double kap = beta * Dw * Dw * (rl - rv) * (rl - rv) / 8;
  M = c ? L / 2 : L / 2 + 1; W = M + 2; V = M + 4; int N = W * W;
  double w[9]; for (int i = 0; i < 9; i++) { int q = cx[i] * cx[i] + cy[i] * cy[i]; w[i] = q == 0 ? 4. / 9 : q == 1 ? 1. / 9 : 1. / 36; }
  double op = 1 / tp, om = sch == 2 ? op : 1 / (.5 + La / (tp - .5)), pp = 1 - .5 * op, pm = 1 - .5 * om;
  double *f[9], *g[9], *r = calloc(V * V, 8), *mu = calloc(V * V, 8), *old = calloc(N, 8), *X[4];
  for (int i = 0; i < 9; i++) f[i] = calloc(N, 8), g[i] = calloc(N, 8);
  for (int k = 0; k < 4; k++) X[k] = calloc(N, 8);
  srand(1);
  for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) {
    double a = x - 1 + .5 * c, b = y - 1 + .5 * c, q = .5 * (rl + rv) - .5 * (rl - rv) * tanh(2 * (sqrt(a * a + b * b) - R) / Dw);
    q *= 1 + noise * (rand() / (double)RAND_MAX - .5);
    for (int i = 0; i < 9; i++) f[i][y * W + x] = sch == 1 ? (i ? 0 : q) : w[i] * q;
    old[y * W + x] = q; }
  if (getenv("INIT")) {  // start from the density of an output file with the same L and centre
    FILE *h = fopen(getenv("INIT"), "rb"); double *Z = malloc(8L * L * L); if (!h || fread(Z, 8, (long)L * L, h) != (size_t)L * L) return fprintf(stderr, "cannot read INIT\n"), 1;
    for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) { double q = Z[((y - 1 + L / 2) % L) * (long)L + (x - 1 + L / 2) % L]; for (int i = 0; i < 9; i++) f[i][y * W + x] = sch == 1 ? (i ? 0 : q) : w[i] * q; old[y * W + x] = q; }
    fclose(h); free(Z); }
  diag(f); ghost(f);
  long sp = getenv("RRE") ? atol(getenv("RRE")) : 0; int ks = 0;
  for (long t = 1;; t++) {
#define AT(P, y, x) P[((y) + 1) * V + (x) + 1]
    for (int y = 1; y <= M; y++) { double *restrict q = r + (y + 1) * V + 1; for (int x = 1; x <= M; x++) q[x] = 0;
      for (int i = 0; i < 9; i++) { double *restrict a = g[i] + y * W; const double *restrict b = f[i] + (y - cy[i]) * W - cx[i]; for (int x = 1; x <= M; x++) { a[x] = b[x]; q[x] += b[x]; } } }
    rim(r);
    for (int y = 1; y <= M; y++) { const double *restrict q = r + (y + 1) * V + 1, *restrict u = q + V, *restrict d = q - V; double *restrict m = mu + (y + 1) * V + 1;
      for (int x = 1; x <= M; x++) { double lap = (2. / 3) * (q[x + 1] + q[x - 1] + u[x] + d[x] - 4 * q[x]) + (1. / 6) * (u[x + 1] + u[x - 1] + d[x + 1] + d[x - 1] - 4 * q[x]);
        m[x] = 2 * beta * (q[x] - rv) * (q[x] - rl) * (2 * q[x] - rl - rv) - kap * lap; } }
    rim(mu);
    int last = 0; double um = 0, m0 = 1e9, m1 = -1e9;
    if (t % 1000 == 0) { double d = 0; for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) { d = fmax(d, fabs(AT(r, y, x) - old[y * W + x])); old[y * W + x] = AT(r, y, x); }
      if (t % 20000 == 0) printf("%s t %ld change %.2e\n", out, t, d), fflush(stdout);
      if (!(d < 1e3)) return printf("%s unstable at t %ld\n", out, t), 2;
      if (d < tol || t >= T) last = 1, printf("%s stop t %ld change %.2e", out, t, d); }
    for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) {
      int n = y * W + x; long k = (y + 1L) * V + x + 1; double ro = r[k], ir = 1 / ro, h[9];
      for (int i = 0; i < 9; i++) h[i] = g[i][n];
      double rx = (r[k + 1] - r[k - 1]) / 3 + (r[k + V + 1] + r[k - V + 1] - r[k + V - 1] - r[k - V - 1]) / 12, ry = (r[k + V] - r[k - V]) / 3 + (r[k + V + 1] + r[k + V - 1] - r[k - V + 1] - r[k - V - 1]) / 12;
      double mx = (mu[k + 1] - mu[k - 1]) / 3 + (mu[k + V + 1] + mu[k - V + 1] - mu[k + V - 1] - mu[k - V - 1]) / 12, my = (mu[k + V] - mu[k - V]) / 3 + (mu[k + V + 1] + mu[k + V - 1] - mu[k - V + 1] - mu[k - V - 1]) / 12;
      double Fx = -ro * mx, Fy = -ro * my; if (sch != 1) Fx += rx / 3, Fy += ry / 3;
      double u = (h[1] - h[5] + h[3] - h[7] + h[8] - h[4] + .5 * Fx) * ir, q = (h[2] - h[6] + h[3] - h[7] + h[4] - h[8] + .5 * Fy) * ir;
      X[0][n] = u; X[1][n] = q; X[2][n] = Fx; X[3][n] = Fy;
      if (last) um = fmax(um, sqrt(u * u + q * q)), m0 = fmin(m0, mu[k]), m1 = fmax(m1, mu[k]);
      double uu = 1.5 * (u * u + q * q);
      if (sch < 2) {
        double uF = 3 * (u * Fx + q * Fy), ur = u * rx + q * ry, r0 = sch == 1 ? 0 : ro;
        if (sch == 0) g[0][n] = h[0] - op * (h[0] - 4. / 9 * ro * (1 - uu)) - pp * 4. / 9 * uF;
        else g[0][n] = h[0] - op * (h[0] - ro + 4. / 9 * ro * uu) + pp * 4. / 9 * (-uF - ur - ur);  // second-order term with F + cs^2 grad(rho); (c^2/cs^2 - 2)/2 = -1
        for (int i = 1; i < 5; i++) { double E = cx[i] * u + cy[i] * q, H = cx[i] * Fx + cy[i] * Fy, P = .5 * (h[i] + h[i + 4]), D = .5 * (h[i] - h[i + 4]), se = 9 * E * H - uF;
          if (sch == 1) se += 3 * E * (cx[i] * rx + cy[i] * ry) - ur + .5 * (3 * (cx[i] * cx[i] + cy[i] * cy[i]) - 2) * ur;
          double P2 = P - op * (P - w[i] * (r0 + ro * (4.5 * E * E - uu))) + pp * w[i] * se, D2 = D - om * (D - 3 * w[i] * ro * E) + pm * 3 * w[i] * H;
          g[i][n] = P2 + D2; g[i + 4][n] = P2 - D2; }
      } else {
        // isotropic mixed gradients: half the biased difference plus half the central one
        double bx = 0, by = 0, dx = 0, dy = 0, dr[9], dm[9];
        dr[0] = dm[0] = 0;
        for (int i = 1; i < 9; i++) { long s = cy[i] * (long)V + cx[i];
          double a = .5 * (-r[k + 2 * s] + 4 * r[k + s] - 3 * ro), b = .5 * (-mu[k + 2 * s] + 4 * mu[k + s] - 3 * mu[k]);
          dr[i] = .5 * (a + .5 * (r[k + s] - r[k - s])); dm[i] = .5 * (b + .5 * (mu[k + s] - mu[k - s]));
          bx += 3 * w[i] * cx[i] * a; by += 3 * w[i] * cy[i] * a; dx += 3 * w[i] * cx[i] * b; dy += 3 * w[i] * cy[i] * b; }
        double gx = .5 * (bx + rx), gy = .5 * (by + ry), ax = .5 * (dx + mx), ay = .5 * (dy + my);
        double cen = (u * Fx + q * Fy), mix = u * (gx / 3 - ro * ax) + q * (gy / 3 - ro * ay);
        for (int i = 0; i < 9; i++) { long s = cy[i] * (long)V + cx[i]; double E = cx[i] * u + cy[i] * q, fe = w[i] * ro * (1 + 3 * E + 4.5 * E * E - uu);
          double C = .5 * (r[k + s] - r[k - s]) / 3 - ro * .5 * (mu[k + s] - mu[k - s]) - cen, S = dr[i] / 3 - ro * dm[i] - mix;
          double fb = fe * (1 - 1.5 * ir * C); g[i][n] = h[i] - op * (h[i] - fb) + 3 * ir * S * fe; } } }
    if (last) { double ms = 0; for (int y = 1; y <= M; y++) for (int x = 1; x <= M; x++) ms += AT(r, y, x) * ((c || (x > 1 && x < M)) ? 2 : 1) * ((c || (y > 1 && y < M)) ? 2 : 1);
      printf(" u_max %.3e mu %.12e spread %.2e mass %.10f\n", um, .5 * (m0 + m1), m1 - m0, ms); break; }
    if (t % 500 == 0) diag(g);
    ghost(g);
    for (int i = 0; i < 9; i++) { double *q = f[i]; f[i] = g[i]; g[i] = q; }
    if (sp && t >= 4 * sp && t % sp == 0) { rre(f, ks); ks = ks == KR ? 0 : ks + 1; }
  }
  double *Z = malloc(40L * L * L);
  for (int k = 0; k < 5; k++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
    int a = x - L / 2, b = y - L / 2, sa = 1, sb = 1;
    if (a < 0) { a = c ? -a - 1 : -a; sa = -1; } if (b < 0) { b = c ? -b - 1 : -b; sb = -1; }
    Z[(k * (long)L + y) * L + x] = (k ? X[k - 1][(b + 1) * W + a + 1] : AT(r, b + 1, a + 1)) * (k == 1 || k == 3 ? sa : k == 2 || k == 4 ? sb : 1); }
  FILE *h = fopen(out, "wb"); fwrite(Z, 8, 5L * L * L, h); fclose(h); return 0; }
