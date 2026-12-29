// D3Q19 Shan-Chen, TRT, Guo forcing: a drop centred on a lattice node of a periodic cubic box, computed on 1/48 of the box.
// The scheme is that of sc3d.c. For fields with the symmetry of the cube (mirror planes x = 0, y = 0, z = 0 and all permutations of the axes) the nodes with
// x >= y >= z >= 0 determine all others, so only these are advanced; the neighbours outside this wedge are images of nodes inside. A symmetric steady
// state is a steady state of the full scheme. Disturbances without the symmetry cannot grow, and the drop cannot move.
// usage: sc3d_sym L R max_steps tol out.bin tau_plus Lambda G rho_l rho_v
// environment: WIDTH=<w>   width of the initial tanh profile (default 1.4)
//              INIT=<file> initial radial density: doubles, pairs (r, rho), r increasing
//              RRE=<n>     reduced rank extrapolation of the time iteration from states n steps apart (leaves steady states unchanged)
//              CHECK=<n>   the change of the density is tested every n steps against the state n steps before (default 5000)
//              SAVE=<n>    every n steps the populations are written to out.bin.ckpt; a run that finds this file continues from it
// stops when max |rho(t) - rho(t - n)| < tol; writes rho, ux, uy, uz on the octant 0..L/2 (index [z][y][x], doubles).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const int ex[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
static const int ey[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
static const int ez[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
#define Q 19
static int M;     // nodes 1..M in each direction: coordinate index - 1 = 0..L/2
static long W;    // M + 2
#define ID(x, y, z) (((long)(z) * W + (y)) * W + (x))
typedef struct { long d, s; } Pair;            // copy: destination <- source
typedef struct { Pair *p; long n, cap; } List;
static void add(List *l, long d, long s) { if (l->n == l->cap) l->p = realloc(l->p, (l->cap = l->cap ? 2 * l->cap : 1024) * sizeof(Pair)); l->p[l->n].d = d; l->p[l->n++].s = s; }
static int dir(const int *e) { for (int i = 0; i < Q; i++) if (ex[i] == e[0] && ey[i] == e[1] && ez[i] == e[2]) return i; return -1; }
// image of the point q (index coordinates) in the wedge; o: signed permutation, vector v at q corresponds to v'[k] = sgn[k] v[perm[k]] at the image
static long image(const int *q, int *perm, int *sgn) {
  int a[3], s[3], p[3] = {0, 1, 2};
  for (int k = 0; k < 3; k++) { a[k] = q[k]; s[k] = 1; if (a[k] < 1) a[k] = 2 - a[k], s[k] = -1; if (a[k] > M) a[k] = 2 * M - a[k], s[k] = -1; }
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2 - i; j++) if (a[p[j]] < a[p[j + 1]]) { int t = p[j]; p[j] = p[j + 1]; p[j + 1] = t; }
  for (int k = 0; k < 3; k++) perm[k] = p[k], sgn[k] = s[p[k]];
  return ID(a[p[0]], a[p[1]], a[p[2]]);
}
static inline int inside(int x, int y, int z) { return z >= 1 && y >= z && x >= y && x <= M; }
static long nw;  // nodes of the wedge
#define WEDGE for (int z = 1; z <= M; z++) for (int y = z; y <= M; y++) for (int x = y; x <= M; x++)
#define KR 8
static double *snap[KR + 1];
static void pack(double **f, double *p) { for (int i = 0; i < Q; i++) for (int z = 1; z <= M; z++) for (int y = z; y <= M; y++) { memcpy(p, f[i] + ID(y, y, z), 8 * (M - y + 1)); p += M - y + 1; } }
static void unpack(double **f, const double *p) { for (int i = 0; i < Q; i++) for (int z = 1; z <= M; z++) for (int y = z; y <= M; y++) { memcpy(f[i] + ID(y, y, z), p, 8 * (M - y + 1)); p += M - y + 1; } }
static void rre(double **f, int k) {  // as in sc2d_sym.c, but the steady state is approached from KR differences
  long n = Q * nw;
  if (!snap[k]) snap[k] = malloc(8 * n);
  pack(f, snap[k]);
  if (k < KR) return;
  double A[KR][KR + 1];
  for (int a = 0; a < KR; a++) for (int b = a; b < KR; b++) { double z = 0, *p = snap[a], *q = snap[a + 1], *r = snap[b], *u = snap[b + 1];
    for (long j = 0; j < n; j++) z += (q[j] - p[j]) * (u[j] - r[j]);
    A[a][b] = A[b][a] = z; }
  double tr = 0; for (int a = 0; a < KR; a++) tr += A[a][a];
  for (int a = 0; a < KR; a++) { A[a][KR] = 1; A[a][a] += 1e-14 * tr; }
  for (int a = 0; a < KR; a++) { int m = a; for (int b = a + 1; b < KR; b++) if (fabs(A[b][a]) > fabs(A[m][a])) m = b;
    for (int j = 0; j <= KR; j++) { double z = A[a][j]; A[a][j] = A[m][j]; A[m][j] = z; }
    for (int b = 0; b < KR; b++) if (b != a) { double z = A[b][a] / A[a][a]; for (int j = a; j <= KR; j++) A[b][j] -= z * A[a][j]; } }
  double g[KR], sum = 0; for (int a = 0; a < KR; a++) sum += g[a] = A[a][KR] / A[a][a];
  double *z = snap[0]; for (long j = 0; j < n; j++) { double s = 0; for (int a = 0; a < KR; a++) s += g[a] * snap[a + 1][j]; z[j] = s / sum; }
  unpack(f, z);
}
int main(int n_, char **v) {
  if (n_ < 11) return fprintf(stderr, "usage: sc3d_sym L R max_steps tol out.bin tau_plus Lambda G rho_l rho_v\n"), 1;
  int L = atoi(v[1]); double R = atof(v[2]); long T = atol(v[3]); double tol = atof(v[4]); char *out = v[5];
  double tp = atof(v[6]), La = atof(v[7]), G = atof(v[8]), rl = atof(v[9]), rv = atof(v[10]), wd = getenv("WIDTH") ? atof(getenv("WIDTH")) : 1.4;
  M = L / 2 + 1; W = M + 2; long N = W * W * W;
  double op = 1 / tp, om = 1 / (.5 + La / (tp - .5)), pp = 1 - .5 * op, pm = 1 - .5 * om;
  double *f[Q], *g[Q], *rho = calloc(N, 8), *psi = calloc(N, 8), *old = calloc(N, 8), *u[3];
  for (int i = 0; i < Q; i++) f[i] = calloc(N, 8), g[i] = calloc(N, 8);
  for (int k = 0; k < 3; k++) u[k] = calloc(N, 8);
  WEDGE nw++;
  // neighbours outside the wedge: populations that stream in, and psi for the force of the nodes in plane z
  List *gs = calloc(M + 2, sizeof(List)); int perm[3], sgn[3];
  long *tag = calloc(N, sizeof(long));
  typedef struct { long d, s; int i, j; } Pop; Pop *pop = NULL; long np = 0, cp = 0;
  WEDGE for (int i = 1; i < Q; i++) {
    int q[3] = {x + ex[i], y + ey[i], z + ez[i]};
    if (inside(q[0], q[1], q[2])) continue;
    long s = image(q, perm, sgn), d = ID(q[0], q[1], q[2]);
    if (tag[d] != z) { tag[d] = z; add(&gs[z], d, s); }
    int e[3] = {-ex[i], -ey[i], -ez[i]}, o = dir(e), e2[3];  // population o at q streams into (x, y, z)
    for (int k = 0; k < 3; k++) e2[k] = sgn[k] * e[perm[k]];
    if (np == cp) pop = realloc(pop, (cp = cp ? 2 * cp : 4096) * sizeof(Pop));
    pop[np++] = (Pop){d, s, o, dir(e2)};
  }
  double *tab = NULL; long nt = 0;
  if (getenv("INIT")) { FILE *h = fopen(getenv("INIT"), "rb"); if (!h) return fprintf(stderr, "cannot read INIT\n"), 1; fseek(h, 0, SEEK_END); nt = ftell(h) / 16; rewind(h); tab = malloc(16 * nt); if (fread(tab, 16, nt, h) != (size_t)nt) return 1; fclose(h); }
  WEDGE { double r = sqrt((x - 1.) * (x - 1.) + (y - 1.) * (y - 1.) + (z - 1.) * (z - 1.)), a;
    if (tab) { long i = 0, j = nt - 1; while (j - i > 1) { long k = (i + j) / 2; if (tab[2 * k] > r) j = k; else i = k; }
      double t = fmin(1, fmax(0, (r - tab[2 * i]) / (tab[2 * j] - tab[2 * i]))); a = tab[2 * i + 1] * (1 - t) + tab[2 * j + 1] * t; }
    else a = .5 * (rl + rv) - .5 * (rl - rv) * tanh((r - R) / wd);
    for (int i = 0; i < Q; i++) f[i][ID(x, y, z)] = (i == 0 ? 1. / 3 : i < 7 ? 1. / 18 : 1. / 36) * a;
    old[ID(x, y, z)] = a; }
  long chk = getenv("CHECK") ? atol(getenv("CHECK")) : 5000, sp = getenv("RRE") ? atol(getenv("RRE")) : 0, sv = getenv("SAVE") ? atol(getenv("SAVE")) : 0, t = 1; int ks = 0;
  char ck[4096]; snprintf(ck, sizeof ck, "%s.ckpt", out);
  if (sv) { FILE *h = fopen(ck, "rb"); if (h) { double *p = malloc(8 * (Q * nw + 1)); if (fread(p, 8, Q * nw + 1, h) == (size_t)(Q * nw + 1)) { t = (long)p[0] + 1; unpack(f, p + 1); printf("%s continues at t %ld\n", out, t); } free(p); fclose(h); } }
#define GHOST(F) for (long k = 0; k < np; k++) F[pop[k].i][pop[k].d] = F[pop[k].j][pop[k].s]
  GHOST(f);
  for (;; t++) {
    int last = 0; double dmax = 0;
    int test = t % chk == 0;
    for (int z = 1; z <= M + 1; z++) {
      if (z <= M) for (int y = z; y <= M; y++) {  // stream, density, psi
        long n0 = ID(0, y, z); double *restrict r = rho + n0, *restrict p = psi + n0;
        const double *restrict b0 = f[0] + n0; double *restrict a0 = g[0] + n0;
        for (int x = y; x <= M; x++) r[x] = a0[x] = b0[x];
        for (int i = 1; i < Q; i += 2) { double *restrict a = g[i] + n0, *restrict c = g[i + 1] + n0; const long s = ID(ex[i], ey[i], ez[i]); const double *restrict b = f[i] + n0 - s, *restrict d = f[i + 1] + n0 + s;
          for (int x = y; x <= M; x++) { double q = b[x], h = d[x]; a[x] = q; c[x] = h; r[x] += q + h; } }
        for (int x = y; x <= M; x++) p[x] = 1 - exp(-r[x]); }
      int k = z - 1; if (k < 1) continue;  // collide plane k: its neighbours k - 1, k, k + 1 are up to date
      for (long j = 0; j < gs[k].n; j++) psi[gs[k].p[j].d] = psi[gs[k].p[j].s];
      if (test) for (int y = k; y <= M; y++) { double *o = old + ID(0, y, k), *r = rho + ID(0, y, k); for (int x = y; x <= M; x++) { double d = fabs(r[x] - o[x]); if (d > dmax) dmax = d; o[x] = r[x]; } }
      for (int y = k; y <= M; y++) {
        long n0 = ID(0, y, k); const double *restrict p = psi + n0, *restrict r = rho + n0;
        const double *restrict pn = p + W, *restrict ps = p - W, *restrict pu = p + W * W, *restrict pd = p - W * W, *restrict pnu = pn + W * W, *restrict psu = ps + W * W, *restrict pnd = pn - W * W, *restrict psd = ps - W * W;
        double *restrict h[Q]; for (int i = 0; i < Q; i++) h[i] = g[i] + n0;
        double *restrict g0 = h[0], *restrict g1 = h[1], *restrict g2 = h[2], *restrict g3 = h[3], *restrict g4 = h[4], *restrict g5 = h[5], *restrict g6 = h[6], *restrict g7 = h[7], *restrict g8 = h[8], *restrict g9 = h[9], *restrict g10 = h[10],
               *restrict g11 = h[11], *restrict g12 = h[12], *restrict g13 = h[13], *restrict g14 = h[14], *restrict g15 = h[15], *restrict g16 = h[16], *restrict g17 = h[17], *restrict g18 = h[18];
        double *restrict ux = u[0] + n0, *restrict uy = u[1] + n0, *restrict uz = u[2] + n0;
#pragma GCC ivdep
        for (int x = y; x <= M; x++) {
          double sx = (p[x + 1] - p[x - 1]) / 18 + (pn[x + 1] + ps[x + 1] + pu[x + 1] + pd[x + 1] - pn[x - 1] - ps[x - 1] - pu[x - 1] - pd[x - 1]) / 36;
          double sy = (pn[x] - ps[x]) / 18 + (pn[x + 1] + pn[x - 1] + pnu[x] + pnd[x] - ps[x + 1] - ps[x - 1] - psu[x] - psd[x]) / 36;
          double sz = (pu[x] - pd[x]) / 18 + (pu[x + 1] + pu[x - 1] + pnu[x] + psu[x] - pd[x + 1] - pd[x - 1] - pnd[x] - psd[x]) / 36;
          double q = -G * p[x], Fx = q * sx, Fy = q * sy, Fz = q * sz, ro = r[x], ir = 1 / ro;
          double a = (g1[x] - g2[x] + g7[x] - g8[x] + g9[x] - g10[x] + g11[x] - g12[x] + g13[x] - g14[x] + .5 * Fx) * ir;
          double b = (g3[x] - g4[x] + g7[x] - g8[x] - g9[x] + g10[x] + g15[x] - g16[x] + g17[x] - g18[x] + .5 * Fy) * ir;
          double c = (g5[x] - g6[x] + g11[x] - g12[x] - g13[x] + g14[x] + g15[x] - g16[x] - g17[x] + g18[x] + .5 * Fz) * ir;
          ux[x] = a; uy[x] = b; uz[x] = c;
          double uu = 1.5 * (a * a + b * b + c * c), uF = 3 * (a * Fx + b * Fy + c * Fz);
          g0[x] += -op * (g0[x] - 1. / 3 * ro * (1 - uu)) - pp / 3 * uF;
#define PAIR(i, j, wt, eu, eF) { double E = eu, H = eF, P = .5 * (i[x] + j[x]), D = .5 * (i[x] - j[x]); \
            double P2 = P - op * (P - wt * ro * (1 + 4.5 * E * E - uu)) + pp * wt * (9 * E * H - uF), D2 = D - om * (D - 3 * wt * ro * E) + pm * 3 * wt * H; i[x] = P2 + D2; j[x] = P2 - D2; }
          PAIR(g1, g2, (1. / 18), a, Fx) PAIR(g3, g4, (1. / 18), b, Fy) PAIR(g5, g6, (1. / 18), c, Fz)
          PAIR(g7, g8, (1. / 36), (a + b), (Fx + Fy)) PAIR(g9, g10, (1. / 36), (a - b), (Fx - Fy)) PAIR(g11, g12, (1. / 36), (a + c), (Fx + Fz))
          PAIR(g13, g14, (1. / 36), (a - c), (Fx - Fz)) PAIR(g15, g16, (1. / 36), (b + c), (Fy + Fz)) PAIR(g17, g18, (1. / 36), (b - c), (Fy - Fz)) } } }
    if (test) { if (t % (10 * chk) == 0) printf("%s t %ld change %.2e\n", out, t, dmax), fflush(stdout);
      if (dmax < tol || t >= T || dmax != dmax) last = 1, printf("%s stop t %ld change %.2e\n", out, t, dmax); }
    if (last) break;
    GHOST(g);
    for (int i = 0; i < Q; i++) { double *q = f[i]; f[i] = g[i]; g[i] = q; }
    if (sp && t >= 4 * sp && t % sp == 0) { rre(f, ks); if (ks == KR) GHOST(f); ks = ks == KR ? 0 : ks + 1; }
    if (sv && t % sv == 0) { double *p = malloc(8 * (Q * nw + 1)); p[0] = t; pack(f, p + 1); char tmp[4200]; snprintf(tmp, sizeof tmp, "%s.new", ck); FILE *h = fopen(tmp, "wb"); fwrite(p, 8, Q * nw + 1, h); fclose(h); rename(tmp, ck); free(p); }
  }
  FILE *h = fopen(out, "wb"); double *row = malloc(8 * M); int e;
  for (int k = 0; k < 4; k++) for (int z = 1; z <= M; z++) for (int y = 1; y <= M; y++) { for (int x = 1; x <= M; x++) { int q[3] = {x, y, z}; long s = image(q, perm, sgn);
      if (k == 0) row[x - 1] = rho[s]; else { for (e = 0; e < 3; e++) if (perm[e] == k - 1) break; row[x - 1] = sgn[e] * u[e][s]; } }
    fwrite(row, 8, M, h); }
  fclose(h); return 0; }
