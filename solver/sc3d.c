// Shan-Chen D3Q19, Guo forcing, BGK or TRT (TRT_LAMBDA sets tau- = 1/2 + Lambda/(tau+ - 1/2)).
// usage: sc3d L Lz R cx cy cz steps out.bin [tau] [G] [w0] [rhol] [rhov] [snap_every]
// Drop of radius R (a cylinder along z when Lz = 1). Output (double): rho, ux, uy, uz, Fx, Fy, Fz; index [z][y][x].
// Force stencil: D3Q19 weights (FORCE_STENCIL is not supported in 3D).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static const int ex[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
static const int ey[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
static const int ez[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
static const int opp[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
static double wq[19];
int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "usage: sc3d L Lz R cx cy cz steps out [tau G w0 rhol rhov snap]\n"); return 1; }
  int L = atoi(argv[1]), Lz = atoi(argv[2]);
  double R = atof(argv[3]), cx = atof(argv[4]), cy = atof(argv[5]), cz = atof(argv[6]);
  long steps = atol(argv[7]);
  const char *out = argv[8];
  double tau = argc > 9 ? atof(argv[9]) : 1.0, G = argc > 10 ? atof(argv[10]) : -5.5, w0 = argc > 11 ? atof(argv[11]) : 2.853086805802012;
  double rl = argc > 12 ? atof(argv[12]) : 2.2469301651685667, rv = argc > 13 ? atof(argv[13]) : 0.055759661281720184;
  long snap = argc > 14 ? atol(argv[14]) : 0;
  for (int i = 0; i < 19; i++) wq[i] = i == 0 ? 1. / 3 : (i <= 6 ? 1. / 18 : 1. / 36);
  double taum = -1;
  { const char *tl = getenv("TRT_LAMBDA"); if (tl) taum = 0.5 + atof(tl) / (tau - 0.5); }
  long N = (long)L * L * Lz;
  double *f = malloc(sizeof(double) * 19 * N), *g = malloc(sizeof(double) * 19 * N);
  double *rho = malloc(sizeof(double) * N), *psi = malloc(sizeof(double) * N);
  double *u[3], *F[3];
  for (int a = 0; a < 3; a++) { u[a] = malloc(sizeof(double) * N); F[a] = malloc(sizeof(double) * N); }
  for (int z = 0; z < Lz; z++)
    for (int y = 0; y < L; y++)
      for (int x = 0; x < L; x++) {
        double dx = x - cx, dy = y - cy, dz = z - cz;
        dx -= L * floor(dx / L + 0.5); dy -= L * floor(dy / L + 0.5); dz -= Lz * floor(dz / Lz + 0.5);
        double d = (Lz == 1 ? sqrt(dx * dx + dy * dy) : sqrt(dx * dx + dy * dy + dz * dz)) - R;
        double r = 0.5 * (rl + rv) - 0.5 * (rl - rv) * tanh(2 * d / w0);
        long n = ((long)z * L + y) * L + x;
        for (int i = 0; i < 19; i++) f[i * N + n] = wq[i] * r;
      }
  double itau = 1.0 / tau;
  for (long t = 0; t <= steps; t++) {
#pragma omp parallel for
    for (long n = 0; n < N; n++) { double r = 0; for (int i = 0; i < 19; i++) r += f[i * N + n]; rho[n] = r; psi[n] = 1.0 - exp(-r); }
#pragma omp parallel for collapse(2)
    for (int z = 0; z < Lz; z++)
      for (int y = 0; y < L; y++)
        for (int x = 0; x < L; x++) {
          long n = ((long)z * L + y) * L + x;
          double s[3] = {0, 0, 0}, m[3] = {0, 0, 0};
          for (int i = 1; i < 19; i++) {
            int xx = (x + ex[i] + L) % L, yy = (y + ey[i] + L) % L, zz = (z + ez[i] + Lz) % Lz;
            double p = wq[i] * psi[((long)zz * L + yy) * L + xx];
            s[0] += p * ex[i]; s[1] += p * ey[i]; s[2] += p * ez[i];
            m[0] += ex[i] * f[i * N + n]; m[1] += ey[i] * f[i * N + n]; m[2] += ez[i] * f[i * N + n];
          }
          for (int a = 0; a < 3; a++) { F[a][n] = -G * psi[n] * s[a]; u[a][n] = (m[a] + 0.5 * F[a][n]) / rho[n]; }
        }
    if (t == steps || (snap > 0 && t % snap == 0)) {
      char name[512];
      if (t == steps) snprintf(name, 512, "%s", out); else snprintf(name, 512, "%s.%ld", out, t);
      FILE *fp = fopen(name, "wb");
      fwrite(rho, 8, N, fp);
      for (int a = 0; a < 3; a++) fwrite(u[a], 8, N, fp);
      for (int a = 0; a < 3; a++) fwrite(F[a], 8, N, fp);
      fclose(fp);
      if (t == steps) break;
    }
#pragma omp parallel for collapse(2)
    for (int z = 0; z < Lz; z++)
      for (int y = 0; y < L; y++)
        for (int x = 0; x < L; x++) {
          long n = ((long)z * L + y) * L + x;
          double r = rho[n], ux = u[0][n], uy = u[1][n], uz = u[2][n], fx = F[0][n], fy = F[1][n], fz = F[2][n];
          double uu = ux * ux + uy * uy + uz * uz, uF = ux * fx + uy * fy + uz * fz;
          double feq[19], S[19];
          for (int i = 0; i < 19; i++) {
            double eu = ex[i] * ux + ey[i] * uy + ez[i] * uz, eF = ex[i] * fx + ey[i] * fy + ez[i] * fz;
            feq[i] = wq[i] * r * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * uu);
            S[i] = wq[i] * (3 * (eF - uF) + 9 * eu * eF);
          }
          for (int i = 0; i < 19; i++) {
            double post;
            if (taum > 0) {
              int j = opp[i];
              double fp = 0.5 * (f[i * N + n] + f[j * N + n]), fm = 0.5 * (f[i * N + n] - f[j * N + n]);
              double ep = 0.5 * (feq[i] + feq[j]), em = 0.5 * (feq[i] - feq[j]), Sp = 0.5 * (S[i] + S[j]), Sm = 0.5 * (S[i] - S[j]);
              post = f[i * N + n] - (fp - ep) * itau - (fm - em) / taum + (1 - 0.5 * itau) * Sp + (1 - 0.5 / taum) * Sm;
            } else
              post = f[i * N + n] - (f[i * N + n] - feq[i]) * itau + (1 - 0.5 * itau) * S[i];
            int xx = (x + ex[i] + L) % L, yy = (y + ey[i] + L) % L, zz = (z + ez[i] + Lz) % Lz;
            g[i * N + ((long)zz * L + yy) * L + xx] = post;
          }
        }
    double *tmp = f; f = g; g = tmp;
  }
  return 0;
}
