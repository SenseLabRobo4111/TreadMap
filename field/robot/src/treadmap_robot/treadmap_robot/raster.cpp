// Depth map -> height map in level axes, the same code as in the simulation and in the offline test of the paper.
// ground.py builds it at the first start: g++ -O3 -march=native -shared -fPIC. Without a compiler, numpy does the same.
#include <vector>
#include <algorithm>
#include <cmath>
extern "C" {
// Points of a depth map. D: h x w depths in metres (0 or nan = none). k: fx fy cx cy. T: 3 x 4, camera to level axes.
// jump: neighbours on one surface differ by less than this share. A pixel that differs from both neighbours left and
// right, or above and below, hangs between two surfaces and is left out. up: points between a pixel and the one above
// it on the same surface. Returns the number of points written to P (x, y, z each, at most cap).
long points(const float* D, int h, int w, const double* k, const double* T, double zmin, double zmax, double jump, int up,
            double x0, double x1, double y0, double y1, float* P, long cap) {
  std::vector<unsigned char> ok(h * w, 0);
  const double J = 1 + jump;
  long n = 0;
  auto good = [&](float a) { return a > 0.05f && a < 1e4f; };
  auto far = [&](float a, float b) { return good(b) && (a > b * J || b > a * J); };
  for (int v = 0; v < h; v++)
    for (int u = 0; u < w; u++) {
      float z = D[v * w + u];
      if (!good(z)) continue;
      bool l = u > 0 && far(z, D[v * w + u - 1]), r = u < w - 1 && far(z, D[v * w + u + 1]);
      bool a = v > 0 && far(z, D[(v - 1) * w + u]), b = v < h - 1 && far(z, D[(v + 1) * w + u]);
      if ((l && r) || (a && b)) continue;
      ok[v * w + u] = 1;
    }
  for (int v = 0; v < h; v++)
    for (int u = 0; u < w; u++) {
      if (!ok[v * w + u]) continue;
      double z = D[v * w + u], zu = 0;
      bool link = false;
      if (v > 0 && ok[(v - 1) * w + u]) { zu = D[(v - 1) * w + u]; link = !(z > zu * J || zu > z * J); }
      int m = link ? up : 1;
      for (int q = 0; q < m; q++) {
        double t = double(q) / up, zz = q ? 1. / ((1 - t) / z + t / zu) : z;
        if (zz < zmin || zz > zmax) continue;
        double X = (u + .5 - k[2]) / k[0] * zz, Y = (v - t + .5 - k[3]) / k[1] * zz;
        double a = T[0] * X + T[1] * Y + T[2] * zz + T[3];
        if (a < x0 || a >= x1) continue;
        double b = T[4] * X + T[5] * Y + T[6] * zz + T[7];
        if (b < y0 || b >= y1) continue;
        double c = T[8] * X + T[9] * Y + T[10] * zz + T[11];
        if (n >= cap) return -n;
        P[3 * n] = a; P[3 * n + 1] = b; P[3 * n + 2] = c; n++;
      }
    }
  return n;
}
// Middle height of the points in every cell, nan where there is none. tall: what is higher than this above the low
// ground around a cell is left out (sky, branches).
void cells(const float* P, long n, double g, int nx, int ny, double tall, float* mid) {
  std::vector<int> c(n);
  std::vector<long> s(nx * ny + 1, 0);
  for (long i = 0; i < n; i++) {
    int a = int(P[3 * i] / g), b = int(P[3 * i + 1] / g);
    c[i] = (P[3 * i] < 0 || P[3 * i + 1] < 0 || a >= nx || b >= ny) ? -1 : a * ny + b;
    if (c[i] >= 0) s[c[i] + 1]++;
  }
  for (int i = 0; i < nx * ny; i++) s[i + 1] += s[i];
  std::vector<float> z(s[nx * ny]);
  std::vector<long> p(s.begin(), s.end() - 1);
  for (long i = 0; i < n; i++) if (c[i] >= 0) z[p[c[i]]++] = P[3 * i + 2];
  const float NA = std::nanf("");
  std::vector<float> lo(nx * ny, NA), ref(nx * ny, NA);
  for (int i = 0; i < nx * ny; i++) {
    long m = s[i + 1] - s[i];
    if (m < 1) continue;
    std::sort(z.begin() + s[i], z.begin() + s[i + 1]);
    lo[i] = z[s[i] + long(.05 * (m - 1))];
  }
  const int R = 3;
  for (int a = 0; a < nx; a++)
    for (int b = 0; b < ny; b++) {
      float q = 1e9;
      for (int i = std::max(0, a - R); i <= std::min(nx - 1, a + R); i++)
        for (int j = std::max(0, b - R); j <= std::min(ny - 1, b + R); j++) if (lo[i * ny + j] < q) q = lo[i * ny + j];
      ref[a * ny + b] = q;
    }
  for (int i = 0; i < nx * ny; i++) {
    mid[i] = NA;
    if (s[i + 1] - s[i] < 1) continue;
    auto b = z.begin() + s[i], e = std::upper_bound(b, z.begin() + s[i + 1], float(ref[i] + tall));
    if (e - b >= 1) mid[i] = b[(e - b - 1) / 2];
  }
}
}
