// Rays against a height field, only for the simulated robot. H: nx x ny heights, cell g, corner x0, y0.
// o: start of the rays, d: n directions of length one. out: distance, 0 if nothing is hit before `far`.
#include <vector>
#include <algorithm>
#include <cmath>
extern "C" void cast(const float* H, int nx, int ny, double g, double x0, double y0, const double* o, const float* d, long n,
                     double far, float* out) {
  const int B = 16;
  int bx = (nx + B - 1) / B, by = (ny + B - 1) / B;
  std::vector<float> top(bx * by, -1e9f);
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny; j++) { float& t = top[(i / B) * by + j / B]; t = std::max(t, H[i * ny + j]); }
  float highest = *std::max_element(top.begin(), top.end());
  auto height = [&](double x, double y) {
    double a = (x - x0) / g - .5, b = (y - y0) / g - .5;
    int i = std::min(std::max(int(std::floor(a)), 0), nx - 2), j = std::min(std::max(int(std::floor(b)), 0), ny - 2);
    double u = std::min(std::max(a - i, 0.), 1.), v = std::min(std::max(b - j, 0.), 1.);
    return H[i * ny + j] * (1 - u) * (1 - v) + H[(i + 1) * ny + j] * u * (1 - v) + H[i * ny + j + 1] * (1 - u) * v + H[(i + 1) * ny + j + 1] * u * v;
  };
  for (long k = 0; k < n; k++) {
    double dx = d[3 * k], dy = d[3 * k + 1], dz = d[3 * k + 2], flat = std::max(std::hypot(dx, dy), 1e-6), t = .05, before = 0;
    out[k] = 0;
    while (t < far) {
      double x = o[0] + t * dx, y = o[1] + t * dy, z = o[2] + t * dz;
      if (z > highest && dz >= 0) break;
      int i = int(std::floor((x - x0) / g)), j = int(std::floor((y - y0) / g));
      if (i < 0 || j < 0 || i >= nx || j >= ny) break;
      double step = .5 * g + .002 * t;
      if (z > top[(i / B) * by + j / B]) {  // above everything in this block: go to its border
        double ex = dx > 0 ? ((i / B + 1) * B * g + x0 - x) / dx : dx < 0 ? ((i / B) * B * g + x0 - x) / dx : 1e9;
        double ey = dy > 0 ? ((j / B + 1) * B * g + y0 - y) / dy : dy < 0 ? ((j / B) * B * g + y0 - y) / dy : 1e9;
        double ez = dz < 0 ? (top[(i / B) * by + j / B] - z) / dz : 1e9;
        step = std::max(step, std::min(std::min(ex, ey), ez) + 1e-4);
      } else if (z < height(x, y)) {
        double a = before, b = t;
        for (int q = 0; q < 8; q++) { double m = .5 * (a + b); (o[2] + m * dz < height(o[0] + m * dx, o[1] + m * dy) ? b : a) = m; }
        out[k] = .5 * (a + b);
        break;
      }
      before = t;
      t += step;
    }
    (void)flat;
  }
}
