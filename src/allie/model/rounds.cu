// Kernels that take positions one by one, an SM to a program: the backward pass of model.squarenet's gated rounds (fall; _net has
// the forward pass and its names), the move head's losses (judge), the board's encoder. The weights and a position's matrices are in
// shared memory, the weights' gradients in registers.
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEV static __device__ __forceinline__
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
#define ZERO(c) EACH(i_, sizeof(c) / 16) EACH(j_, 4) c[i_][j_] = 0.f

// Where matrices of 64 squares or channels a row begin in shared memory: weights U = up, D = down, W = near and far, X = inner;
// Y = y and, next to it, what comes along the edges, V = y W, M = y X, G = the output's gradient, the rest for now and then.
enum { U = 0, D = 16384, W = 24576, X = 32768, Y = 36864, V = 53248, M = 61440, G = 65536, P = 73728, Q = 81920, E = 90112 };
enum { COLS = 98304 };  // up to 99328: model.squarenet.SHARED
enum { S = 128, SY = 256, SM = 64 };                 // bytes a row: most, Y, X and M

DEV u32 pack(float lo, float hi) { u32 d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
DEV float half(u32 x, int hi) { return __uint_as_float(hi ? x & 0xffff0000u : x << 16); }
DEV float num(uint4 v, int i) { return half(i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w, i % 2); }
DEV float add(float x, int by) { return x + __shfl_xor_sync(~0u, x, by); }
DEV float sum(float x) { return add(add(add(add(add(x, 1), 2), 4), 8), 16); }
DEV float sigmoid(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return r;
}

template <bool TURN> DEV void load4(u32 *r, u32 p) {
  if (TURN) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p) : "memory");
  else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p) : "memory");
}
template <bool TURN> DEV void load2(u32 *r, u32 p) {
  if (TURN) asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(p) : "memory");
  else asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(p) : "memory");
}
DEV void mma(float *c, const u32 *a, const u32 *b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Of a product's 64 rows a warp has the m-th 16, of its columns the n-th half, J tiles of 8.
struct Warp { int lane, m, n; char *s; u32 base; };

// Where a row's 16-byte pieces go: in order, those of 8 rows that are loaded at once would be in the same banks.
DEV int turn(int stride, int row) { return stride == SM ? (row >> 1) & 3 : row & 7; }
DEV int place(int at, int stride, int row, int col) { return at + row * stride + (((col >> 3) ^ turn(stride, row)) << 4) + (col & 7) * 2; }

// c += A B over K. A: [rows x K] or, AT, stored [K x rows]; B: [K x columns] or, BT, [columns x K]; both from a column on.
struct At { u32 p; int c, q; };  // a lane's row, its piece is c ^ q
template <bool AT> DEV At at_a(Warp w, int a, int sa, int ca) {
  const int m = w.lane >> 3, r = w.lane & 7, x = m & 1, y = m >> 1, row = AT ? r + 8 * y : w.m * 16 + r + 8 * x;
  return {w.base + a + row * sa, ca / 8, turn(sa, row) ^ (AT ? w.m * 2 + x : y)};
}
template <int J, bool BT> DEV At at_b(Warp w, int b, int sb, int cb) {
  const int m = w.lane >> 3, r = w.lane & 7, x = m & 1, y = m >> 1, row = BT ? w.n * J * 8 + r + 8 * y : r + 8 * x;
  return {w.base + b + row * sb, cb / 8, turn(sb, row) ^ (BT ? x : (w.n * J) ^ y)};
}
template <bool AT> DEV void get_a(u32 *A, At p, int sa, int k) {
  load4<AT>(A, p.p + (AT ? 16 * k * sa : 0) + (((p.c + (AT ? 0 : 2 * k)) ^ p.q) << 4));
}
template <int J, bool BT> DEV void get_b(u32 *B, At p, int sb, int k, int n) {
  const u32 at = p.p + (BT ? 16 * n * sb : 16 * k * sb) + (((p.c + (BT ? 2 * k : 2 * n)) ^ p.q) << 4);
  if (J == 1) load2<!BT>(B, at);
  else load4<!BT>(B, at);
}
template <int J, bool BT> DEV void times(float (*c)[4], const u32 *A, At q, int sb, int k) {
  u32 B[4];
  EACH(n, (J + 1) / 2) {
    get_b<J, BT>(B, q, sb, k, n);
    mma(c[2 * n], A, B);
    if (J > 1) mma(c[2 * n + 1], A, B + 2);
  }
}
template <int J, int K, bool AT, bool BT> DEV void mul(float (*c)[4], Warp w, int a, int sa, int ca, int b, int sb, int cb) {
  const At p = at_a<AT>(w, a, sa, ca), q = at_b<J, BT>(w, b, sb, cb);
  EACH(k, K / 16) {
    u32 A[4];
    get_a<AT>(A, p, sa, k);
    times<J, BT>(c, A, q, sb, k);
  }
}
template <int J, int J2, int K, bool AT, bool BT, bool BT2>
DEV void mul_a(float (*c)[4], float (*c2)[4], Warp w, int a, int sa, int ca, int b, int sb, int cb, int b2, int sb2, int cb2) {  // one A
  const At p = at_a<AT>(w, a, sa, ca), q = at_b<J, BT>(w, b, sb, cb), q2 = at_b<J2, BT2>(w, b2, sb2, cb2);
  EACH(k, K / 16) {
    u32 A[4];
    get_a<AT>(A, p, sa, k);
    times<J, BT>(c, A, q, sb, k);
    times<J2, BT2>(c2, A, q2, sb2, k);
  }
}
template <int J, int K, bool AT, bool AT2, bool BT>
DEV void mul_b(float (*c)[4], float (*c2)[4], Warp w, int a, int sa, int ca, int a2, int sa2, int ca2, int b, int sb, int cb) {  // one B
  const At p = at_a<AT>(w, a, sa, ca), p2 = at_a<AT2>(w, a2, sa2, ca2), q = at_b<J, BT>(w, b, sb, cb);
  EACH(k, K / 16) {
    u32 A[4], A2[4], B[4];
    get_a<AT>(A, p, sa, k);
    get_a<AT2>(A2, p2, sa2, k);
    EACH(n, J / 2) {
      get_b<J, BT>(B, q, sb, k, n);
      EACH(i, 2) { mma(c[2 * n + i], A, B + 2 * i); mma(c2[2 * n + i], A2, B + 2 * i); }
    }
  }
}

// A tile's numbers in a thread: 2 columns of a row, and of the row 8 below.
DEV int row(Warp w) { return w.m * 16 + (w.lane >> 2); }
template <int J> DEV int col(Warp w, int n) { return (w.n * J + n) * 8 + (w.lane & 3) * 2; }
template <int J> DEV void put(Warp w, int at, int stride, int first, const float (*c)[4], float f = 1.f) {
  EACH(n, J) {
    char *p = w.s + place(at, stride, row(w), first + col<J>(w, n));
    EACH(i, 2) *(u32 *)(p + i * 8 * stride) = pack(c[n][2 * i] * f, c[n][2 * i + 1] * f);
  }
}
template <int J> DEV void out(Warp w, float *to, int stride, const float (*c)[4]) {
  EACH(n, J) EACH(i, 2) *(float2 *)(to + (row(w) + i * 8) * stride + col<J>(w, n)) = make_float2(c[n][2 * i], c[n][2 * i + 1]);
}

DEV void weights(Warp w, int tid, const u16 *from) {
  for (int i = tid; i < 4096; i += 256) *(u32 *)(w.s + place(U, S, i / 32, i % 32 * 2)) = ((const u32 *)(from + 2048))[i];
  for (int i = tid; i < 2048; i += 256) {
    *(u32 *)(w.s + place(D, S, i / 32, i % 32 * 2)) = ((const u32 *)(from + 10240))[i];
    *(u32 *)(w.s + place(W, S, i / 32, i % 32 * 2)) = ((const u32 *)(from + (i % 32 < 16 ? 14336 : 16384)))[i / 32 * 16 + i % 16];
  }
  for (int i = tid; i < 1024; i += 256) *(u32 *)(w.s + place(X, SM, i / 16, i % 16 * 2)) = ((const u32 *)from)[i];
}

// All threads' sums.
template <int N> DEV void totals(Warp w, int tid, int at, float *x) {
  float *sums = (float *)(w.s + at);
  EACH(i, N) {
    x[i] = sum(x[i]);
    if (w.lane == 0) sums[(tid >> 5) * N + i] = x[i];
  }
  __syncthreads();
  EACH(i, N) {
    x[i] = 0.f;
    EACH(k, 8) x[i] += sums[k * N + i];
  }
}

// A thread's 16 of a square's x to Y, normed; the scale.
DEV float unit(Warp w, int sq, int part, const uint4 *v) {
  float x[16], f = 0.f;
  EACH(i, 16) {
    x[i] = num(v[i / 8], i % 8);
    f += x[i] * x[i];
  }
  f = rsqrtf(add(add(f, 1), 2) * 0.015625f + 1.1920928955078125e-07f);
  EACH(i, 2) {
    u32 b[4];
    EACH(j, 4) b[j] = pack(x[i * 8 + j * 2] * f, x[i * 8 + j * 2 + 1] * f);
    *(uint4 *)(w.s + place(Y, SY, sq, part * 16 + i * 8)) = make_uint4(b[0], b[1], b[2], b[3]);
  }
  return f;
}

// Its gradient from Y's, at `from`, plus g.
DEV void ununit(Warp w, int sq, int part, int from, float f, const uint4 *g, uint4 *to) {
  float sum = 0.f;
  uint4 v[2], y[2];
  EACH(i, 2) {
    v[i] = *(const uint4 *)(w.s + place(from, S, sq, part * 16 + i * 8));
    y[i] = *(const uint4 *)(w.s + place(Y, SY, sq, part * 16 + i * 8));
    EACH(j, 8) sum += num(v[i], j) * num(y[i], j);
  }
  sum = add(add(sum, 1), 2) * 0.015625f;
  EACH(i, 2) {
    u32 b[4];
    EACH(j, 4) b[j] = pack((num(v[i], 2 * j) - num(y[i], 2 * j) * sum) * f + num(g[i], 2 * j), (num(v[i], 2 * j + 1) - num(y[i], 2 * j + 1) * sum) * f + num(g[i], 2 * j + 1));
    to[i] = make_uint4(b[0], b[1], b[2], b[3]);
  }
}

// From Y's first half V, M and the edges' weights k and l, p's and q's; what comes along them to Y's second half. e, o: their bits.
DEV void gather(Warp w, float (*k)[4], float (*l)[4], const u32 *e, const u32 *o) {
  __syncthreads();
  {
    float c[4][4], d[2][4];
    ZERO(c); ZERO(d);
    mul_a<4, 2, 64, false, false, false>(c, d, w, Y, SY, 0, W, S, 0, X, SM, 0);
    put<4>(w, V, S, 0, c);
    put<2>(w, M, SM, 0, d);
  }
  __syncthreads();
  EACH(n, 4) EACH(j, 4) k[n][j] = l[n][j] = 0.f;
  mul<4, 16, false, true>(k, w, V, S, 0, V, S, 32);
  mul<4, 16, false, true>(l, w, V, S, 16, V, S, 48);
  EACH(n, 4) EACH(j, 4) {
    const u32 bit = 1u << (n * 8 + j % 2);
    if (e[j / 2] & bit) k[n][j] = 2.f * sigmoid(k[n][j] * 0.25f); else k[n][j] = 0.f;
    if (o[j / 2] & bit) l[n][j] = 2.f * sigmoid(l[n][j] * 0.25f); else l[n][j] = 0.f;
  }
  put<4>(w, P, S, 0, k);
  put<4>(w, Q, S, 0, l);
  __syncthreads();
  float c[2][4], d[2][4];
  ZERO(c); ZERO(d);
  mul_b<2, 64, true, false, false>(c, d, w, P, S, 0, Q, S, 0, M, SM, 0);
  put<2>(w, Y, SY, 64, c, 0.5f);
  put<2>(w, Y, SY, 96, d, 0.5f);
  __syncthreads();
}

// g, xs [T x 64 x 64]: the output's gradients, the input; by [T x stride] its units' film; sees [kinds x T x 64], kinds: p's and q's;
// w_in: inner, up, down, near, far. Out: dx, dby and [programs x 18432], each one's sums: w_in's gradients. GAIN: first, what
// the stream gains of the output, top: normed by squares, times squeeze [64 x 32], normed by boards; from the gradients ge and go of its
// sums and differences [T x 32 x 32] to g's and, 2,048 more sums, squeeze's.
template <bool GAIN>
DEV void falls(
    char *s, const u16 *g_in, const u16 *xs, const u16 *by, const u64 *sees, const long long *kinds, const u16 *w_in,
    u16 *dx, u16 *dby, float *dw, int T, int stride, int size, const u16 *top, const u16 *ge, const u16 *go, const u16 *squeeze) {
  const int tid = threadIdx.x, sq = tid >> 2, part = tid & 3;
  const Warp w = {tid & 31, (tid >> 5) & 3, tid >> 7, s, (u32)__cvta_generic_to_shared(s)};
  const int r0 = row(w), end = min((int)(blockIdx.x + 1) * size, T);
  const u32 *e_in = (const u32 *)(sees + kinds[0] * T * 64) + r0 * 2 + w.n, *o_in = (const u32 *)(sees + kinds[1] * T * 64) + r0 * 2 + w.n;

  weights(w, tid, w_in);
  float dup[4][4], dup2[4][4], ddown[4][4], dends[4][4], dinner[2][4], dsqueeze[2][4];
  ZERO(dup); ZERO(dup2); ZERO(ddown); ZERO(dends); ZERO(dinner); ZERO(dsqueeze);
  const bool king = r0 & 4;
  const int twin = ((r0 >> 3) * 4 + (king ? 7 - (r0 & 7) : r0 & 7)) * 32;

  // a position's inputs, loaded during the one before
  uint4 xv[2], gv[2], tv[2];
  u32 eb[2], ob[2], film[4], ev[2][2], ov[2][2];
  const auto fetch = [&](u64 t) {
    if (GAIN) {
      EACH(i, 2) tv[i] = ((const uint4 *)(top + t * 4096 + sq * 64 + part * 16))[i];
      EACH(n, 2) EACH(i, 2) {  // a rank up is 4 squares on
        ev[n][i] = *(const u32 *)(ge + t * 1024 + twin + i * 128 + col<2>(w, n));
        ov[n][i] = *(const u32 *)(go + t * 1024 + twin + i * 128 + col<2>(w, n));
      }
    }
    EACH(i, 2) {
      xv[i] = ((const uint4 *)(xs + t * 4096 + sq * 64 + part * 16))[i];
      gv[i] = ((const uint4 *)(g_in + t * 4096 + sq * 64 + part * 16))[i];
      eb[i] = e_in[t * 128 + i * 16] >> (w.lane & 3) * 2;
      ob[i] = o_in[t * 128 + i * 16] >> (w.lane & 3) * 2;
    }
    EACH(n, 4) film[n] = *(const u32 *)(by + t * stride + col<4>(w, n));
  };
  if (blockIdx.x * size < end) fetch(blockIdx.x * size);
  for (int t = blockIdx.x * size; t < end; t++) {
    if (GAIN) {
      const float f = unit(w, sq, part, tv);
      *(uint4 *)(s + place(E, SM, sq, part * 8)) = ((const uint4 *)squeeze)[tid];
      __syncthreads();
      float u[2][4], d[2][4], b[4][4], m[3] = {0.f, 0.f, 0.f}, c[1] = {0.f};
      ZERO(u); ZERO(b);
      mul<2, 64, false, false>(u, w, Y, SY, 0, E, SM, 0);
      EACH(n, 2) EACH(j, 4) {
        const float x = half(ev[n][j / 2], j % 2), y = half(ov[n][j / 2], j % 2);
        d[n][j] = king ? x - y : x + y;
        m[0] += u[n][j];
        m[1] += u[n][j] * u[n][j];
        m[2] += d[n][j];
      }
      totals<3>(w, tid, COLS, m);
      EACH(i, 3) m[i] *= 0.00048828125f;
      const float f2 = rsqrtf(m[1] - m[0] * m[0] + 1e-5f);
      EACH(n, 2) EACH(j, 4) {
        u[n][j] = (u[n][j] - m[0]) * f2;
        c[0] += u[n][j] * d[n][j];
      }
      __syncthreads();
      totals<1>(w, tid, COLS, c);
      EACH(n, 2) EACH(j, 4) d[n][j] -= m[2] + u[n][j] * c[0] * 0.00048828125f;
      put<2>(w, M, SM, 0, d, f2);
      __syncthreads();
      mul<2, 64, true, false>(dsqueeze, w, Y, SY, 0, M, SM, 0);
      mul<4, 32, false, true>(b, w, M, SM, 0, E, SM, 0);
      put<4>(w, Q, S, 0, b);
      __syncthreads();
      uint4 g[2];
      ununit(w, sq, part, Q, f, gv, g);
      EACH(i, 2) gv[i] = g[i];
    }
    const float f = unit(w, sq, part, xv);
    EACH(i, 2) *(uint4 *)(s + place(G, S, sq, part * 16 + i * 8)) = gv[i];
    float k[4][4], l[4][4], dy[4][4], z[4][4], dv[2][4];
    gather(w, k, l, eb, ob);
    ZERO(dy); ZERO(z); ZERO(dv);
    {
      float h[4][4], g[4][4], ds[4][4];
      ZERO(h); ZERO(g);
      mul<4, 128, false, false>(h, w, Y, SY, 0, U, S, 0);
      mul<4, 64, false, true>(g, w, G, S, 0, D, S, 0);
      EACH(n, 4) {
        float sum[2] = {0.f, 0.f};
        EACH(j, 4) {
          const float m = 1.f + half(film[n], j % 2), x = h[n][j], q = x * x;
          const float z = sigmoid(x * (1.5957691216057308f + 0.07135481627260025f * q));  // model.board._gelu
          sum[j % 2] += x * z * g[n][j];
          h[n][j] = x * z * m;
          ds[n][j] = (z + x * z * (1.f - z) * (1.5957691216057308f + 0.21406444881780076f * q)) * g[n][j] * m;
        }
        EACH(j, 2) {
          const float x = add(add(add(sum[j], 4), 8), 16);
          if (w.lane < 4) ((float *)(s + COLS))[w.m * 64 + col<4>(w, n) + j] = x;
        }
      }
      put<4>(w, P, S, 0, h);
      put<4>(w, Q, S, 0, ds);
    }
    __syncthreads();
    if (w.lane < 4 && w.m == 0) {
      EACH(n, 4) {
        const float *c = (const float *)(s + COLS) + col<4>(w, n);
        *(u32 *)(dby + (u64)t * stride + col<4>(w, n)) = pack(c[0] + c[64] + c[128] + c[192], c[1] + c[65] + c[129] + c[193]);
      }
    }
    mul<4, 64, true, false>(ddown, w, P, S, 0, G, S, 0);
    mul_b<4, 64, true, true, false>(dup, dup2, w, Y, SY, 0, Y, SY, 64, Q, S, 0);
    {
      float c[4][4];  // the messages': p's, q's
      ZERO(c);
      mul_a<4, 4, 64, false, true, true>(dy, c, w, Q, S, 0, U, S, 0, U + 64 * S, S, 0);
      put<4>(w, E, S, 0, c, 0.5f);
    }
    __syncthreads();
    mul<4, 32, false, true>(z, w, M, SM, 0, E, S, 0);
    EACH(n, 4) EACH(j, 4) z[n][j] *= k[n][j] * (0.25f - k[n][j] * 0.125f);
    put<4>(w, P, S, 0, k);
    put<4>(w, Q, S, 0, z);
    ZERO(z);
    mul<4, 32, false, true>(z, w, E, S, 32, M, SM, 0);
    EACH(n, 4) EACH(j, 4) z[n][j] *= l[n][j] * (0.25f - l[n][j] * 0.125f);
    put<4>(w, Y, SY, 64, l);
    put<4>(w, G, S, 0, z);
    __syncthreads();
    // near's products' gradients and far's, p's in half of the warps, q's in the others
    const Warp o = {w.lane, w.m, 0, w.s, w.base};
    const int q = w.n ? G : Q, at = w.n * 16;
    float near[2][4], far[2][4];
    ZERO(near); ZERO(far);
    mul<2, 64, false, false>(dv, w, P, S, 0, E, S, 0);
    mul<2, 64, true, false>(dv, w, Y, SY, 64, E, S, 32);
    mul<2, 64, false, false>(near, o, q, S, 0, V, S, 32 + at);
    mul<2, 64, true, false>(far, o, q, S, 0, V, S, at);
    put<2>(w, M, SM, 0, dv);
    __syncthreads();
    put<2>(o, Y, SY, 64 + at, near);
    put<2>(o, Y, SY, 96 + at, far);
    uint4 g[2] = {gv[0], gv[1]};
    if (t + 1 < end) fetch(t + 1);
    __syncthreads();
    mul_a<4, 2, 64, true, false, false>(dends, dinner, w, Y, SY, 0, Y, SY, 64, M, SM, 0);
    mul<4, 64, false, true>(dy, w, Y, SY, 64, W, S, 0);
    mul<4, 32, false, true>(dy, w, M, SM, 0, X, SM, 0);
    put<4>(w, Q, S, 0, dy);
    __syncthreads();
    ununit(w, sq, part, Q, f, g, (uint4 *)(dx + (u64)t * 4096 + sq * 64 + part * 16));
  }
  dw += blockIdx.x * (GAIN ? 20480 : 18432);
  out<2>(w, dw, 32, dinner);
  out<4>(w, dw + 2048, 64, dup);
  out<4>(w, dw + 6144, 64, dup2);
  out<4>(w, dw + 10240, 64, ddown);
  out<4>(w, dw + 14336 + w.n * (2048 - 32), 32, dends);  // near's, then far's
  if (GAIN) out<2>(w, dw + 18432, 32, dsqueeze);
}
extern "C" __global__ __launch_bounds__(256, 1) void fall(
    const u16 *g_in, const u16 *xs, const u16 *by, const u64 *sees, const long long *kinds, const u16 *w_in, u16 *dx, u16 *dby, float *dw,
    int T, int stride, int size) {
  extern __shared__ __align__(16) char s[];
  falls<false>(s, g_in, xs, by, sees, kinds, w_in, dx, dby, dw, T, stride, size, nullptr, nullptr, nullptr, nullptr);
}
extern "C" __global__ __launch_bounds__(256, 1) void fall_gain(
    const u16 *g_in, const u16 *xs, const u16 *by, const u64 *sees, const long long *kinds, const u16 *w_in, u16 *dx, u16 *dby, float *dw,
    int T, int stride, int size, const u16 *top, const u16 *ge, const u16 *go, const u16 *squeeze) {
  extern __shared__ __align__(16) char s[];
  falls<true>(s, g_in, xs, by, sees, kinds, w_in, dx, dby, dw, T, stride, size, top, ge, go, squeeze);
}

DEV float gelu(float x) { return x * sigmoid(x * (1.5957691216057308f + 0.07135481627260025f * x * x)); }  // model.board._gelu
DEV float exp2(float x) { float e; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x)); return e; }
DEV float cap(float x) { return 23.f * sigmoid((x + 5.f) * 0.13333333f); }  // model.losses._cap

// model.squarehead._judge, its x normed, its names. In shared memory: U = out, Y = x normed, V = a, G = b, P = d, then x's gradient,
// Q = da, E = db, X = the logits, M = their gradients. A thread has 16 pairs of squares, as of a product, and at most one of the
// 66 other logits.
extern "C" __global__ __launch_bounds__(256, 1) void judge(
    const u16 *z_in, const u16 *xs, const u16 *by, const int *home, const u16 *w_in, const int *y_in, const int *time_in,
    const int *wdl_in, const float *weigh, float *nll, u16 *dz, u16 *dx, u16 *dby, float *dw, int T, int stride, int size) {
  extern __shared__ __align__(16) char s[];
  const int tid = threadIdx.x, sq = tid >> 2, part = tid & 3;
  const Warp w = {tid & 31, (tid >> 5) & 3, tid >> 7, s, (u32)__cvta_generic_to_shared(s)};
  const int warp = tid >> 5, other = tid < 63 ? 1982 + tid : tid >= 64 && tid < 67 ? 1981 + tid : -1;
  const u16 *logit = (const u16 *)(s + X);
  u16 *dlogit = (u16 *)(s + M);
  float *cols = (float *)(s + COLS);
  const auto bf = [](u16 x) { return __uint_as_float((u32)x << 16); };
  const auto slope = [](float v) { return v * (1.f - v * 0.043478261f) * 0.13333333f; };  // model.losses._cap_grad

  for (int i = tid; i < 4096; i += 256) *(u32 *)(s + place(U, SY, i / 64, i % 64 * 2)) = ((const u32 *)w_in)[i];
  for (int i = tid; i < 2048; i += 256) dlogit[i] = 0;
  int first[4][4];  // a pair's first move, -1 for none, 4096 more for five
  EACH(n, 4) EACH(j, 4) first[n][j] = home[(row(w) + j / 2 * 8) * 64 + col<4>(w, n) + j % 2];
  float sa[4][4], sb[4][4];
  ZERO(sa); ZERO(sb);

  uint4 xv[2], zv;
  u32 gate[4];
  int y, yt;
  const auto fetch = [&](u64 t) {
    EACH(i, 2) xv[i] = ((const uint4 *)(xs + t * 4096 + sq * 64 + part * 16))[i];
    zv = *(const uint4 *)(z_in + t * stride + tid * 8);
    EACH(n, 4) gate[n] = *(const u32 *)(by + t * 64 + col<4>(w, n));
    y = y_in[t];
    yt = tid < 64 ? time_in[t] + 1982 : wdl_in[t] + 2045;
  };
  if (blockIdx.x * size < T) fetch(blockIdx.x * size);
  const int end = min((int)(blockIdx.x + 1) * size, T);
  for (int t = blockIdx.x * size; t < end; t++) {
    const float f = unit(w, sq, part, xv);
    *(uint4 *)(s + X + tid * 16) = zv;
    __syncthreads();
    float a0[4][4], g[4][2], v1 = 0.f, e1 = 0.f;
    EACH(n, 4) EACH(j, 2) g[n][j] = (1.f + half(gate[n], j)) * 0.125f;
    {
      float b[4][4], a[4][4];
      ZERO(a0); ZERO(b);
      mul_a<4, 4, 64, false, false, false>(a0, b, w, Y, SY, 0, U, SY, 0, U, SY, 64);
      EACH(n, 4) EACH(j, 4) a[n][j] = a0[n][j] * g[n][j % 2];
      put<4>(w, V, S, 0, a);
      put<4>(w, G, S, 0, b);
    }
    if (warp < 3) {
      if (other >= 0) {
        v1 = cap(bf(logit[other]));
        e1 = exp2(v1 * 1.4426950408889634f);
      }
      const float x = sum(e1);
      if (w.lane == 0) cols[16 + warp] = x;
    }
    __syncthreads();
    float z[4][4], v[4][4], e[4][4], all = 0.f, mine = 0.f;
    ZERO(z);
    mul<4, 64, false, true>(z, w, V, S, 0, G, S, 0);
    EACH(n, 4) EACH(j, 4) {
      const int m = first[n][j] & 4095;
      v[n][j] = e[n][j] = 0.f;
      if (first[n][j] >= 0) {
        v[n][j] = cap(z[n][j] + bf(logit[10 + m]));
        e[n][j] = exp2(v[n][j] * 1.4426950408889634f);
        all += e[n][j];
        if (m == y) mine = v[n][j];
        if (first[n][j] >= 4096) EACH(k, 4) {
          const float u = cap(z[n][j] + bf(logit[11 + m + k]));
          all += exp2(u * 1.4426950408889634f);
          if (m + 1 + k == y) mine = u;
        }
      }
    }
    all = sum(all);
    mine = sum(mine);
    if (w.lane == 0) { cols[warp] = all; cols[8 + warp] = mine; }
    __syncthreads();
    all = mine = 0.f;
    EACH(i, 8) { all += cols[i]; mine += cols[8 + i]; }
    const float part_of = 1.f / all, wm = y >= 0 ? weigh[0] : 0.f;
    if (tid == 0) nll[t * 3] = y >= 0 ? logf(all) - mine : 0.f;
    EACH(n, 4) EACH(j, 4) {
      const int m = first[n][j] & 4095;
      float d = 0.f;
      if (first[n][j] >= 0) {
        d = (e[n][j] * part_of - (m == y)) * slope(v[n][j]) * wm;
        dlogit[10 + m] = pack(d, 0.f);
        if (first[n][j] >= 4096) EACH(k, 4) {
          const float u = cap(z[n][j] + bf(logit[11 + m + k]));
          const float c = (exp2(u * 1.4426950408889634f) * part_of - (m + 1 + k == y)) * slope(u) * wm;
          dlogit[11 + m + k] = pack(c, 0.f);
          d += c;
        }
      }
      z[n][j] = d;
    }
    put<4>(w, P, S, 0, z);
    if (warp < 3) {  // think time in the first two warps, the result in the third
      const float total = warp < 2 ? cols[16] + cols[17] : cols[18];
      const bool ok = yt >= (warp < 2 ? 1982 : 2045);
      if (other >= 0) dlogit[other] = pack(ok ? (e1 / total - (other == yt)) * slope(v1) * weigh[warp < 2 ? 1 : 2] : 0.f, 0.f);
      if (ok ? other == yt : w.lane == 0 && warp != 1) nll[t * 3 + (warp < 2 ? 1 : 2)] = ok ? logf(total) - v1 : 0.f;
    }
    __syncthreads();
    {
      float da[4][4], db[4][4];
      ZERO(da); ZERO(db);
      mul<4, 64, false, false>(da, w, P, S, 0, G, S, 0);
      mul<4, 64, true, false>(db, w, P, S, 0, V, S, 0);
      EACH(n, 4) EACH(j, 2) {
        const float x = add(add(add(da[n][j] * a0[n][j] + da[n][j + 2] * a0[n][j + 2], 4), 8), 16);
        if (w.lane < 4) cols[w.m * 64 + col<4>(w, n) + j] = x;
        da[n][j] *= g[n][j];
        da[n][j + 2] *= g[n][j];
      }
      put<4>(w, Q, S, 0, da);
      put<4>(w, E, S, 0, db);
    }
    *(uint4 *)(dz + (u64)t * 2048 + tid * 8) = *(const uint4 *)(s + M + tid * 16);
    if (t + 1 < end) fetch(t + 1);
    __syncthreads();
    if (w.lane < 4 && w.m == 0) EACH(n, 4) {
      const float *c = cols + col<4>(w, n);
      *(u32 *)(dby + (u64)t * 64 + col<4>(w, n)) = pack((c[0] + c[64] + c[128] + c[192]) * 0.125f, (c[1] + c[65] + c[129] + c[193]) * 0.125f);
    }
    mul_a<4, 4, 64, true, false, false>(sa, sb, w, Y, SY, 0, Q, S, 0, E, S, 0);
    ZERO(z);
    mul<4, 64, false, true>(z, w, Q, S, 0, U, SY, 0);
    mul<4, 64, false, true>(z, w, E, S, 0, U, SY, 64);
    put<4>(w, P, S, 0, z);
    __syncthreads();
    const uint4 none[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    ununit(w, sq, part, P, f, none, (uint4 *)(dx + (u64)t * 4096 + sq * 64 + part * 16));
  }
  dw += blockIdx.x * 8192;
  out<4>(w, dw, 128, sa);
  out<4>(w, dw + 64, 128, sb);
}

// The board encoder, model.board._encode: planes W1, gelu, W2, normed. Its shared memory: W1, W2, the planes, then two more matrices of
// 64 channels, one of 16, sums or bitboards of the men, 16 bitboards a square.
enum { W1 = 0, W2 = 8192, PLANES = 12288, HIGH = 20480, BACK = 28672, LOW = 36864, SUMS = 40960, SETS = 41088 };  // to 49280: model.board.SHARED

// A thread's 16 planes of a square, as model.board._planes has them: how many men of a code are in one of its sets, whose order is
// the square itself, where a black pawn, a white one, a knight and a king could attack it from, none; then every position's
// d, o, d | o, s, D, O, D | O and t.
struct Planes { u32 rule[16]; u64 line; };  // set, code, scale in eighths; of the rank, file or diagonal it looks along
DEV u64 turned(u64 x) { return (u64)__brev((u32)x) << 32 | __brev((u32)(x >> 32)); }
DEV u64 other(u64 x, int by) {
  return (u64)__shfl_xor_sync(~0u, (u32)(x >> 32), by) << 32 | __shfl_xor_sync(~0u, (u32)x, by);
}
DEV Planes rules(Warp w, const long long *table, int sq, int part) {
  Planes p;
  u64 sets[6] = {1ull << sq, (u64)table[4608 + 7 * 64 + sq], (u64)table[4608 + 64 + sq], (u64)table[4608 + 128 + sq], (u64)table[4608 + 384 + sq], 0};
  EACH(i, 6) ((u64 *)(w.s + SETS))[sq * 16 + i] = sets[i];
  EACH(i, 16) {
    const int n = part * 16 + i;
    int set = 5, uses = 0;
    EACH(k, 6) uses |= (int)(table[4096 + 64 * k + n] & 1) << k;
    EACH(k, 5) if (set == 5 && (u64)table[sq * 64 + n] == sets[k]) set = k;
    if (uses) set = uses == 1 ? 8 : uses == 2 ? 9 : uses == 3 ? 10 : uses == 16 ? 11 : uses == 4 ? 12 : uses == 8 ? 13 : uses == 12 ? 14 : 15;
    p.rule[i] = set | max((int)table[4480 + n], 0) << 8 | (int)table[4544 + n] << 16;
  }
  p.line = 0;
  const int x = sq & 7, y = sq >> 3;
  for (int k = -7; k < 8; k++) {
    const int a = x + (part == 1 ? 0 : k), b = y + (part == 0 ? 0 : part == 3 ? -k : k);
    if (k && a >= 0 && a < 8 && b >= 0 && b < 8) p.line |= 1ull << (b * 8 + a);
  }
  return p;
}
// The planes to shared memory; what the square's piece attacks.
DEV u64 planes(const Planes &p, Warp w, int tid, const unsigned char *state, const unsigned char *moved, const long long *table) {
  const int sq = tid >> 2, part = tid & 3, warp = tid >> 5, low = state[w.lane], high = state[32 + w.lane], code = state[sq];
  u64 *men = (u64 *)(w.s + SUMS), *sets = (u64 *)(w.s + SETS) + sq * 16;
  EACH(i, 2) {
    const u32 c = warp * 2 + i, h = __ballot_sync(~0u, high == c), l = __ballot_sync(~0u, low == c);
    if (w.lane == 0) men[c] = (u64)h << 32 | l;
  }
  __syncthreads();
  const u64 twice = 2ull << sq, back = turned(1ull << sq) << 1;
  const auto seen = [&](u64 men, u64 &o, u64 &d) {  // each of a square's threads looks both ways along a line
    const u64 m = men & p.line;
    u64 x = ((m - twice) ^ turned(turned(m) - back)) & p.line;
    x |= other(x, 1);
    const u64 y = other(x, 2);
    o = part < 2 ? x : y;
    d = part < 2 ? y : x;
  };
  u64 o, d, o2, d2;
  const u64 full = ~men[0];
  seen(full, o, d);
  seen(full & ~(o | d), o2, d2);
  o2 &= ~o;
  d2 &= ~d;
  const int kind = code ? (code - 1) % 6 : 0;
  const bool bishop = kind == 2 || kind == 4, rook = kind == 3 || kind == 4;
  const u64 s = table[4608 + code * 64 + sq] | (bishop ? d : 0) | (rook ? o : 0), t = (bishop ? d2 : 0) | (rook ? o2 : 0);
  const u64 a = part == 0 ? d : part == 1 ? d | o : part == 2 ? d2 : d2 | o2, b = part == 0 ? o : part == 1 ? s : part == 2 ? o2 : t;
  *(uint4 *)(sets + 8 + part * 2) = make_uint4((u32)a, (u32)(a >> 32), (u32)b, (u32)(b >> 32));
  const u32 last = part == 3 ? *(const u16 *)(moved + sq * 2) : 0;
  __syncthreads();
  EACH(i, 2) {
    u32 c[4];
    EACH(j, 4) {
      float x[2];
      EACH(k, 2) {
        const u32 r = p.rule[i * 8 + j * 2 + k];
        x[k] = __popcll(sets[r & 255] & men[r >> 8 & 255]) * (r >> 16) * 0.125f;
      }
      if (i == 1 && j == 3 && part == 3) { x[0] = last & 255; x[1] = last >> 8; }
      c[j] = pack(x[0], x[1]);
    }
    *(uint4 *)(w.s + place(PLANES, S, sq, part * 16 + i * 8)) = make_uint4(c[0], c[1], c[2], c[3]);
  }
  __syncthreads();
  return s;
}
DEV void encoder(Warp w, int tid, const u16 *from) {  // W1 [64 x 64], W2 [64 x 16]
  for (int i = tid; i < 2048; i += 256) *(u32 *)(w.s + place(W1, S, i / 32, i % 32 * 2)) = ((const u32 *)from)[i];
  for (int i = tid; i < 512; i += 256) *(u32 *)(w.s + place(W2, SM, i / 8, i % 8 * 2)) = ((const u32 *)(from + 4096))[i];
}
extern "C" __global__ __launch_bounds__(256, 2) void encode(
    const unsigned char *states, const unsigned char *moved, const long long *table, const u16 *w_in, u16 *out_, u64 *sees, int T,
    int stride, int size) {
  extern __shared__ __align__(16) char s[];
  const int tid = threadIdx.x, sq = tid >> 2, part = tid & 3;
  const Warp w = {tid & 31, (tid >> 5) & 3, tid >> 7, s, (u32)__cvta_generic_to_shared(s)};
  const Planes p = rules(w, table, sq, part);
  encoder(w, tid, w_in);
  __syncthreads();
  for (u64 t = blockIdx.x * size; t < min((int)(blockIdx.x + 1) * size, T); t++) {
    const u64 a = planes(p, w, tid, states + t * stride, moved + t * 128, table);
    if (part == 0) sees[t * 64 + sq] = a;
    float h[4][4], y[1][4], m[2] = {0.f, 0.f};
    ZERO(h);
    mul<4, 64, false, false>(h, w, PLANES, S, 0, W1, S, 0);
    EACH(n, 4) EACH(j, 4) h[n][j] = gelu(h[n][j]);
    put<4>(w, HIGH, S, 0, h);
    __syncthreads();
    ZERO(y);
    mul<1, 64, false, false>(y, w, HIGH, S, 0, W2, SM, 0);
    EACH(j, 4) { m[0] += y[0][j]; m[1] += y[0][j] * y[0][j]; }
    totals<2>(w, tid, SUMS, m);
    m[0] *= 0.0009765625f;
    const float f = rsqrtf(m[1] * 0.0009765625f - m[0] * m[0] + 1e-5f);
    EACH(j, 4) out_[(t * 16 + col<1>(w, 0) + j % 2) * 64 + row(w) + j / 2 * 8] = pack((y[0][j] - m[0]) * f, 0.f);
    __syncthreads();
  }
}

// W1's and W2's gradients from out's, g_in: [programs x 5120] sums
extern "C" __global__ __launch_bounds__(256, 2) void encode_grad(
    const u16 *g_in, const unsigned char *states, const unsigned char *moved, const long long *table, const u16 *w_in, float *dw, int T,
    int stride, int size) {
  extern __shared__ __align__(16) char s[];
  const int tid = threadIdx.x, sq = tid >> 2, part = tid & 3;
  const Warp w = {tid & 31, (tid >> 5) & 3, tid >> 7, s, (u32)__cvta_generic_to_shared(s)};
  const Planes p = rules(w, table, sq, part);
  encoder(w, tid, w_in);
  float d1[4][4], d2[1][4];
  ZERO(d1); ZERO(d2);
  __syncthreads();
  for (u64 t = blockIdx.x * size; t < min((int)(blockIdx.x + 1) * size, T); t++) {
    planes(p, w, tid, states + t * stride, moved + t * 128, table);
    float h[4][4], d[4][4], y[1][4], g[1][4], m[3] = {0.f, 0.f, 0.f}, c[1] = {0.f};
    ZERO(h);
    mul<4, 64, false, false>(h, w, PLANES, S, 0, W1, S, 0);
    EACH(n, 4) EACH(j, 4) {
      const float x = h[n][j], q = x * x, z = sigmoid(x * (1.5957691216057308f + 0.07135481627260025f * q));
      h[n][j] = x * z;
      d[n][j] = z + x * z * (1.f - z) * (1.5957691216057308f + 0.21406444881780076f * q);
    }
    put<4>(w, HIGH, S, 0, h);
    EACH(j, 4) g[0][j] = half(g_in[(t * 16 + col<1>(w, 0) + j % 2) * 64 + row(w) + j / 2 * 8], 0);
    __syncthreads();
    ZERO(y);
    mul<1, 64, false, false>(y, w, HIGH, S, 0, W2, SM, 0);
    EACH(j, 4) { m[0] += y[0][j]; m[1] += y[0][j] * y[0][j]; m[2] += g[0][j]; }
    totals<3>(w, tid, SUMS, m);
    EACH(i, 3) m[i] *= 0.0009765625f;
    const float f = rsqrtf(m[1] - m[0] * m[0] + 1e-5f);
    EACH(j, 4) { y[0][j] = (y[0][j] - m[0]) * f; c[0] += y[0][j] * g[0][j]; }
    __syncthreads();
    totals<1>(w, tid, SUMS, c);
    EACH(j, 4) g[0][j] -= m[2] + y[0][j] * c[0] * 0.0009765625f;
    put<1>(w, LOW, SM, 0, g, f);
    __syncthreads();
    mul<1, 64, true, false>(d2, w, HIGH, S, 0, LOW, SM, 0);
    ZERO(h);
    mul<4, 16, false, true>(h, w, LOW, SM, 0, W2, SM, 0);
    EACH(n, 4) EACH(j, 4) h[n][j] *= d[n][j];
    put<4>(w, BACK, S, 0, h);
    __syncthreads();
    mul<4, 64, true, false>(d1, w, PLANES, S, 0, BACK, S, 0);
    __syncthreads();
  }
  dw += blockIdx.x * 5120;
  out<4>(w, dw, 64, d1);
  out<1>(w, dw + 4096, 16, d2);
}

