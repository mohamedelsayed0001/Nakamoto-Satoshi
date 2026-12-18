"""Secure aggregation (SA) for CA2FL: LightSecAgg (buffered asynchronous form, BASecAgg) and Buffalo.

Executed inside the simulator's namespace after ../ca2fl_stress_test/stress_mixins.py (run_secagg.py does that), so
it can use Server, Client, Approach, state_bytes, torch, np, time, heapq and the stress-test mixins QueuedServer,
TimedClient and BaseTimer. Neither the simulator nor the approach notebooks are changed.

Four secure approaches are defined here, two per CA2FL variant:

  ca2fl_client_cache_lsa   client-side caches + LightSecAgg   clients upload masked y_i = Delta_i - h_i
  ca2fl_client_cache_buffalo   client-side caches + Buffalo   clients upload an RLWE encryption of y_i
  ca2fl_lsa                server-side cache + LightSecAgg    see "server-side cache under SA" below
  ca2fl_buffalo            server-side cache + Buffalo

What is real and what is simulated
----------------------------------
* Everything the SERVER does is done for real and timed (it drives the simulated clock, as in the stress test):
  adding the masked / encrypted uploads, computing the MDS (Lagrange) decoding coefficients for the set of users
  that answered, decoding the aggregate mask, reconstructing the Shamir-shared JL key, JL decryption (modular
  exponentiation with gmpy2), RLWE decryption (negacyclic polynomial product), unmasking, dequantisation and the
  CA2FL step.
* What CLIENTS do on their own model is done for real per update: stochastic quantisation, mask generation and
  masking (LightSecAgg), RLWE encryption (Buffalo). This is measured as client upload preparation, as in the
  stress test.
* The expensive per-update client cryptography that does not touch the model values (LightSecAgg: encoding the mask
  into N shares; Buffalo: JL encryption of the RLWE key, Shamir sharing of the JL key) is MEASURED ONCE per run on
  this machine (microbenchmark, one CPU thread) and charged to every client update in the simulated clock, scaled
  like local training (x device_slowdown / device speed), together with the extra upload bytes at the client's
  upload speed. Running it for every one of ~40,000 updates would take many hours of wall time.
* What OTHER parties send to the server during recovery (the U aggregated encoded-mask shares of LightSecAgg, the
  t aggregated key shares of Buffalo's assistants) is computed exactly, using linearity (the sum of the shares of
  the buffered masks equals the share of the sum of those masks), outside the server's timed work. Their network
  time is part of the clock: the server waits until the U-th (LightSecAgg) or t-th (Buffalo) answer arrives,
  given every party's upload speed (with per-aggregation jitter).
* Buffalo's JL ciphertexts are built from a pool of precomputed key powers F(tau_i)^sk, so a client update costs a
  multiplication instead of 17 modular exponentiations in WALL time (the clock is charged the measured real cost).
  The server's decryption is not affected: it still exponentiates with the reconstructed aggregate key.
* Every aggregation is checked: the decoded sum must equal the sum of the clients' quantised plaintext vectors
  exactly (`sa_mismatch` counts violations).
* A client never protects a non-finite update (NaN or inf from diverged local training): the server could not see
  or filter it under SA, and NaN cannot be quantised. The client-cache client uploads y_i = 0 and keeps its cache
  (CachingClient in approaches/ca2fl_client_cache.ipynb); the server-cache client uploads Delta_i = 0. Each such
  upload is counted in `sa_nonfinite`.

Server-side cache under SA
--------------------------
Original CA2FL needs, per buffer, sum_{i in S} (Delta_i - h_i) and h = mean of all caches. Under SA the server never
sees Delta_i, so it cannot keep h_i. It CAN keep every client's last MASKED (or encrypted) upload and ask for the
aggregate of (new mask - old mask) over the buffer: the masks are linear and, in LightSecAgg, every user keeps the
encoded shares of every other user's LATEST mask (not only of masks in flight); in Buffalo every assistant keeps its
share of every client's latest JL key, and the server keeps every client's latest RLWE ciphertext and JL-encrypted
key. Then sum (masked_new - masked_old) - sum (mask_new - mask_old) = sum (q(Delta_new) - q(Delta_old)), which gives
the calibration and the incremental update h += sum / N. (Algorithm 2 of CA2FL recomputes h from all N caches; that
is impossible on masked caches without unmasking all N of them, so the secure version uses the incremental form,
which gives the same h.) When a client appears twice in one buffer, h needs a second recovery over the unique
clients.
"""
import hashlib, math, random as _random

try:
    import gmpy2
    _mpz, _powmod, _invert, _next_prime = gmpy2.mpz, gmpy2.powmod, gmpy2.invert, gmpy2.next_prime
    HAVE_GMPY2 = True
except ImportError:                                           # pure Python fallback (much slower)
    HAVE_GMPY2 = False
    _mpz = int
    def _powmod(b, e, m): return pow(b, e, m)
    def _invert(a, m): return pow(a, -1, m)
    def _next_prime(n):
        from sympy import nextprime
        return nextprime(n)

SA_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # for simulated OTHER parties only

# ============================================================================
# Quantisation (shared by both protocols): stochastic rounding of c * x, unbiased (BASecAgg eq. 10-11)
# ============================================================================
QUANT_SCALE = 2 ** 12          # c_l: resolution 2.4e-4
QUANT_BOUND = 100.0            # |x| clipped here so that a sum of up to 10 terms cannot wrap around the field


def float_keys(model):
    return [k for k, v in model.items() if torch.is_floating_point(v)]


def flatten(dct, keys):
    return torch.cat([dct[k].reshape(-1).float().cpu() for k in keys])


def unflatten(vec, like, keys):
    out, i = {}, 0
    for k, v in like.items():
        if k in keys:
            n = v.numel()
            out[k] = vec[i:i + n].view_as(v).to(v.dtype)
            i += n
    return out


def quantize(x, gen):
    """float tensor -> signed int64 numpy array of round_stochastic(c * x); returns (q, number of clipped values)."""
    v = x.double() * QUANT_SCALE
    clipped = int((v.abs() > QUANT_BOUND * QUANT_SCALE).sum())
    v = v.clamp(-QUANT_BOUND * QUANT_SCALE, QUANT_BOUND * QUANT_SCALE)
    f = torch.floor(v)
    q = f + (torch.rand(v.shape, generator=gen, dtype=torch.float64) < (v - f)).double()
    return q.long().numpy(), clipped


# ============================================================================
# Modular helpers (prime field F_P, P < 2^24 so products fit int64 and chunked float64 BLAS is exact)
# ============================================================================
FIELD_P = 16777213             # largest prime below 2^24
_CHUNK = int(2 ** 53 // ((FIELD_P - 1) ** 2))          # inner-dimension chunk for exact float64 matmul (= 32)


def prod_mod(a, axis=-1):
    """Product mod P along an axis by pairwise reduction (int64)."""
    a = np.moveaxis(np.asarray(a, dtype=np.int64), axis, -1)
    while a.shape[-1] > 1:
        if a.shape[-1] % 2:
            a = np.concatenate([a, np.ones(a.shape[:-1] + (1,), np.int64)], axis=-1)
        a = (a[..., 0::2] * a[..., 1::2]) % FIELD_P
    return a[..., 0]


def inv_mod(a):
    """Elementwise inverse mod P (Fermat), int64 arrays."""
    a = np.asarray(a, dtype=np.int64) % FIELD_P
    result, base, e = np.ones_like(a), a.copy(), FIELD_P - 2
    while e:
        if e & 1:
            result = (result * base) % FIELD_P
        base = (base * base) % FIELD_P
        e >>= 1
    return result


def matmul_mod_np(A, B):
    """(A @ B) mod P, exact (server side: numpy, one thread). B is split into two 12-bit limbs so that each float64
    GEMM is exact over the whole inner dimension (entries < 2^24 * 2^12 * K < 2^53 for K < 2^17)."""
    A = A.astype(np.float64)
    lo = (B & 0xFFF).astype(np.float64)
    hi = (B >> 12).astype(np.float64)
    r_lo = np.fmod(A @ lo, FIELD_P)
    r_hi = np.fmod(A @ hi, FIELD_P)
    return np.fmod(r_lo + np.fmod(r_hi * 4096, FIELD_P), FIELD_P).astype(np.int64)


def matmul_mod_torch(A, B):
    """Same on SA_DEVICE (used only for work of OTHER parties, outside the server's timed work)."""
    A = torch.as_tensor(A, dtype=torch.float64, device=SA_DEVICE)
    B = torch.as_tensor(B, dtype=torch.float64, device=SA_DEVICE)
    acc = torch.zeros(A.shape[0], B.shape[1], dtype=torch.float64, device=SA_DEVICE)
    for s in range(0, A.shape[1], _CHUNK):
        acc = torch.fmod(acc + A[:, s:s + _CHUNK] @ B[s:s + _CHUNK], FIELD_P)
    return acc.long().cpu().numpy()


def lagrange_matrix(src, dst, inv_small=None):
    """M[j, k] = l_j(dst_k): Lagrange basis over points src, evaluated at points dst (all mod P). O(|src|^2 + |src||dst|).
    inv_small[x] = 1/x mod P for 1 <= x < len(inv_small): when all points are small integers (as in the codec), the
    inverses of the differences are table lookups, as an optimised implementation would do."""
    src = np.asarray(src, np.int64) % FIELD_P
    dst = np.asarray(dst, np.int64) % FIELD_P
    diff = (src[:, None] - src[None, :]) % FIELD_P
    np.fill_diagonal(diff, 1)
    w = inv_mod(prod_mod(diff, axis=1))                         # barycentric weights 1 / prod_{m!=j}(x_j - x_m)
    raw = dst[None, :] - src[:, None]                           # (|src|, |dst|), never 0 (disjoint point sets)
    dd = raw % FIELD_P
    l_dst = prod_mod(dd, axis=0)                                # prod_m (y_k - x_m)
    if inv_small is not None and np.abs(raw).max() < len(inv_small):
        inv_dd = np.where(raw > 0, inv_small[np.abs(raw)], (FIELD_P - inv_small[np.abs(raw)]) % FIELD_P)
    else:
        inv_dd = inv_mod(dd)
    return (((w[:, None] * inv_dd) % FIELD_P) * l_dst[None, :]) % FIELD_P


# ============================================================================
# LightSecAgg / BASecAgg codec
# ============================================================================
class LightSecAggCodec:
    """Lagrange (MDS) coding of masks as in LightSecAgg (So et al., MLSys 2022) and its buffered asynchronous form
    BASecAgg (So et al., 2021). N users, privacy T (any T colluding users learn nothing about a mask), dropout
    tolerance D, target U = N - D answering users, U > T. A mask z in F_P^d is cut into U - T pieces of length
    L = ceil(d / (U - T)), T random noise pieces are added, and user j receives f(alpha_j) of the degree-(U-1)
    polynomial f with f(beta_k) = piece k. Any U shares of the SUM of several masks give that sum back."""

    def __init__(self, N, d, privacy=0.5, dropout=0.2):
        self.N, self.d = N, d
        self.T = int(privacy * N)
        self.D = int(dropout * N)
        self.U = N - self.D
        assert self.U > self.T
        self.L = math.ceil(d / (self.U - self.T))
        self.beta = np.arange(1, self.U + 1, dtype=np.int64)                # piece points
        self.alpha = np.arange(self.U + 1, self.U + 1 + N, dtype=np.int64)   # user points
        self.inv_small = inv_mod(np.arange(self.U + N + 2, dtype=np.int64))  # public table of 1/x (setup)
        self.E = lagrange_matrix(self.beta, self.alpha, self.inv_small)       # (U, N) encoding matrix
        # factorial tables (setup): the decoding weights over all N users have closed forms, so a decode only has
        # to correct them for the D users that did not answer (O(U D) instead of O(U^2))
        M = self.U + N + 2
        fact = np.ones(M, np.int64)
        for x in range(1, M):
            fact[x] = fact[x - 1] * x % FIELD_P
        self.fact, self.inv_fact = fact, inv_mod(fact)
        j = np.arange(N)
        sign = np.where((N - 1 - j) % 2 == 0, 1, FIELD_P - 1)
        self.w_full = (sign * self.inv_fact[j] % FIELD_P) * self.inv_fact[N - 1 - j] % FIELD_P
        k = np.arange(self.U - self.T)
        sgn = 1 if N % 2 == 0 else FIELD_P - 1
        self.l_full = (sgn * self.fact[self.U - k + N - 1] % FIELD_P) * self.inv_fact[self.U - k - 1] % FIELD_P

    def decode_coeffs(self, responders):
        """SERVER: C[j, k] = Lagrange basis over the answering users' points, at beta_k (k < U - T)."""
        R = np.asarray(responders)
        Dp = np.setdiff1d(np.arange(self.N), R)
        k = np.arange(self.U - self.T)
        if len(Dp):
            jd = R[:, None] - Dp[None, :]                                    # alpha_j - alpha_m = j - m
            corr_w = prod_mod(np.where(jd > 0, jd, jd + FIELD_P), axis=1)
            kd = (k[:, None] + 1) - (self.U + 1 + Dp[None, :])               # beta_k - alpha_m < 0
            corr_l = inv_mod(prod_mod(kd + FIELD_P, axis=1))
        else:
            corr_w, corr_l = np.ones(len(R), np.int64), np.ones(len(k), np.int64)
        w = self.w_full[R] * corr_w % FIELD_P
        l = self.l_full * corr_l % FIELD_P
        raw = (k[None, :] + 1) - (self.U + 1 + R[:, None])                   # beta_k - alpha_j < 0
        inv_dd = (FIELD_P - self.inv_small[-raw]) % FIELD_P
        return ((w[:, None] * inv_dd % FIELD_P) * l[None, :]) % FIELD_P

    def pieces(self, seed):
        """The U pieces (mask pieces, then noise pieces) of the mask with this seed, (U, L) int64."""
        return np.random.default_rng(seed).integers(0, FIELD_P, size=(self.U, self.L), dtype=np.int64)

    def mask(self, seed):
        return self.pieces(seed)[: self.U - self.T].reshape(-1)[: self.d]

    def combined_pieces(self, terms):
        """sum coef * pieces(seed) over (seed, coef) terms, mod P."""
        acc = np.zeros((self.U, self.L), np.int64)
        for seed, coef in terms:
            acc = (acc + coef * self.pieces(seed)) % FIELD_P
        return acc

    def responder_shares(self, terms, responders):
        """What the answering users send: share_j of the combined mask = sum_k E[k, j] * piece_k (OTHER parties)."""
        Z = self.combined_pieces(terms)
        return matmul_mod_torch(self.E[:, responders].T, Z), Z

    def decode(self, responders, shares):
        """SERVER: recover the first U-T pieces of the combined mask from the U answers."""
        C = self.decode_coeffs(responders)                                    # (U, U-T)
        return matmul_mod_np(C.T, shares).reshape(-1)[: self.d]

    def client_benchmark(self, reps=3):
        """Real time on this machine (one thread) of the per-update client work done once per update and not on
        the model values: drawing mask + noise pieces and encoding them into N shares."""
        times = []
        for r in range(reps):
            t0 = time.perf_counter()
            Z = self.pieces(10_000 + r)
            matmul_mod_np(self.E.T, Z)                      # (N, U) @ (U, L): all N shares
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    def info(self):
        return dict(sa_N=self.N, sa_T=self.T, sa_D=self.D, sa_U=self.U, sa_L=self.L, sa_field_bits=24)


# ============================================================================
# Buffalo building blocks: RLWE (power-of-two modulus), Joye-Libert, Shamir
# ============================================================================
RLWE_M = 2048                  # ring degree m (Buffalo: 2^11)
RLWE_LOGQ = 32                 # ciphertext modulus q = 2^32 (one 4-byte word per coefficient, like the model)
RLWE_Q = 1 << RLWE_LOGQ
RLWE_PT = 1 << 23              # plaintext modulus: ct = a*s + PT*e + x mod q
RLWE_SIGMA = 4.5               # discrete Gaussian std of the error and the secret (Buffalo, following [4])
JL_BITS = 2048                 # JL modulus N (Buffalo: log2 N = 2048)
JL_SLOT_BITS = 12              # packing (sums of up to 10 keys, |coef| <= 270 < 2^11); packing of the RLWE key coefficients into JL plaintexts


def _sample_small(rng, shape):
    return np.clip(np.rint(rng.normal(0, RLWE_SIGMA, shape)), -6 * RLWE_SIGMA, 6 * RLWE_SIGMA).astype(np.int64)


def negacyclic_mul(a_blocks, s):
    """(a_b * s) mod (X^m + 1, q) for every block b. a: (B, m) uint32 values, s: (m,) small int64.
    Exact: a is split into two 16-bit limbs, each convolution is < 2^16 * m * |s|max < 2^53."""
    m = RLWE_M
    fs = np.fft.rfft(s.astype(np.float64), 2 * m)
    out = np.zeros(a_blocks.shape, np.int64)
    for shift in (0, 16):
        limb = ((a_blocks >> shift) & 0xFFFF).astype(np.float64)
        conv = np.rint(np.fft.irfft(np.fft.rfft(limb, 2 * m, axis=1) * fs, 2 * m, axis=1)).astype(np.int64)
        part = (conv[:, :m] - conv[:, m:]) % RLWE_Q                          # X^m = -1
        out = (out + (part << shift)) % RLWE_Q
    return out


class Buffalo:
    """Buffalo (Taiello, Gritti, Onen, Lorenzi, CODASPY 2025), the secure-aggregation part of its online phase:
    every update x_u is protected with an ephemeral RLWE key s_u (fresh per update); s_u is protected with a JL key
    sk_u (packed, 17 JL ciphertexts), and sk_u is Shamir-shared (threshold t) among k assistants. When the buffer is
    full, t assistants send the share of sum sk_u, the server reconstructs it, JL-decrypts sum s_u and then RLWE-
    decrypts sum x_u. Not included (not secure aggregation itself): the Setup phase, AE encryption of the shares,
    signatures, the Round-2 consistency check and the verification phase (homomorphic hash, TEG, commitments)."""

    def __init__(self, d, k=60, pool=16, seed=0):
        rng = np.random.default_rng([seed, 99])
        self.d, self.k = d, k
        self.t = math.ceil(2 * k / 3) + 1                                   # t > 2k/3
        self.blocks = math.ceil(d / RLWE_M)
        self.a = rng.integers(0, RLWE_Q, size=(self.blocks, RLWE_M), dtype=np.int64)   # public RLWE polynomials
        prng = _random.Random(seed)
        p = _next_prime(_mpz(prng.getrandbits(JL_BITS // 2) | (1 << (JL_BITS // 2 - 1))))
        q = _next_prime(_mpz(prng.getrandbits(JL_BITS // 2) | (1 << (JL_BITS // 2 - 1))))
        self.Njl = p * q
        self.N2 = self.Njl * self.Njl
        self.slots = (JL_BITS - 2) // JL_SLOT_BITS - 1                      # coefficients per JL plaintext
        self.n_ct = math.ceil(RLWE_M / self.slots)                          # JL ciphertexts per RLWE key (17)
        self.F = [self._hash(i) for i in range(self.n_ct)]                  # F(tau_0 || i)
        self.shamir_p = _next_prime(_mpz(1) << (2 * JL_BITS + 16))          # > any sum of keys used here
        # pool of JL keys with precomputed F_i^sk (see the module docstring)
        self.pool = []
        for _ in range(pool):
            sk = _mpz(prng.getrandbits(2 * JL_BITS)) % self.N2
            self.pool.append((sk, [_powmod(f, sk, self.N2) for f in self.F]))
        self.assistant_x = list(range(1, k + 1))                            # Shamir evaluation points
        self.prng = prng

    def _hash(self, i):
        out, ctr = b"", 0
        while len(out) * 8 < 2 * JL_BITS + 64:
            out += hashlib.sha512(f"buffalo-tau0-{i}-{ctr}".encode()).digest()
            ctr += 1
        return _mpz(int.from_bytes(out, "big")) % self.N2

    # ---------- client ----------
    def encrypt(self, x, rng):
        """RLWE-encrypt a signed int64 vector of length d with a fresh key. Returns (ct (B, m) int64 mod q, s)."""
        s = _sample_small(rng, RLWE_M)
        xb = np.zeros(self.blocks * RLWE_M, np.int64)
        xb[: self.d] = x
        e = _sample_small(rng, (self.blocks, RLWE_M))
        ct = (negacyclic_mul(self.a, s) + RLWE_PT * e + xb.reshape(self.blocks, RLWE_M)) % RLWE_Q
        return ct, s

    def pack(self, s):
        out = []
        for c in range(self.n_ct):
            X = 0
            for v in reversed(s[c * self.slots:(c + 1) * self.slots].tolist()):
                X = (X << JL_SLOT_BITS) + int(v)
            out.append(_mpz(X % self.Njl))
        return out

    def unpack(self, Xs):
        vals, half, base = [], 1 << (JL_SLOT_BITS - 1), 1 << JL_SLOT_BITS
        for c, X in enumerate(Xs):
            X = int(X)
            if X > self.Njl // 2:
                X -= int(self.Njl)
            n = min(self.slots, RLWE_M - c * self.slots)
            for _ in range(n):
                v = X % base
                if v >= half:
                    v -= base
                vals.append(v)
                X = (X - v) >> JL_SLOT_BITS
        return np.array(vals, np.int64)

    def jl_protect_pooled(self, s, pool_id):
        """JL.Protect of the packed key with a pooled key: (1 + X N) * F_i^sk mod N^2."""
        _, powers = self.pool[pool_id]
        return [((1 + X * self.Njl) * g) % self.N2 for X, g in zip(self.pack(s), powers)]

    def client_benchmark(self, reps=3):
        """Real per-update client time (one thread): RLWE key + encryption of a d-vector, 17 JL encryptions with a
        fresh 4096-bit key, Shamir sharing of the JL key among k assistants (threshold t)."""
        rng = np.random.default_rng(5)
        x = rng.integers(-1000, 1000, self.d)
        times, parts = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            ct, s = self.encrypt(x, rng)
            t1 = time.perf_counter()
            sk = _mpz(self.prng.getrandbits(2 * JL_BITS)) % self.N2
            [((1 + X * self.Njl) * _powmod(f, sk, self.N2)) % self.N2 for X, f in zip(self.pack(s), self.F)]
            t2 = time.perf_counter()
            self.shamir_shares(sk)
            t3 = time.perf_counter()
            times.append(t3 - t0)
            parts.append((t1 - t0, t2 - t1, t3 - t2))
        i = int(np.argsort(times)[len(times) // 2])
        return float(times[i]), parts[i]

    # ---------- assistants (other parties) ----------
    def shamir_shares(self, secret, points=None):
        coeffs = [_mpz(secret) % self.shamir_p] + [_mpz(self.prng.getrandbits(2 * JL_BITS + 16)) % self.shamir_p
                                                  for _ in range(self.t - 1)]
        out = []
        for x in (points or self.assistant_x):
            acc = _mpz(0)
            for c in reversed(coeffs):
                acc = (acc * x + c) % self.shamir_p
            out.append(acc)
        return out

    # ---------- server ----------
    def reconstruct(self, xs, shares):
        """Lagrange interpolation at 0 over the answering assistants (SERVER)."""
        p, total = self.shamir_p, _mpz(0)
        for j, (xj, yj) in enumerate(zip(xs, shares)):
            num = den = _mpz(1)
            for m_, xm in enumerate(xs):
                if m_ != j:
                    num = (num * xm) % p
                    den = (den * (xm - xj)) % p
            total = (total + yj * num * _invert(den, p)) % p
        if total > p // 2:
            total -= p
        return total

    def jl_decrypt(self, prods, key_sum):
        """x = (F^{-sum sk} * prod y - 1) / N  (SERVER)."""
        out = []
        for y, f in zip(prods, self.F):
            v = (y * _powmod(f, -key_sum, self.N2)) % self.N2         # negative exponent = inverse power
            out.append((v - 1) // self.Njl)
        return out

    def rlwe_decrypt(self, ct_sum, s_sum):
        """sum x = centred((sum ct - a * sum s) mod q) mod PT, centred (SERVER)."""
        r = (ct_sum - negacyclic_mul(self.a, s_sum)) % RLWE_Q
        r = np.where(r >= RLWE_Q // 2, r - RLWE_Q, r)
        x = ((r + RLWE_PT // 2) % RLWE_PT) - RLWE_PT // 2
        return x.reshape(-1)[: self.d]

    def info(self):
        return dict(sa_k=self.k, sa_t=self.t, sa_ring_m=RLWE_M, sa_logq=RLWE_LOGQ, sa_jl_bits=JL_BITS,
                    sa_jl_ciphertexts=self.n_ct, sa_rlwe_blocks=self.blocks, sa_gmpy2=int(HAVE_GMPY2))


# ============================================================================
# Clients
# ============================================================================
class SecAggClient:
    """Client side of every secure approach: quantise the upload (y_i for the client-cache variant, Delta_i for the
    server-cache variant), mask or encrypt it, and charge the per-update SA cost to the simulated clock."""
    upload_field = "y"        # attribute of the update that is protected

    def begin(self, *args, **kwargs):
        super().begin(*args, **kwargs)
        self._sa_delay_added = False

    def train_for(self, start, quantum):
        n = super().train_for(start, quantum)
        if self.finished and not self._sa_delay_added:
            # The per-update SA work that does not depend on the model (mask + shares; Buffalo: key protection and
            # key shares) is the protocols' offline phase. Its computation shares the device with training, so it
            # adds to the job; its extra upload uses the otherwise idle uplink during training, so only the part
            # longer than training delays the update.
            a = self.server.approach
            compute = a.client_sa_seconds * self.S.device_slowdown / self.job_speed
            upload_full = a.client_extra_upload_bytes * 8 / self._up_bps()
            training = self.finish_time - self.download_time
            upload = max(0.0, upload_full - training)
            self.arrival_time += compute + upload
            self.finish_time += compute
            self._sa_delay_added = True
            self._sa_compute, self._sa_upload = compute, upload
        return n

    def _up_bps(self):
        bits = self.server.update_bytes * 8
        return bits / self.upload_latency

    def make_update(self, server_version, now):
        u = super().make_update(server_version, now)
        a = self.server.approach
        if not hasattr(self, "_sa_gen"):
            self._sa_gen = torch.Generator().manual_seed(1_000_003 * (self.id + 1))
            self._sa_rng = np.random.default_rng([self.id, 4242])
        src = u.y if self.upload_field == "y" else u.delta
        flat = flatten(src, a.keys)
        u.sa_nonfinite = bool(getattr(u, "nonfinite", False))     # client cache: already replaced by y_i = 0
        if not torch.isfinite(flat).all():                         # never protect a NaN/inf update: upload zeros
            flat = torch.zeros_like(flat)
            u.sa_nonfinite = True
        q, clipped = quantize(flat, self._sa_gen)
        u.q_plain, u.sa_clipped = q, clipped
        u.sa_seed = int(self._sa_rng.integers(1 << 62))
        if a.protocol == "lsa":
            u.masked = (q + a.codec.mask(u.sa_seed)) % FIELD_P
        else:
            u.ct, s = a.buf.encrypt(q, self._sa_rng)
            u.pool_id = int(self._sa_rng.integers(len(a.buf.pool)))
            u.jl = a.buf.jl_protect_pooled(s, u.pool_id)
            u.s = s
        u.sa_client_compute_s = self._sa_compute
        u.sa_client_upload_s = self._sa_upload
        return u


class SecAggDeltaClient(SecAggClient):
    upload_field = "delta"


# ============================================================================
# Server: stress-test server + recovery latency + SA metrics
# ============================================================================
class SecQueuedServer:
    """QueuedServer whose handling time also includes the network wait of the recovery phase (set by the approach
    in self.sa_wait during on_update), and which logs the SA metrics per update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sa_wait = 0.0
        self.sa_wait_total = 0.0

    def _algorithm_bytes(self):
        return super()._algorithm_bytes() + getattr(self.approach, "extra_state_bytes", lambda: 0)()

    def _handle(self, c, when):
        self.received += 1
        u = c.make_update(self.version, when)
        version_before = self.version
        self.sa_wait = 0.0
        a = self.approach
        a.sa_decode_seconds = 0.0
        t0, skipped = time.perf_counter(), self._excluded
        a.on_update(self, u)
        real = time.perf_counter() - t0 - (self._excluded - skipped)
        cost = real * self.scale + self.sa_wait
        self.server_seconds += real
        self.busy_seconds += cost
        self.sa_wait_total += self.sa_wait
        self.free_at = when + cost
        aggregated = self.version != version_before
        self.aggregations += aggregated
        self.update_log.append(dict(
            update=self.received, client=u.client_id, staleness=u.staleness, trained_version=u.trained_version,
            samples=u.samples, download_time=u.download_time, arrival_time=c.arrival_time, process_time=when,
            done_time=self.free_at, queue_wait=when - c.arrival_time, age_seconds=self.free_at - c.dispatch_time,
            server_real_seconds=real, aggregated=aggregated, version=self.version,
            batches=u.batches, train_loss=u.train_loss, client_train_seconds=u.client_train_seconds,
            client_prepare_seconds=u.client_prepare_seconds, client_cache_bytes=u.client_cache_bytes,
            sa_wait_seconds=self.sa_wait, sa_decode_seconds=a.sa_decode_seconds,
            sa_client_compute_s=getattr(u, "sa_client_compute_s", 0.0),
            sa_client_upload_s=getattr(u, "sa_client_upload_s", 0.0),
            sa_clipped=getattr(u, "sa_clipped", 0), sa_nonfinite=int(getattr(u, "sa_nonfinite", False)),
            delta_nonfinite=int(getattr(u, "delta_nonfinite", False)), sa_recoveries=a.sa_recoveries_now,
            sa_mismatch=a.sa_mismatch_now))
        a.sa_recoveries_now = a.sa_mismatch_now = 0
        self._push(self.free_at, "SERVER_DONE", c.id)

    def _h_error(self):
        """Largest |h - true average of all caches|. Client-cache variant: true average of the clients' float caches
        (includes quantisation error); server-cache variant: average of the dequantised quantised caches."""
        a, n = self.approach, len(self.clients)
        if a.server_cache:
            caches = [p for p in a.cache_plain if p is not None]
            true = torch.from_numpy(sum(caches, np.zeros(a.d, np.int64)) / QUANT_SCALE).float() / n
            return float((true - a.h).abs().max())
        caches = [flatten(c.cache, a.keys) for c in self.clients if getattr(c, "cache", None)]
        true = sum(caches, torch.zeros(a.d)) / n
        expected = a.h + torch.from_numpy(a.plain / QUANT_SCALE).float() / n
        return float((true - expected).abs().max())

    def run(self):
        super().run()
        a = self.approach
        self.metrics[-1].update(sa_wait_total=self.sa_wait_total,
                                sa_nonfinite=sum(r.get("sa_nonfinite", 0) for r in self.update_log), **a.sa_info())


# ============================================================================
# Approaches
# ============================================================================
class SecAggBase:
    """Shared machinery of the four secure approaches (mixed in before the CA2FL approach class)."""
    protocol = "lsa"                  # lsa | buffalo
    privacy = 0.5                     # LightSecAgg: T = privacy * N colluding users
    dropout = 0.2                     # LightSecAgg: D = dropout * N users may not answer; U = N - D answers awaited
    assistants = 60                   # Buffalo: k assistants (the paper uses 60, 120, 360), threshold t > 2k/3
    buffer_for_metrics_only = True    # the plaintext Update objects are kept only so the simulator can log metrics

    def sa_setup(self, server):
        t0 = time.perf_counter()
        torch.set_num_threads(1)
        self.keys = float_keys(server.model)
        self.d = sum(server.model[k].numel() for k in self.keys)
        self.n_clients = len(server.clients)
        self.sa_recoveries_now = self.sa_mismatch_now = 0
        self.sa_mismatch_total = self.sa_recoveries_total = 0
        self.sa_decode_seconds = 0.0
        self._lat_rng = np.random.default_rng([7, 77])
        up_bps = np.array([server.update_bytes * 8 / c.upload_latency for c in server.clients])
        down_bps = np.array([server.update_bytes * 8 / c.download_latency for c in server.clients])
        if self.protocol == "lsa":
            self.codec = LightSecAggCodec(self.n_clients, self.d, self.privacy, self.dropout)
            self.client_sa_seconds = self.codec.client_benchmark()
            L, N = self.codec.L, self.n_clients
            self.client_extra_upload_bytes = (N - 1) * L * 4               # N-1 encoded mask shares, 4 bytes each
            self.response_bits = L * 4 * 8                                 # one aggregated share per recovery
            self._resp_time = self.response_bits / up_bps                  # per user
            self.bench_parts = (self.client_sa_seconds, 0.0, 0.0)
        else:
            self.buf = Buffalo(self.d, k=self.assistants)
            self.client_sa_seconds, self.bench_parts = self.buf.client_benchmark()
            share_bytes = (2 * JL_BITS + 16) // 8 + 1
            self.share_bytes = share_bytes
            self.client_extra_upload_bytes = self.buf.n_ct * (2 * JL_BITS // 8) + self.buf.k * share_bytes
            self.assistant_ids = sorted(np.random.default_rng([7, 8]).choice(self.n_clients, self.buf.k, replace=False))
            self._asst_up, self._asst_down = up_bps[self.assistant_ids], down_bps[self.assistant_ids]
        self.setup_seconds = time.perf_counter() - t0

    def _wait(self, n_buffer):
        """Network time until enough answers arrived (U-th of N users, or t-th of k assistants), with jitter."""
        if self.protocol == "lsa":
            times = self._resp_time * self._lat_rng.lognormal(0, 0.2, self.n_clients)
            order = np.argsort(times)
            return float(times[order[self.codec.U - 1]]), np.sort(order[: self.codec.U])
        bits_down = n_buffer * self.share_bytes * 8
        times = (bits_down / self._asst_down + self.share_bytes * 8 / self._asst_up) * \
            self._lat_rng.lognormal(0, 0.2, self.buf.k)
        order = np.argsort(times)
        return float(times[order[self.buf.t - 1]]), np.sort(order[: self.buf.t])

    # ---------- one recovery: terms = [(update-or-cache-entry, coef)] ----------
    def recover(self, server, masked_sum, terms, plain_sum):
        """Return sum of the protected quantised vectors in `terms` (signed int64), doing the server's work for
        real; OTHER parties' work is excluded from the server's time."""
        wait, who = self._wait(len(terms))
        server.sa_wait += wait
        self.sa_recoveries_now += 1
        self.sa_recoveries_total += 1
        t0, ex0 = time.perf_counter(), server._excluded
        if self.protocol == "lsa":
            tx = time.perf_counter()
            shares, _ = self.codec.responder_shares([(seed, coef) for seed, coef in terms], who)
            server._excluded += time.perf_counter() - tx
            zsum = self.codec.decode(who, shares)
            out = (masked_sum - zsum) % FIELD_P
            out = np.where(out > FIELD_P // 2, out - FIELD_P, out)
        else:
            ct_sum, jl_prods = masked_sum
            tx = time.perf_counter()
            key_sum = sum(coef * self.buf.pool[pid][0] for pid, coef in terms)
            shares = self.buf.shamir_shares(key_sum % self.buf.shamir_p, [self.buf.assistant_x[i] for i in who])
            server._excluded += time.perf_counter() - tx
            key = self.buf.reconstruct([self.buf.assistant_x[i] for i in who], shares)
            s_sum = self.buf.unpack(self.buf.jl_decrypt(jl_prods, key))
            out = self.buf.rlwe_decrypt(ct_sum, s_sum)
        self.sa_decode_seconds += time.perf_counter() - t0 - (server._excluded - ex0)
        tx = time.perf_counter()
        if not np.array_equal(out, plain_sum):
            self.sa_mismatch_now += 1
            self.sa_mismatch_total += 1
        server._excluded += time.perf_counter() - tx
        return out

    def sa_info(self):
        info = dict(sa_protocol=self.protocol, sa_client_bench_seconds=self.client_sa_seconds,
                    sa_client_bench_part1=self.bench_parts[0], sa_client_bench_part2=self.bench_parts[1],
                    sa_client_bench_part3=self.bench_parts[2],
                    sa_client_extra_upload_bytes=self.client_extra_upload_bytes, sa_setup_seconds=self.setup_seconds,
                    sa_mismatch_total=self.sa_mismatch_total, sa_recoveries_total=self.sa_recoveries_total,
                    sa_quant_scale=QUANT_SCALE, sa_model_params=self.d, sa_server_cache=int(self.server_cache))
        info.update(self.codec.info() if self.protocol == "lsa" else self.buf.info())
        return info


def _jl_bytes(n_ct):
    return n_ct * (2 * JL_BITS // 8)


class CA2FLClientCacheSecure(SecAggBase):
    """Client-side caches + SA: the server only needs sum y_i over the buffer, so SA applies directly."""
    server_cache = False

    def start(self, server):
        self.sa_setup(server)
        self.h = torch.zeros(self.d)
        self.reset_sa()
        Approach.start(self, server)

    def extra_state_bytes(self):
        """JL ciphertext products (Python integers); the plaintext sum kept for the exactness check is not server
        state, so it is subtracted."""
        if not hasattr(self, "plain"):
            return 0
        jl = _jl_bytes(len(self.jl_prod)) if self.protocol == "buffalo" else 0
        return jl - self.plain.nbytes

    def reset_sa(self):
        if self.protocol == "lsa":
            self.msum = np.zeros(self.d, np.int64)
        else:
            self.msum = np.zeros((self.buf.blocks, RLWE_M), np.int64)
            self.jl_prod = [_mpz(1)] * self.buf.n_ct
        self.terms, self.plain = [], np.zeros(self.d, np.int64)
        self.heard, self.buffer = set(), []

    def on_update(self, server, update):
        if self.protocol == "lsa":
            self.msum = (self.msum + update.masked) % FIELD_P
            self.terms.append((update.sa_seed, 1))
        else:
            self.msum = (self.msum + update.ct) % RLWE_Q
            self.jl_prod = [(p * y) % self.buf.N2 for p, y in zip(self.jl_prod, update.jl)]
            self.terms.append((update.pool_id, 1))
        tx = time.perf_counter()
        self.plain = self.plain + update.q_plain
        server._excluded += time.perf_counter() - tx
        self.heard.add(update.client_id)
        self.buffer.append(update)
        if len(self.buffer) < self.buffer_size:
            return
        masked = self.msum if self.protocol == "lsa" else (self.msum, self.jl_prod)
        total = torch.from_numpy(self.recover(server, masked, self.terms, self.plain) / QUANT_SCALE).float()
        cur = flatten(server.model, self.keys)
        new_flat = cur + self.server_rate * (self.h + total / len(self.heard))
        self.h = self.h + total / self.n_clients
        new_model = unflatten(new_flat, server.model, self.keys)
        for k, v in server.model.items():
            if k not in new_model:
                new_model[k] = v.clone()
        server.set_model(new_model, self.buffer)
        self.reset_sa()


class CA2FLServerCacheSecure(SecAggBase):
    """Server-side cache + SA (see the module docstring): the server keeps every client's last masked/encrypted
    upload; recoveries are over (new - old) masks."""
    server_cache = True

    def start(self, server):
        self.sa_setup(server)
        self.h = torch.zeros(self.d)
        self.cache = [None] * self.n_clients            # last masked upload (int32) or RLWE ciphertext (int32 view)
        self.cache_jl = [None] * self.n_clients         # Buffalo: last JL ciphertexts (not tensors: counted below)
        self.cache_term = [None] * self.n_clients       # last mask seed / pool id (simulation of the other parties)
        self.cache_plain = [None] * self.n_clients      # quantised plaintext, for the exactness check only
        self.buffer = []
        Approach.start(self, server)

    def extra_state_bytes(self):
        """JL ciphertexts of the cached clients (Python integers, not seen by state_bytes); plaintext copies kept for
        the check are subtracted (they are not server state)."""
        if not hasattr(self, "cache_jl"):
            return 0
        jl = sum(_jl_bytes(len(c)) for c in self.cache_jl if c is not None)
        plain = sum(p.nbytes for p in self.cache_plain if p is not None)
        return jl - plain

    def _stored(self, u):
        return torch.from_numpy(((u.masked if self.protocol == "lsa" else u.ct.reshape(-1)) & 0xFFFFFFFF)
                                .astype(np.uint32).view(np.int32))

    def _cached(self, i):
        return self.cache[i].numpy().view(np.uint32).astype(np.int64)

    def _recover_over(self, server, entries):
        """entries: buffer updates; returns sum over entries of q(Delta_new) - q(Delta_old)."""
        terms, plain = [], np.zeros(self.d, np.int64)
        if self.protocol == "lsa":
            acc = np.zeros(self.d, np.int64)
            for u in entries:
                acc = acc + u.masked
                terms.append((u.sa_seed, 1))
                if self.cache[u.client_id] is not None:
                    acc = acc - self._cached(u.client_id)
                    terms.append((self.cache_term[u.client_id], -1))
            masked = acc % FIELD_P
        else:
            acc = np.zeros(self.buf.blocks * RLWE_M, np.int64)
            num, den = [_mpz(1)] * self.buf.n_ct, [_mpz(1)] * self.buf.n_ct
            for u in entries:
                acc = acc + u.ct.reshape(-1)
                num = [(p * y) % self.buf.N2 for p, y in zip(num, u.jl)]
                terms.append((u.pool_id, 1))
                if self.cache[u.client_id] is not None:
                    acc = acc - self._cached(u.client_id)
                    den = [(p * y) % self.buf.N2 for p, y in zip(den, self.cache_jl[u.client_id])]
                    terms.append((self.cache_term[u.client_id], -1))
            prods = [(n_ * _invert(d_, self.buf.N2)) % self.buf.N2 for n_, d_ in zip(num, den)]
            masked = ((acc % RLWE_Q).reshape(self.buf.blocks, RLWE_M), prods)
        tx = time.perf_counter()
        for u in entries:
            plain = plain + u.q_plain
            if self.cache_plain[u.client_id] is not None:
                plain = plain - self.cache_plain[u.client_id]
        server._excluded += time.perf_counter() - tx
        return self.recover(server, masked, terms, plain)

    def on_update(self, server, update):
        self.buffer.append(update)
        if len(self.buffer) < self.buffer_size:
            return
        calib_q = self._recover_over(server, self.buffer)
        calibration = torch.from_numpy(calib_q / QUANT_SCALE).float() / len(self.buffer)
        ids = [u.client_id for u in self.buffer]
        if len(set(ids)) < len(ids):                     # repeated client: h needs the unique clients' last updates
            last = {u.client_id: u for u in self.buffer}
            h_q = self._recover_over(server, list(last.values()))
        else:
            h_q = calib_q
        cur = flatten(server.model, self.keys)
        new_flat = cur + self.server_rate * (self.h + calibration)
        self.h = self.h + torch.from_numpy(h_q / QUANT_SCALE).float() / self.n_clients
        for u in self.buffer:                            # refresh the caches of the clients just heard
            i = u.client_id
            self.cache[i] = self._stored(u)
            if self.protocol == "lsa":
                self.cache_term[i] = u.sa_seed
            else:
                self.cache_term[i], self.cache_jl[i] = u.pool_id, u.jl
            self.cache_plain[i] = u.q_plain              # check only (excluded from memory, see extra_state_bytes)
        new_model = unflatten(new_flat, server.model, self.keys)
        for k, v in server.model.items():
            if k not in new_model:
                new_model[k] = v.clone()
        server.set_model(new_model, self.buffer)
        self.buffer = []
