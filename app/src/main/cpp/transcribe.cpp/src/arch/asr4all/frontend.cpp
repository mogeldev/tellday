// arch/asr4all/frontend.cpp - host-side mel frontend.
//
// asr4all's LogMelFrontend does NOT match the shared MelFrontend's
// per_utterance semantics (the reference computes the whisper-norm max over
// ALL frames, then drops the trailing odd frame in _stack2; the shared module
// drops before the max). The DFT path also fails the log-mel tolerance (DFT
// f32 ~4e-3, f64 ~1.4e-3 vs a 6.9e-4 budget), so the FFT (radix-2, fp64) is
// required — it matches torch.stft to ~1e-6. The whole frontend is therefore
// implemented host-side here, emitting all three gate tensors (enc.mel.raw /
// norm / out) with exact reference semantics.

#include "asr4all.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace transcribe::asr4all {

namespace {

// Real-input 512-point FFT power spectrum, fp64.
//
// The previous frontend ran a full 512-point COMPLEX radix-2 FFT per frame on
// real input (imaginary parts zeroed) and regenerated its twiddles with a
// dependent complex-multiply recurrence inside every butterfly stage. Both are
// avoidable: a real 512-point spectrum is a 256-point complex FFT of the
// even/odd-packed samples plus an O(n) split, and the twiddles are 384
// constants. Same fp64 arithmetic class, ~3-4x fewer operations, and the
// tabulated twiddles are exact cos/sin rather than a recurrence that drifts
// across k — so the result is, if anything, closer to torch.stft than before.
struct Rfft512 {
    static constexpr int N  = 512;
    static constexpr int M  = N / 2;    // packed complex length
    static constexpr int NF = M + 1;    // output bins 0..256
    std::vector<int>     rev;           // bit-reversal permutation for M
    std::vector<double>  wm_re, wm_im;  // W_M^k, k < M/2 (stage twiddles)
    std::vector<double>  wn_re, wn_im;  // W_N^k, k < M   (split twiddles)

    Rfft512() : rev(M), wm_re(M / 2), wm_im(M / 2), wn_re(M), wn_im(M) {
        for (int i = 0, j = 0; i < M; ++i) {
            rev[static_cast<size_t>(i)] = j;
            int bit                     = M >> 1;
            for (; j & bit; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
        }
        for (int k = 0; k < M / 2; ++k) {
            const double ang              = -2.0 * M_PI * k / M;
            wm_re[static_cast<size_t>(k)] = std::cos(ang);
            wm_im[static_cast<size_t>(k)] = std::sin(ang);
        }
        for (int k = 0; k < M; ++k) {
            const double ang              = -2.0 * M_PI * k / N;
            wn_re[static_cast<size_t>(k)] = std::cos(ang);
            wn_im[static_cast<size_t>(k)] = std::sin(ang);
        }
    }

    // x: N windowed samples. power: NF bins of |X_k|^2. zr/zi: scratch of M.
    void power_spectrum(const double * x, double * power, double * zr, double * zi) const {
        // pack: z_m = x_{2m} + i x_{2m+1}, in bit-reversed order
        for (int m = 0; m < M; ++m) {
            const int r = rev[static_cast<size_t>(m)];
            zr[r]       = x[2 * m];
            zi[r]       = x[2 * m + 1];
        }
        // iterative radix-2 DIT over M points; stage `len` uses W_M^(k*M/len)
        for (int len = 2; len <= M; len <<= 1) {
            const int half = len / 2;
            const int step = M / len;
            for (int i = 0; i < M; i += len) {
                for (int k = 0; k < half; ++k) {
                    const double wr = wm_re[static_cast<size_t>(k * step)];
                    const double wi = wm_im[static_cast<size_t>(k * step)];
                    const int    a  = i + k;
                    const int    b  = a + half;
                    const double vr = zr[b] * wr - zi[b] * wi;
                    const double vi = zr[b] * wi + zi[b] * wr;
                    zr[b]           = zr[a] - vr;
                    zi[b]           = zi[a] - vi;
                    zr[a] += vr;
                    zi[a] += vi;
                }
            }
        }
        // split: X_k = E_k + W_N^k O_k with E_k = (Z_k + conj Z_{M-k})/2,
        // O_k = -i (Z_k - conj Z_{M-k})/2; X_M = E_0 - O_0.
        for (int k = 0; k < M; ++k) {
            const int    k2 = (M - k) & (M - 1);
            const double ar = zr[k], ai = zi[k];
            const double br = zr[k2], bi = -zi[k2];  // conj Z_{M-k}
            const double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
            // -i * (a - b)/2 : (dr + i di) * (-i) = di - i dr
            const double dr = 0.5 * (ar - br), di = 0.5 * (ai - bi);
            const double o_r = di, o_i = -dr;
            const double wr = wn_re[static_cast<size_t>(k)], wi = wn_im[static_cast<size_t>(k)];
            const double xr = er + (o_r * wr - o_i * wi);
            const double xi = ei + (o_r * wi + o_i * wr);
            power[k]        = xr * xr + xi * xi;
            if (k == 0) {
                const double xr_m = er - o_r;
                const double xi_m = ei - o_i;
                power[M]          = xr_m * xr_m + xi_m * xi_m;
            }
        }
    }
};

const Rfft512 & rfft512() {
    static const Rfft512 inst;
    return inst;
}

// Torch "reflect" padding index map (no edge repeat). Maps an out-of-range
// index j to [0, n-1] by bouncing on both ends, period 2*(n-1).
inline int reflect_idx(int j, int n) {
    if (n <= 1) {
        return 0;
    }
    const int period = 2 * (n - 1);
    int       m      = j % period;
    if (m < 0) {
        m += period;
    }
    return (m < n) ? m : (period - m);
}

}  // namespace

int asr4all_mel_compute(const Asr4allHParams & hp,
                        const Asr4allWeights & weights,
                        const float *          pcm,
                        int64_t                n_samples,
                        int                    n_threads,
                        std::vector<float> &   mel_raw,
                        std::vector<float> &   mel_norm,
                        std::vector<float> &   feat_out) {
    const int n_fft    = 512;
    const int win      = 400;
    const int hop      = 160;
    const int n_mels   = hp.n_mels;
    const int feat_dim = hp.feat_dim;
    const int n_freq   = n_fft / 2 + 1;
    const int half     = n_fft / 2;  // 256 reflect-pad (center=True)

    const int64_t n    = n_samples;
    const int64_t T100 = n / hop + 1;

    // Reflect-pad the PCM by half on each side (center=True STFT).
    std::vector<double> padded(static_cast<size_t>(n) + 2 * static_cast<size_t>(half), 0.0);
    for (int64_t j = 0; j < n + 2 * half; ++j) {
        const int64_t orig = j - half;
        if (orig >= 0 && orig < n) {
            padded[static_cast<size_t>(j)] = pcm[static_cast<size_t>(orig)];
        } else {
            padded[static_cast<size_t>(j)] =
                static_cast<double>(pcm[static_cast<size_t>(reflect_idx(static_cast<int>(orig), static_cast<int>(n)))]);
        }
    }

    // Center-pad the Hann window into the n_fft frame.
    std::vector<double> win512(static_cast<size_t>(n_fft), 0.0);
    const int           lpad = (n_fft - win) / 2;  // 56
    for (int i = 0; i < win; ++i) {
        win512[static_cast<size_t>(lpad + i)] = static_cast<double>(weights.win[static_cast<size_t>(i)]);
    }

    // Per-frame FFT power -> mel -> log-mel. Each frame is independent (it
    // writes a distinct row of logmel and uses only per-frame scratch), so the
    // frame loop is parallelized across a strided std::thread pool — the same
    // pattern as src/transcribe-mel.cpp. The per-frame ops are unchanged, so
    // the output is bit-identical to the serial loop.
    std::vector<float> logmel(static_cast<size_t>(T100) * static_cast<size_t>(n_mels), 0.0f);

    // The caller's budget caps the pool. Previously this read
    // hardware_concurrency() and capped at 8, so a session pinned to one core
    // still forked 8 mel workers — the frontend was ~9% of instructions on the
    // c512r8 path but a much larger share of single-core WALL time than any
    // measurement showed.
    int n_thr = 1;
    if (T100 > 32 && n_threads > 1) {
        n_thr = n_threads;
        if (n_thr > static_cast<int>(T100)) {
            n_thr = static_cast<int>(T100);
        }
        if (n_thr > 8) {
            n_thr = 8;
        }
    }

    auto frame_worker = [&](int tid) {
        const Rfft512 &     fft = rfft512();
        std::vector<double> frame(static_cast<size_t>(n_fft), 0.0);
        std::vector<double> zr(static_cast<size_t>(Rfft512::M)), zi(static_cast<size_t>(Rfft512::M));
        std::vector<double> power(static_cast<size_t>(n_freq), 0.0);
        for (int64_t t = tid; t < T100; t += n_thr) {
            const int64_t off = t * hop;
            for (int i = 0; i < n_fft; ++i) {
                frame[static_cast<size_t>(i)] = padded[static_cast<size_t>(off + i)] * win512[static_cast<size_t>(i)];
            }
            fft.power_spectrum(frame.data(), power.data(), zr.data(), zi.data());
            // Banded filterbank: only the non-zero support of each mel bin.
            // Bit-identical to the dense loop (a skipped entry contributed
            // 0*power, and the surviving terms are summed in the same order),
            // but it touches ~2% of the entries and reads them contiguously
            // instead of striding by n_mels.
            for (int m = 0; m < n_mels; ++m) {
                const int     lo = weights.mel_f_lo[static_cast<size_t>(m)];
                const int     hi = weights.mel_f_hi[static_cast<size_t>(m)];
                const float * wm = weights.mel_w.data() + weights.mel_w_off[static_cast<size_t>(m)];
                double        s  = 0.0;
                for (int f = lo; f < hi; ++f) {
                    s += power[static_cast<size_t>(f)] * static_cast<double>(wm[f - lo]);
                }
                logmel[static_cast<size_t>(t) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)] =
                    static_cast<float>(std::log10(std::max(s, 1e-10)));
            }
        }
    };

    if (n_thr <= 1) {
        frame_worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_thr - 1));
        for (int tid = 1; tid < n_thr; ++tid) {
            pool.emplace_back(frame_worker, tid);
        }
        frame_worker(0);
        for (auto & th : pool) {
            th.join();
        }
    }

    // Whisper norm: max over ALL frames, then max(x, mx-8)/4 + 1.
    double mx = -1e30;
    for (float v : logmel) {
        if (v > mx) {
            mx = v;
        }
    }
    std::vector<float> normed(logmel.size(), 0.0f);
    for (size_t i = 0; i < logmel.size(); ++i) {
        normed[i] = static_cast<float>(std::max(static_cast<double>(logmel[i]), mx - 8.0) / 4.0 + 1.0);
    }

    // _stack2: drop trailing odd frame, pair consecutive frames along mels.
    const int64_t T100_even = T100 & ~1LL;
    const int64_t T50       = T100_even / 2;
    feat_out.assign(static_cast<size_t>(T50) * static_cast<size_t>(feat_dim), 0.0f);
    for (int64_t j = 0; j < T50; ++j) {
        for (int m = 0; m < n_mels; ++m) {
            feat_out[static_cast<size_t>(j) * static_cast<size_t>(feat_dim) + static_cast<size_t>(m)] =
                normed[static_cast<size_t>(2 * j) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)];
            feat_out[static_cast<size_t>(j) * static_cast<size_t>(feat_dim) + static_cast<size_t>(n_mels + m)] =
                normed[static_cast<size_t>(2 * j + 1) * static_cast<size_t>(n_mels) + static_cast<size_t>(m)];
        }
    }

    mel_raw  = std::move(logmel);
    mel_norm = std::move(normed);
    return static_cast<int>(T50);
}

}  // namespace transcribe::asr4all
