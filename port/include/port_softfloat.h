#ifndef PORT_SOFTFLOAT_H
#define PORT_SOFTFLOAT_H
/* DSi (no FPU): float operations done on the bits, with the same results as the libgcc soft-float calls they
 * replace. dsi/src/game/dsi_fptest.c checks them against libgcc (DSI_FP_SELFTEST). */

/* (s32)(x * 65536.0f) on the float's bits, as libgcc's __aeabi_fmul and __aeabi_f2iz give it: the multiply by
 * 2^16 is exact unless it overflows (then +-inf), and the conversion truncates toward zero, gives 0 for NaN and
 * saturates out of range. Same result as the two calls for all 2^32 inputs (host check). */
static inline s32 Port_FToFix32(u32 b) {
    u32 e = (b >> 23) & 0xFF;
    u32 r;

    if (e < 127 - 16) {
        return 0; /* |x * 65536| < 1, zero and denormals */
    }
    if (e >= 158 - 16) {
        if (e == 0xFF && (b & 0x7FFFFF)) {
            return 0; /* NaN */
        }
        return (b & 0x80000000u) ? (s32)0x80000000u : 0x7FFFFFFF;
    }
    r = ((b << 8) | 0x80000000u) >> (158 - 16 - e);
    return (b & 0x80000000u) ? -(s32)r : (s32)r;
}

/* For a float x (bits b), a key k with (x < s) == (k < s) for every s16 s, as the soft-float compare of x with
 * (f32)s gives it: floor(x) for |x| < 65536, else -40000 or 40000; NaN gives 40000 (every compare false).
 * Checked on the host over all 2^32 inputs against floorf, and the compare over 7 * 10^10 (x, s) pairs. */
static inline s32 Port_FLtKeyS16(u32 b) {
    u32 e = (b >> 23) & 0xFF;
    u32 m, sh, ip;

    if (e < 127) { /* |x| < 1 */
        return ((b & 0x80000000u) && (b & 0x7FFFFFFFu)) ? -1 : 0;
    }
    if (e >= 127 + 16) { /* |x| >= 65536, inf, NaN */
        if (e == 0xFF && (b & 0x7FFFFF)) {
            return 40000;
        }
        return (b & 0x80000000u) ? -40000 : 40000;
    }
    m = (b & 0x7FFFFF) | 0x800000;
    sh = 150 - e;
    ip = m >> sh;
    if (b & 0x80000000u) {
        return -(s32)(ip + ((m & ((1u << sh) - 1)) != 0));
    }
    return (s32)ip;
}

/* Square-test thresholds: for a float center `a` and radius `r`, the s16 bounds where the float tests
 * `((f32)m - r) <= a` and `((f32)m + r) >= a` change value. Both sides are monotone in m (an exact s16 converted, then
 * one correctly rounded add), so `((f32)m - r) <= a` holds exactly for m <= T1 and `((f32)m + r) >= a` exactly for
 * m >= T2. The bounds are searched with those same float operations, starting at the float estimate.
 * Host check: full s16 sweeps for 40000 (a, r) pairs and 8 * 10^7 random cases, NaN/inf/denormals included. */
static inline s32 Port_SqPred(s32 lowSide, s32 m, f32 a, f32 r) {
    if (lowSide) {
        return ((f32)m - r) <= a;
    }
    return !(((f32)m + r) >= a);
}

/* the last m in [-32768, 32767] where the (prefix-true) predicate holds, -32769 if none */
static inline s32 Port_SqLast(s32 lowSide, f32 a, f32 r) {
    f32 est = lowSide ? a + r : a - r;
    s32 g = Port_FLtKeyS16(*(u32*)&est);
    s32 lo, hi, step;

    if (g < -32768) {
        g = -32768;
    } else if (g > 32767) {
        g = 32767;
    }
    if (Port_SqPred(lowSide, g, a, r)) {
        lo = g;
        step = 1;
        while (true) {
            hi = lo + step;
            if (hi >= 32767) {
                hi = 32767;
                if (Port_SqPred(lowSide, hi, a, r)) {
                    return 32767;
                }
                break;
            }
            if (!Port_SqPred(lowSide, hi, a, r)) {
                break;
            }
            lo = hi;
            step <<= 1;
        }
    } else {
        hi = g;
        step = 1;
        while (true) {
            lo = hi - step;
            if (lo <= -32768) {
                lo = -32768;
                if (!Port_SqPred(lowSide, lo, a, r)) {
                    return -32769;
                }
                break;
            }
            if (Port_SqPred(lowSide, lo, a, r)) {
                break;
            }
            hi = lo;
            step <<= 1;
        }
    }
    /* Port_SqPred(lo) true, Port_SqPred(hi) false, lo < hi */
    while (hi - lo > 1) {
        s32 mid = lo + ((hi - lo) >> 1);

        if (Port_SqPred(lowSide, mid, a, r)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

#endif
