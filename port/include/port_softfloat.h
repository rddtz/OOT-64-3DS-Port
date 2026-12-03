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

#endif
