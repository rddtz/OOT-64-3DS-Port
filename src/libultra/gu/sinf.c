#include "ultra64.h"
#include "z_math.h" // TODO: libultra should not have access to game-side headers

#ifdef __3DS__
/* PORT_DU_SWAPPED: du word pairs byte-word-swapped for the little-endian host.
 * N64/GC/iQue are big-endian and MUST keep the stock order so the ROM matches. */
static const du P[] = {
    { 0x00000000, 0x3FF00000 }, { 0xBC83656D, 0xBFC55554 }, { 0x3804C2A0, 0x3F8110ED },
    { 0xEEA56814, 0xBF29F6FF }, { 0x0E314BFE, 0x3EC5DBDF },
};

static const du rpi = { 0x6DC9C883, 0x3FD45F30 };

static const du pihi = { 0x50000000, 0x400921FB };

static const du pilo = { 0x611A6263, 0x3E6110B4 };
#else
static const du P[] = {
    { 0x3FF00000, 0x00000000 }, { 0xBFC55554, 0xBC83656D }, { 0x3F8110ED, 0x3804C2A0 },
    { 0xBF29F6FF, 0xEEA56814 }, { 0x3EC5DBDF, 0x0E314BFE },
};

static const du rpi = { 0x3FD45F30, 0x6DC9C883 };

static const du pihi = { 0x400921FB, 0x50000000 };

static const du pilo = { 0x3E6110B4, 0x611A6263 };
#endif

#ifdef __DSI__
/* PORT (2026-12-01): the DSi has no FPU and a double step costs about twice a float one in software. For
 * |angle| < 4096 the same polynomial runs in single precision, pi split in three so that the reduction stays
 * exact (max error 1.2e-7 against the libm result); larger angles keep the double path. */
#define SP1 -0.16666659550427756f
#define SP2 0.008333066246082155f
#define SP3 -1.980960290193795e-4f
#define SP4 2.605780637968037e-6f
#define RPI_F 0.318309886183790671538f
#define PI_HI_F 3.140625f
#define PI_MID_F 9.675025939941406e-4f
#define PI_LO_F 1.5099580252808664e-7f
static f32 Port_SinPoly(f32 x) {
    f32 x2 = x * x;
    return x + (x * x2) * (((SP4 * x2 + SP3) * x2 + SP2) * x2 + SP1);
}
#endif

static const fu zero = { 0x00000000 };

/**
 * @param angle radians
 * @return sin(angle)
 */
#ifdef __DSI__
static f32 Port_SinfCompute(f32 angle) {
#else
f32 sinf(f32 angle) {
#endif
    f64 dx;
    f64 xSq;
    f64 polyApprox;
    f64 dn;
    s32 n;
    f64 result;
    s32 ix = *(s32*)&angle;
    s32 xpt = (ix >> 22);

    xpt &= 0x1FF;

#ifdef __DSI__
    if (xpt < 0xFF) {
        return xpt >= 0xE6 ? Port_SinPoly(angle) : angle;
    }
    if (xpt < 0x116) {
        f32 fn = angle * RPI_F;
        f32 x;

        n = (fn >= 0.0f) ? (s32)(fn + 0.5f) : (s32)(fn - 0.5f);
        fn = (f32)n;
        x = angle - fn * PI_HI_F;
        x -= fn * PI_MID_F;
        x -= fn * PI_LO_F;
        return (n & 1) ? -Port_SinPoly(x) : Port_SinPoly(x);
    }
#endif

    if (xpt < 0xFF) {
        dx = angle;

        if (xpt >= 0xE6) {
            xSq = SQ(dx);
            polyApprox = ((P[4].d * xSq + P[3].d) * xSq + P[2].d) * xSq + P[1].d;
            result = dx + (dx * xSq) * polyApprox;
            return (f32)result;
        }
        return angle;
    }

    if (xpt < 0x136) {
        dx = angle;
        dn = dx * rpi.d;
        n = ROUND(dn);
        dn = n;

        dx -= dn * pihi.d;
        dx -= dn * pilo.d;
        xSq = SQ(dx);

        polyApprox = ((P[4].d * xSq + P[3].d) * xSq + P[2].d) * xSq + P[1].d;
        result = dx + (dx * xSq) * polyApprox;

        if (!(n & 1)) {
            return (f32)result;
        }
        return -(f32)result;
    }

    if (angle != angle) {
        return __libm_qnan_f;
    }
    return zero.f;
}

#ifdef __DSI__
/* DSi: memo of the last results by input bits: a draw function rotates many particles by the same angle, and a prop
 * that stands still by the same angles every frame. Game thread only. Entry 0 starts with a key that belongs to
 * another entry, so the zeroed table never matches. */
static struct {
    u32 key;
    f32 val;
} sSinfMemo[256] = { { 1, 0.0f } };

f32 sinf(f32 angle) {
    u32 b = *(u32*)&angle;
    u32 i = (b * 0x9E3779B1u) >> 24;

    if (sSinfMemo[i].key != b) {
        sSinfMemo[i].val = Port_SinfCompute(angle);
        sSinfMemo[i].key = b;
    }
    return sSinfMemo[i].val;
}
#endif
