/*
 * audio_microcode.c - C implementation of OoT's N64 audio RSP microcode (aspMain).
 * synthesis.c builds an Acmd list each audio frame (M_AUDTASK); on N64 the RSP executes it
 * into PCM in the AI buffer. Here the ARM11 does, synchronously, from PortAudio_RunTask.
 *
 * The per-command math follows the reference C implementation used by Ship of Harkinian
 * (soh/soh/mixer.c, derived from the sm64-port mixer), which is validated against OoT's
 * microcode. The command WORD decoding follows this repo's include/ultra64/abi.h macros and
 * synthesis.c's AudioSynth_* encoders.
 *
 * Endianness: everything the microcode touches in RDRAM is native (little-endian) s16 on the
 * port: codebooks and loop predictor states are byteswapped at soundfont load
 * (AudioLoad_ByteswapFont), and every other buffer (ADPCM/resample/filter states, reverb ring
 * buffers, AI buffers) is written only by this microcode or native game code. Compressed
 * sample data is consumed bytewise. So DMEM is native s16 and loads/saves are plain copies.
 *
 * Output: the AI buffer is handed to ndsp by osAiSetNextBuffer (src/audio/internal/os.c), the
 * same hand-off the N64 audio interface gets, so each engine frame is played whole.
 */
#include "ultra64.h"
#include "ultra64/abi.h"
#include <string.h>

extern void PortDbgX(const char* label, unsigned val);

int sPortAudioUcodeEnable = 1;
int gPortAudioSimd = 1; /* settings audio_simd=0: the scalar ADPCM / envelope / gain mixers (A/B on hardware) */

#define ROUND_UP_64(v) (((v) + 63) & ~63)
#define ROUND_UP_32(v) (((v) + 31) & ~31)
#define ROUND_UP_16(v) (((v) + 15) & ~15)
#define ROUND_UP_8(v) (((v) + 7) & ~7)
#define ROUND_DOWN_16(v) ((v) & ~0xf)

/* 4 KiB of RSP DMEM plus slack on both sides. Every DMEM length is capped at DMEM_SIZE
 * (DMEM_LEN) and addresses wrap at 4 KiB like the RSP's, so even a bogus command (the engine
 * can emit a ~64 KiB aClearBuffer when a note's play position runs past its loop end) stays
 * inside this array instead of trashing neighbouring variables. Writes are also capped at the end of the
 * array (DMEM_FIT; a no-op with the 3DS's 8 KiB slack). */
#define DMEM_SIZE 0x1000
#define DMEM_LEN(n) ((u32)(n) > DMEM_SIZE ? DMEM_SIZE : (u32)(n))
#if defined(__DSI__)
/* PORT PERF (DSi): DMEM in DTCM (no wait states, never evicted from the 4 KiB data cache), so the slack is
 * small: the resample writes 16 bytes before its input, the envmixer up to 0x1f0 bytes past 0xff0 */
#define DMEM_SLACK 0x20
#define DMEM_POST 0x200
#ifdef DSI_DMEM_DTCM /* ~3 ms/frame faster, but leaves the main stack (also in DTCM) only ~1.7 KB headroom */
#define DMEM_SECTION __attribute__((section(".sbss"), aligned(32)))
#else
#define DMEM_SECTION __attribute__((aligned(32)))
#endif
#else
#define DMEM_SLACK 0x2000
#define DMEM_POST 0x2000
#define DMEM_SECTION
#endif
static union {
    s16 as_s16[(DMEM_SLACK + DMEM_SIZE + DMEM_POST) / 2];
    u8 as_u8[DMEM_SLACK + DMEM_SIZE + DMEM_POST];
} sDmem DMEM_SECTION;
#if defined(__DSI__) && !defined(DSI_DMEM_DTCM)
/* PORT PERF (DSi): DMEM in DTCM (about 3 ms per game frame faster) without taking DTCM from the main stack: it lies at
 * the bottom of the stack's area, which only calls deeper than the audio task's reach, and nothing in DMEM outlives a
 * task. Each task checks the stack pointer and uses sDmem (main RAM) instead if it runs that deep itself; the margin
 * covers the task's own frames and interrupt handlers. */
extern u8 __dtcm_bss_end[];
#define DMEM_STACK_MARGIN 0x400
u8* const gPortDmemDtcmEnd = __dtcm_bss_end + sizeof(sDmem); /* dsi_stack_free scans above it */
static u8* sDmemBase = sDmem.as_u8;
#define DMEM_U8 sDmemBase
#else
#if defined(__DSI__)
extern u8 __dtcm_bss_end[];
u8* const gPortDmemDtcmEnd = __dtcm_bss_end; /* sDmem is in DTCM .sbss (DSI_DMEM_DTCM): dsi_stack_free starts here */
#endif
#define DMEM_U8 sDmem.as_u8
#endif
/* n capped so that n bytes written at DMEM address a stay in the array, in steps of g bytes */
#define DMEM_FIT(a, n, g)                                                                                     \
    ((s32)(n) < (s32)((DMEM_SIZE + DMEM_POST - ((a) & (DMEM_SIZE - 1))) & ~((g) - 1))                          \
         ? (s32)(n)                                                                                           \
         : (s32)((DMEM_SIZE + DMEM_POST - ((a) & (DMEM_SIZE - 1))) & ~((g) - 1)))
#define BUF_U8(a) (DMEM_U8 + DMEM_SLACK + ((a) & (DMEM_SIZE - 1)))
#define BUF_S16(a) ((s16*)BUF_U8((a) & ~1))

typedef s16 PortAdpcmState[16];

#if defined(__DSI__)
/* PORT PERF (DSi): the command state and the resample taps in DTCM: the ADPCM codebook is read for every 16 samples
 * and the taps for every resampled one, from main RAM they cost a bus access each time they are not cached */
#define AUDIO_DTCM(s) __attribute__((section(".dtcm.audio_" s)))
#else
#define AUDIO_DTCM(s)
#endif
static struct {
    u16 in;
    u16 out;
    u16 nbytes;
    u16 vol[2];
    u16 rate[2];
    u16 vol_wet;
    u16 rate_wet;
    s16* adpcm_loop_state;
    s16 adpcm_table[8][2][8];
    u16 filter_count;
    s16 filter[8];
} rspa AUDIO_DTCM("state");

#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
/* PORT PERF (2026-10-14): ADPCM coefficients packed for ARMv6 SMLAD, per codebook entry (table index) and output
 * sample j of an 8-sample group: word 0 = (tbl[0][j], tbl[1][j]) against (prev2, prev1), words 1..4 = the
 * coefficients of input pairs (ins[0], ins[1]) .. (ins[6], ins[7]): tbl[1][j - k - 1] for k < j, 0x800 (the
 * << 11) for k == j, 0 after. Built on first use after each LOADADPCM (bit sAdpcmPkValid). */
static u32 sAdpcmPk[8][8][5];
static u8 sAdpcmPkValid;
#endif

static const s16 resample_table[64][4] __attribute__((aligned(8))) AUDIO_DTCM("taps") = {
    { 0x0c39, 0x66ad, 0x0d46, 0xffdf }, { 0x0b39, 0x6696, 0x0e5f, 0xffd8 }, { 0x0a44, 0x6669, 0x0f83, 0xffd0 },
    { 0x095a, 0x6626, 0x10b4, 0xffc8 }, { 0x087d, 0x65cd, 0x11f0, 0xffbf }, { 0x07ab, 0x655e, 0x1338, 0xffb6 },
    { 0x06e4, 0x64d9, 0x148c, 0xffac }, { 0x0628, 0x643f, 0x15eb, 0xffa1 }, { 0x0577, 0x638f, 0x1756, 0xff96 },
    { 0x04d1, 0x62cb, 0x18cb, 0xff8a }, { 0x0435, 0x61f3, 0x1a4c, 0xff7e }, { 0x03a4, 0x6106, 0x1bd7, 0xff71 },
    { 0x031c, 0x6007, 0x1d6c, 0xff64 }, { 0x029f, 0x5ef5, 0x1f0b, 0xff56 }, { 0x022a, 0x5dd0, 0x20b3, 0xff48 },
    { 0x01be, 0x5c9a, 0x2264, 0xff3a }, { 0x015b, 0x5b53, 0x241e, 0xff2c }, { 0x0101, 0x59fc, 0x25e0, 0xff1e },
    { 0x00ae, 0x5896, 0x27a9, 0xff10 }, { 0x0063, 0x5720, 0x297a, 0xff02 }, { 0x001f, 0x559d, 0x2b50, 0xfef4 },
    { 0xffe2, 0x540d, 0x2d2c, 0xfee8 }, { 0xffac, 0x5270, 0x2f0d, 0xfedb }, { 0xff7c, 0x50c7, 0x30f3, 0xfed0 },
    { 0xff53, 0x4f14, 0x32dc, 0xfec6 }, { 0xff2e, 0x4d57, 0x34c8, 0xfebd }, { 0xff0f, 0x4b91, 0x36b6, 0xfeb6 },
    { 0xfef5, 0x49c2, 0x38a5, 0xfeb0 }, { 0xfedf, 0x47ed, 0x3a95, 0xfeac }, { 0xfece, 0x4611, 0x3c85, 0xfeab },
    { 0xfec0, 0x4430, 0x3e74, 0xfeac }, { 0xfeb6, 0x424a, 0x4060, 0xfeaf }, { 0xfeaf, 0x4060, 0x424a, 0xfeb6 },
    { 0xfeac, 0x3e74, 0x4430, 0xfec0 }, { 0xfeab, 0x3c85, 0x4611, 0xfece }, { 0xfeac, 0x3a95, 0x47ed, 0xfedf },
    { 0xfeb0, 0x38a5, 0x49c2, 0xfef5 }, { 0xfeb6, 0x36b6, 0x4b91, 0xff0f }, { 0xfebd, 0x34c8, 0x4d57, 0xff2e },
    { 0xfec6, 0x32dc, 0x4f14, 0xff53 }, { 0xfed0, 0x30f3, 0x50c7, 0xff7c }, { 0xfedb, 0x2f0d, 0x5270, 0xffac },
    { 0xfee8, 0x2d2c, 0x540d, 0xffe2 }, { 0xfef4, 0x2b50, 0x559d, 0x001f }, { 0xff02, 0x297a, 0x5720, 0x0063 },
    { 0xff10, 0x27a9, 0x5896, 0x00ae }, { 0xff1e, 0x25e0, 0x59fc, 0x0101 }, { 0xff2c, 0x241e, 0x5b53, 0x015b },
    { 0xff3a, 0x2264, 0x5c9a, 0x01be }, { 0xff48, 0x20b3, 0x5dd0, 0x022a }, { 0xff56, 0x1f0b, 0x5ef5, 0x029f },
    { 0xff64, 0x1d6c, 0x6007, 0x031c }, { 0xff71, 0x1bd7, 0x6106, 0x03a4 }, { 0xff7e, 0x1a4c, 0x61f3, 0x0435 },
    { 0xff8a, 0x18cb, 0x62cb, 0x04d1 }, { 0xff96, 0x1756, 0x638f, 0x0577 }, { 0xffa1, 0x15eb, 0x643f, 0x0628 },
    { 0xffac, 0x148c, 0x64d9, 0x06e4 }, { 0xffb6, 0x1338, 0x655e, 0x07ab }, { 0xffbf, 0x11f0, 0x65cd, 0x087d },
    { 0xffc8, 0x10b4, 0x6626, 0x095a }, { 0xffd0, 0x0f83, 0x6669, 0x0a44 }, { 0xffd8, 0x0e5f, 0x6696, 0x0b39 },
    { 0xffdf, 0x0d46, 0x66ad, 0x0c39 }
};

static inline s16 clamp16(s32 v) {
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    /* PORT PERF (2026-09-30): ARMv6 SSAT - saturate to 16 bits in one instruction (bit-exact with the
     * branches below; every mixer loop clamps each sample) */
    s32 r;
    __asm__("ssat %0, #16, %1" : "=r"(r) : "r"(v));
    return (s16)r;
#else
    if (v < -0x8000) {
        return -0x8000;
    } else if (v > 0x7fff) {
        return 0x7fff;
    }
    return (s16)v;
#endif
}

#if defined(__DSI__)
/* PORT PERF (DSi): ARMv5TE DSP paths for the ARM946E-S (no ARMv6 SIMD: no SSAT, SMLAD, QADD16). SMLAxy multiplies
 * two selected 16-bit halves and accumulates in one cycle; QADD saturates a 32-bit sum. All of them give the same
 * samples as the scalar loops (32-bit sums only where they provably cannot overflow, or wrap as the scalar ones do). */
/* acc += half(a) * half(b), the halves picked by constant flags (0 = bottom, 1 = top) */
static inline __attribute__((always_inline)) s32 mla16(u32 a, int at, u32 b, int bt, s32 acc) {
    if (at) return bt ? __builtin_arm_smlatt(a, b, acc) : __builtin_arm_smlatb(a, b, acc);
    return bt ? __builtin_arm_smlatb(b, a, acc) : __builtin_arm_smlabb(a, b, acc);
}
/* clamp16(v >> 15) for any s32 v: 2 * v saturated to 32 bits, top half */
#define SAT16_SHR15(v) (__builtin_arm_qadd((v), (v)) >> 16)
/* clamp16(v) without branches on ARM: (v >> 15) is 0 or -1 exactly when v fits */
static inline __attribute__((always_inline)) s32 sat16(s32 v) {
    if ((v >> 15) != (v >> 31)) v = (v >> 31) ^ 0x7fff;
    return v;
}
/* (a * bottom half of b) >> 16 of the 48-bit product (envelope volume x sample); SMULWB itself, as SMLAWB with 0
 * would hold a register at 0 */
#define SMULWB(a, b) ({ s32 r_; __asm__("smulwb %0, %1, %2" : "=r"(r_) : "r"(a), "r"(b)); r_; })
#endif

#if defined(__DSI__) && !defined(AUDIO_HW) /* AUDIO_HW: no mixing commands, ITCM is left to other code */
/* PORT PERF (DSi): the per-sample kernels run from ITCM (no wait states): from main RAM they missed the 8 KiB
 * instruction cache on every command, the game and renderer code evicting them between audio tasks (audio
 * 14.1 -> 10.8 ms per game frame, Kokiri bench 3253 -> 3148 vbl) */
#define AITCM __attribute__((section(".itcm.audio"), noinline))
#else
#define AITCM
#endif
/* ---- RDRAM address validation --------------------------------------------------------- */

/* libctru's svcQueryMemory, declared here because <3ds.h> clashes with ultra64.h's types */
typedef struct { unsigned base_addr, size, perm, state; } PortMemInfo;
extern int svcQueryMemory(PortMemInfo* info, unsigned* pageFlags, unsigned addr);

/* Is [addr, addr+len) readable+writable process memory? The engine can hand the microcode
 * out-of-range addresses (e.g. a note whose sample changed keeps a play position past the new
 * sample's loop end -> AudioLoad_DmaSampleData's size check wraps -> pointer ~2MB past a DMA
 * buffer). On N64 that just reads other RDRAM (garbage audio); on 3DS hardware unmapped memory
 * faults (Azahar only logs it). Regions are cached so this is ~free per command. */
static int ext_range_ok(u32 addr, u32 len) {
#ifdef __DSI__
    /* DSi: main RAM 0x02000000-0x02FFFFFF (16 MB) */
    return addr >= 0x02000000u && addr + len <= 0x03000000u && addr + len >= addr;
#endif
    static u32 sBase[4], sEnd[4];
    static int sNext = 0;
    PortMemInfo mi;
    unsigned pf;
    u32 end = addr + len;
    int i;
    if (end < addr) return 0;
    for (i = 0; i < 4; i++) {
        if (addr >= sBase[i] && end <= sEnd[i]) return 1;
    }
    if (svcQueryMemory(&mi, &pf, addr) < 0) return 0;
    if (mi.state == 0 /* MEMSTATE_FREE */ || (mi.perm & 3) != 3 /* R+W */) return 0;
    sBase[sNext] = mi.base_addr;
    sEnd[sNext] = mi.base_addr + mi.size;
    sNext = (sNext + 1) & 3;
    return end <= mi.base_addr + mi.size;
}

extern u8 gAudioHeap[];

static void* ext_ptr(u32 addr, u32 len) {
    addr &= 0x7FFFFFFFu;
    /* fast path: nearly everything (sample DMA buffers, states, reverb, AI buffers) is in the audio heap */
    if (addr >= (u32)gAudioHeap && addr + len >= addr && addr + len <= (u32)gAudioHeap + 0x38000u) {
        return (void*)(uintptr_t)addr;
    }
    if (addr < 0x00100000u || !ext_range_ok(addr, len)) {
        static unsigned sBadN = 0;
        if ((sBadN++ & 1023) == 0) PortDbgX("[audio] ucode: out-of-range RDRAM addr (ignored)", addr);
        return NULL;
    }
    return (void*)(uintptr_t)addr;
}

/* 16-sample state blocks (ADPCM/S8/resample/filter). An invalid pointer gets a scratch block
 * so the command still runs (from silence) instead of being skipped. */
static s16* ext_state(u32 addr) {
    static PortAdpcmState sScratch;
    s16* p = (s16*)ext_ptr(addr, sizeof(PortAdpcmState));
    if (p == NULL) {
        memset(sScratch, 0, sizeof(sScratch));
        return sScratch;
    }
    return p;
}

/* ---- commands ------------------------------------------------------------------------- */

static void aClearBufferImpl(u16 addr, s32 nbytes) {
    nbytes = DMEM_FIT(addr, DMEM_LEN(ROUND_UP_16(nbytes)), 16);
    memset(BUF_U8(addr), 0, nbytes);
}

static void aLoadBufferImpl(u32 src, u16 dest_addr, u16 nbytes) {
    const void* s;
    nbytes = DMEM_FIT(dest_addr, nbytes, 16);
    s = ext_ptr(src, nbytes);
    if (s == NULL) { /* N64 would load garbage; load silence */
        memset(BUF_U8(dest_addr), 0, nbytes);
        return;
    }
    memcpy(BUF_U8(dest_addr), s, nbytes);
}

static void aSaveBufferImpl(u16 source_addr, u32 dst, u16 nbytes) {
    void* d = ext_ptr(dst, ROUND_DOWN_16(nbytes));
    if (d == NULL) return;
    memcpy(d, BUF_S16(source_addr), ROUND_DOWN_16(nbytes));
}

static void aLoadADPCMImpl(u32 nbytes, u32 src) {
    const void* s;
    if (nbytes > sizeof(rspa.adpcm_table)) nbytes = sizeof(rspa.adpcm_table);
    s = ext_ptr(src, nbytes);
    if (s == NULL) return;
    memcpy(rspa.adpcm_table, s, nbytes);
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    sAdpcmPkValid = 0;
#endif
}

static void aSetBufferImpl(u16 in, u16 out, u16 nbytes) {
    rspa.in = in;
    rspa.out = out;
    rspa.nbytes = DMEM_LEN(nbytes);
}

static void aInterleaveImpl(u16 dest, u16 left, u16 right, u16 c) {
    int count = DMEM_FIT(dest, 2 * ROUND_UP_8(c), 16) / 16; /* 8 output samples each */
    s16* l = BUF_S16(left);
    s16* r = BUF_S16(right);
    s16* d = BUF_S16(dest);
    while (count > 0) {
        s16 l0 = *l++, l1 = *l++, l2 = *l++, l3 = *l++;
        s16 r0 = *r++, r1 = *r++, r2 = *r++, r3 = *r++;
        *d++ = l0; *d++ = r0;
        *d++ = l1; *d++ = r1;
        *d++ = l2; *d++ = r2;
        *d++ = l3; *d++ = r3;
        --count;
    }
}

static void aDMEMMoveImpl(u16 in_addr, u16 out_addr, s32 nbytes) {
    nbytes = DMEM_FIT(out_addr, DMEM_LEN(ROUND_UP_16(nbytes)), 16);
    memmove(BUF_U8(out_addr), BUF_U8(in_addr), nbytes);
}

static void aSetLoopImpl(u32 addr) {
    rspa.adpcm_loop_state = (s16*)ext_ptr(addr, sizeof(PortAdpcmState));
}

/* Decodes nbytes (a multiple of 32: two 8-sample groups per 9-byte or 5-byte frame) from in to out; out[-2] and
 * out[-1] hold the previous two samples. */
static void adpcm_dec_scalar(u8 flags, const u8* in, s16* out, s32 nbytes) {
    while (nbytes > 0) {
        int shift = *in >> 4;
        int table_index = *in++ & 0x7;
        s16(*tbl)[8] = rspa.adpcm_table[table_index];
        int i;

        for (i = 0; i < 2; i++) {
            s16 ins[8];
            s16 prev1 = out[-1];
            s16 prev2 = out[-2];
            int j, k;
            if (flags & 4) {
                for (j = 0; j < 2; j++) {
                    ins[j * 4] = (((s32)(*in >> 6) << 30) >> 30) << shift;
                    ins[j * 4 + 1] = ((((s32)(*in >> 4) & 0x3) << 30) >> 30) << shift;
                    ins[j * 4 + 2] = ((((s32)(*in >> 2) & 0x3) << 30) >> 30) << shift;
                    ins[j * 4 + 3] = ((((s32)*in++ & 0x3) << 30) >> 30) << shift;
                }
            } else {
                for (j = 0; j < 4; j++) {
                    ins[j * 2] = (((s32)(*in >> 4) << 28) >> 28) << shift;
                    ins[j * 2 + 1] = ((((s32)*in++ & 0xf) << 28) >> 28) << shift;
                }
            }
            for (j = 0; j < 8; j++) {
                s32 acc = tbl[0][j] * prev2 + tbl[1][j] * prev1 + (ins[j] << 11);
                for (k = 0; k < j; k++) {
                    acc += tbl[1][((j - k) - 1)] * ins[k];
                }
                acc >>= 11;
                *out++ = clamp16(acc);
            }
        }
        nbytes -= 16 * sizeof(s16);
    }
}

#if defined(__DSI__)
/* The sums of adpcm_dec_scalar with SMLAxy on packed pairs: codebook rows (t0[j], t1[j]), inputs ins[k] and the
 * two previous samples are 16-bit halves of words, the << 11 term is ins[j] * 0x800. The 32-bit accumulation
 * wraps exactly like the scalar s32 one. */
/* (2-bit frames, rare: main RAM; 4-bit ones take adpcm_arm) */
static void adpcm_dec_dsp(u8 flags, const u8* in, s16* out, s32 nbytes) {
    while (nbytes > 0) {
        u32 shift = *in >> 4;
        const u16* tb = (const u16*)rspa.adpcm_table[*in++ & 7];
        u32 T0[4], T1[4];
        int i, j, k;
#pragma GCC unroll 4
        for (j = 0; j < 4; j++) {
            T0[j] = tb[2 * j] | ((u32)tb[2 * j + 1] << 16);
            T1[j] = tb[8 + 2 * j] | ((u32)tb[8 + 2 * j + 1] << 16);
        }
        for (i = 0; i < 2; i++) {
            u32 I[4];
            u32 P = (u16)out[-2] | ((u32)(u16)out[-1] << 16); /* (prev2, prev1) */
            if (flags & 4) {
#pragma GCC unroll 2
                for (j = 0; j < 2; j++) {
                    u32 b = (u32)*in++ << 24;
                    I[2 * j] = ((u32)(((s32)b >> 30) << shift) & 0xffff) | ((u32)(((s32)(b << 2) >> 30) << shift) << 16);
                    I[2 * j + 1] =
                        ((u32)(((s32)(b << 4) >> 30) << shift) & 0xffff) | ((u32)(((s32)(b << 6) >> 30) << shift) << 16);
                }
            } else {
#pragma GCC unroll 4
                for (j = 0; j < 4; j++) {
                    u32 b = (u32)*in++ << 24;
                    I[j] = ((u32)(((s32)b >> 28) << shift) & 0xffff) | ((u32)(((s32)(b << 4) >> 28) << shift) << 16);
                }
            }
            /* samples j and j + 1 together: their sums alternate, so no SMLA waits for the previous one's result (the
             * terms of each sum are reordered, which wraps to the same s32) */
#pragma GCC unroll 4
            for (j = 0; j < 8; j += 2) {
                s32 a = mla16(T0[j >> 1], 0, P, 0, 0), b = mla16(T0[j >> 1], 1, P, 0, 0);
                a = mla16(T1[j >> 1], 0, P, 1, a), b = mla16(T1[j >> 1], 1, P, 1, b);
                a = mla16(I[j >> 1], 0, 0x800, 0, a), b = mla16(I[j >> 1], 1, 0x800, 0, b);
#pragma GCC unroll 8
                for (k = 0; k < j; k++) {
                    a = mla16(T1[(j - k - 1) >> 1], (j - k - 1) & 1, I[k >> 1], k & 1, a);
                    b = mla16(T1[(j - k) >> 1], (j - k) & 1, I[k >> 1], k & 1, b);
                }
                b = mla16(T1[0], 0, I[j >> 1], 0, b); /* k = j of sample j + 1 */
                out[0] = (s16)sat16(a >> 11);
                out[1] = (s16)sat16(b >> 11);
                out += 2;
            }
        }
        nbytes -= 16 * sizeof(s16);
    }
}
#endif

#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
static void adpcm_pack(int t) {
    const s16(*tbl)[8] = rspa.adpcm_table[t];
    int j, p;
    for (j = 0; j < 8; j++) {
        u32* w = sAdpcmPk[t][j];
        w[0] = (u16)tbl[0][j] | ((u32)(u16)tbl[1][j] << 16);
        for (p = 0; p < 4; p++) {
            u16 c[2];
            int h;
            for (h = 0; h < 2; h++) {
                int k = 2 * p + h;
                c[h] = k < j ? (u16)tbl[1][j - k - 1] : k == j ? 0x800 : 0;
            }
            w[1 + p] = c[0] | ((u32)c[1] << 16);
        }
    }
    sAdpcmPkValid |= 1 << t;
}

/* The same sums as adpcm_dec_scalar, two products per SMLAD: 28 instead of 44 multiplies per 8 samples. The
 * accumulations wrap modulo 2^32 in both (SMLAD only sets the Q flag), so the result is identical. */
static void adpcm_dec_smlad(u8 flags, const u8* in, s16* out, s32 nbytes) {
    while (nbytes > 0) {
        u32 shift = *in >> 4;
        int table_index = *in++ & 0x7;
        u32(*pk)[5];
        int i;
        if (!(sAdpcmPkValid & (1 << table_index))) adpcm_pack(table_index);
        pk = sAdpcmPk[table_index];

        for (i = 0; i < 2; i++) {
            u32 ip[4];
            u32 pp = (u16)out[-2] | ((u32)(u16)out[-1] << 16);
            int j;
            if (flags & 4) {
                for (j = 0; j < 2; j++) {
                    u32 b = (u32)*in++ << 24;
                    u32 v0 = (u16)(((s32)b >> 30) << shift), v1 = (u16)(((s32)(b << 2) >> 30) << shift);
                    u32 v2 = (u16)(((s32)(b << 4) >> 30) << shift), v3 = (u16)(((s32)(b << 6) >> 30) << shift);
                    ip[j * 2] = v0 | (v1 << 16);
                    ip[j * 2 + 1] = v2 | (v3 << 16);
                }
            } else {
                for (j = 0; j < 4; j++) {
                    u32 b = (u32)*in++ << 24;
                    ip[j] = (u16)(((s32)b >> 28) << shift) | ((u32)(u16)(((s32)(b << 4) >> 28) << shift) << 16);
                }
            }
            for (j = 0; j < 8; j++) {
                const u32* c = pk[j];
                s32 acc;
                int p;
                __asm__("smuad %0, %1, %2" : "=r"(acc) : "r"(pp), "r"(c[0]));
                for (p = 0; p <= (j >> 1); p++) {
                    __asm__("smlad %0, %1, %2, %0" : "+r"(acc) : "r"(ip[p]), "r"(c[1 + p]));
                }
                *out++ = clamp16(acc >> 11);
            }
        }
        nbytes -= 16 * sizeof(s16);
    }
}
#endif

#if defined(__DSI__)
/* adpcm_dec_dsp for 4-bit frames in hand-written ARM (ITCM), the same products in the same 32-bit wrapping sums: the
 * row-1 codebook pairs and the 4 packed input pairs stay in registers, the row-0 pairs on the stack; clamp16(acc >> 11)
 * in four instructions. in: the frames, out: after the two previous samples, nbytes: as adpcm_dec_dsp. */
static const void* const __attribute__((used)) rspa_adpcm_table_addr = rspa.adpcm_table;
AITCM static void __attribute__((naked, noinline)) adpcm_arm(const u8* in, s16* out, s32 nbytes) {
    __asm__ volatile(
"    push  {r4-r11, lr}\n"
"    sub   sp, sp, #28\n"
"    str   r0, [sp, #16]\n"
"    str   r2, [sp, #24]\n"
"    mov   r0, r1\n"
"    ldr   lr, =0x7fff\n"
"1:\n"
"    ldr   r1, [sp, #16]\n"
"    ldrb  r3, [r1], #1\n"
"    str   r1, [sp, #16]\n"
"    mov   r2, r3, lsr #4\n"
"    add   r2, r2, #16\n"
"    str   r2, [sp, #20]\n"
"    and   r3, r3, #7\n"
"    ldr   r1, =rspa_adpcm_table_addr\n"
"    ldr   r1, [r1]\n"
"    add   r1, r1, r3, lsl #5\n"
"    ldmia r1!, {r8-r11}\n"
"    stmia sp, {r8-r11}\n"
"    ldmia r1, {r4-r7}\n"
"    ldr   r1, [sp, #16]\n"
"    ldr   r2, [sp, #20]\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r8, r3, r12, lsr #16\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r9, r3, r12, lsr #16\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r10, r3, r12, lsr #16\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r11, r3, r12, lsr #16\n"
"    str   r1, [sp, #16]\n"
"    ldrh  r1, [r0, #-4]\n"
"    ldrh  r2, [r0, #-2]\n"
"    orr   r12, r1, r2, lsl #16\n"
"    ldr   r3, [sp, #0]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r4, r12, r1\n"
"    smlatt r2, r4, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r8, r3, r1\n"
"    smlatb r2, r8, r3, r2\n"
"    smlabb r2, r4, r8, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r3, [sp, #4]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r5, r12, r1\n"
"    smlatt r2, r5, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r9, r3, r1\n"
"    smlatb r2, r9, r3, r2\n"
"    smlatb r1, r4, r8, r1\n"
"    smlabb r2, r5, r8, r2\n"
"    smlabt r1, r4, r8, r1\n"
"    smlatt r2, r4, r8, r2\n"
"    smlabb r2, r4, r9, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r3, [sp, #8]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r6, r12, r1\n"
"    smlatt r2, r6, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r10, r3, r1\n"
"    smlatb r2, r10, r3, r2\n"
"    smlatb r1, r5, r8, r1\n"
"    smlabb r2, r6, r8, r2\n"
"    smlabt r1, r5, r8, r1\n"
"    smlatt r2, r5, r8, r2\n"
"    smlatb r1, r4, r9, r1\n"
"    smlabb r2, r5, r9, r2\n"
"    smlabt r1, r4, r9, r1\n"
"    smlatt r2, r4, r9, r2\n"
"    smlabb r2, r4, r10, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r3, [sp, #12]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r7, r12, r1\n"
"    smlatt r2, r7, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r11, r3, r1\n"
"    smlatb r2, r11, r3, r2\n"
"    smlatb r1, r6, r8, r1\n"
"    smlabb r2, r7, r8, r2\n"
"    smlabt r1, r6, r8, r1\n"
"    smlatt r2, r6, r8, r2\n"
"    smlatb r1, r5, r9, r1\n"
"    smlabb r2, r6, r9, r2\n"
"    smlabt r1, r5, r9, r1\n"
"    smlatt r2, r5, r9, r2\n"
"    smlatb r1, r4, r10, r1\n"
"    smlabb r2, r5, r10, r2\n"
"    smlabt r1, r4, r10, r1\n"
"    smlatt r2, r4, r10, r2\n"
"    smlabb r2, r4, r11, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r1, [sp, #16]\n"
"    ldr   r2, [sp, #20]\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r8, r3, r12, lsr #16\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r9, r3, r12, lsr #16\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r10, r3, r12, lsr #16\n"
"    ldrb  r3, [r1], #1\n"
"    mov   r12, r3, lsl #24\n"
"    mov   r12, r12, asr #28\n"
"    mov   r12, r12, lsl r2\n"
"    mov   r3, r3, lsl #28\n"
"    mov   r3, r3, asr #28\n"
"    mov   r3, r3, lsl r2\n"
"    orr   r11, r3, r12, lsr #16\n"
"    str   r1, [sp, #16]\n"
"    ldrh  r1, [r0, #-4]\n"
"    ldrh  r2, [r0, #-2]\n"
"    orr   r12, r1, r2, lsl #16\n"
"    ldr   r3, [sp, #0]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r4, r12, r1\n"
"    smlatt r2, r4, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r8, r3, r1\n"
"    smlatb r2, r8, r3, r2\n"
"    smlabb r2, r4, r8, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r3, [sp, #4]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r5, r12, r1\n"
"    smlatt r2, r5, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r9, r3, r1\n"
"    smlatb r2, r9, r3, r2\n"
"    smlatb r1, r4, r8, r1\n"
"    smlabb r2, r5, r8, r2\n"
"    smlabt r1, r4, r8, r1\n"
"    smlatt r2, r4, r8, r2\n"
"    smlabb r2, r4, r9, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r3, [sp, #8]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r6, r12, r1\n"
"    smlatt r2, r6, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r10, r3, r1\n"
"    smlatb r2, r10, r3, r2\n"
"    smlatb r1, r5, r8, r1\n"
"    smlabb r2, r6, r8, r2\n"
"    smlabt r1, r5, r8, r1\n"
"    smlatt r2, r5, r8, r2\n"
"    smlatb r1, r4, r9, r1\n"
"    smlabb r2, r5, r9, r2\n"
"    smlabt r1, r4, r9, r1\n"
"    smlatt r2, r4, r9, r2\n"
"    smlabb r2, r4, r10, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r3, [sp, #12]\n"
"    smulbb r1, r3, r12\n"
"    smultb r2, r3, r12\n"
"    smlabt r1, r7, r12, r1\n"
"    smlatt r2, r7, r12, r2\n"
"    mov   r3, #0x800\n"
"    smlabb r1, r11, r3, r1\n"
"    smlatb r2, r11, r3, r2\n"
"    smlatb r1, r6, r8, r1\n"
"    smlabb r2, r7, r8, r2\n"
"    smlabt r1, r6, r8, r1\n"
"    smlatt r2, r6, r8, r2\n"
"    smlatb r1, r5, r9, r1\n"
"    smlabb r2, r6, r9, r2\n"
"    smlabt r1, r5, r9, r1\n"
"    smlatt r2, r5, r9, r2\n"
"    smlatb r1, r4, r10, r1\n"
"    smlabb r2, r5, r10, r2\n"
"    smlabt r1, r4, r10, r1\n"
"    smlatt r2, r4, r10, r2\n"
"    smlabb r2, r4, r11, r2\n"
"    mov   r3, r1, asr #26\n"
"    teq   r3, r1, asr #31\n"
"    moveq r3, r1, asr #11\n"
"    eorne r3, lr, r1, asr #31\n"
"    strh  r3, [r0], #2\n"
"    mov   r3, r2, asr #26\n"
"    teq   r3, r2, asr #31\n"
"    moveq r3, r2, asr #11\n"
"    eorne r3, lr, r2, asr #31\n"
"    strh  r3, [r0], #2\n"
"    ldr   r1, [sp, #24]\n"
"    subs  r1, r1, #32\n"
"    str   r1, [sp, #24]\n"
"    bgt   1b\n"
"    add   sp, sp, #28\n"
"    pop   {r4-r11, pc}\n"
"    .ltorg\n"
);
}
#endif

static void aADPCMdecImpl(u8 flags, s16* state) {
    u8* in = BUF_U8(rspa.in);
    s16* out = BUF_S16(rspa.out);
    s32 nbytes = DMEM_FIT(rspa.out, ROUND_UP_32(rspa.nbytes) + 32, 32) - 32;
    if (flags & A_INIT) {
        memset(out, 0, 16 * sizeof(s16));
    } else if (flags & A_LOOP) {
        if (rspa.adpcm_loop_state != NULL) {
            memcpy(out, rspa.adpcm_loop_state, 16 * sizeof(s16));
        } else {
            memset(out, 0, 16 * sizeof(s16));
        }
    } else {
        memcpy(out, state, 16 * sizeof(s16));
    }
    out += 16;
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    if (gPortAudioSimd) adpcm_dec_smlad(flags, in, out, nbytes);
    else
#elif defined(__DSI__)
    if (gPortAudioSimd && !(flags & 4) && nbytes > 0) adpcm_arm(in, out, nbytes);
    else if (gPortAudioSimd) adpcm_dec_dsp(flags, in, out, nbytes);
    else
#endif
    adpcm_dec_scalar(flags, in, out, nbytes);
    out += (nbytes > 0 ? nbytes : 0) / (s32)sizeof(s16);
    memcpy(state, out - 16, 16 * sizeof(s16));
}

#if defined(__DSI__)
/* The resampler's inner loop in hand-scheduled ARM (ITCM): the sums of the C loop below, each tap rounded on its own,
 * with the loads issued well ahead of their use (the ARM946E-S stalls on a halfword load or a multiply used by the
 * next instruction). The position is kept as fraction << 16 so the integer step comes from the carry. */
typedef struct {
    s16* out;
    s16* in;
    u32 frac;     /* position fraction << 16 */
    u32 stepFrac; /* step fraction << 16 */
    u32 stepInt;  /* integer part of the step: 0 or 1 */
    s32 n;        /* samples, a multiple of 4 */
    const void* tbl;
} PortResampleArgs;
AITCM static void __attribute__((naked)) resample_arm(PortResampleArgs* a) {
    __asm__ volatile(
"    push  {r0, r4-r11, lr}\n"
"    ldr   r1, [r0, #0]\n"
"    ldr   r2, [r0, #4]\n"
"    ldr   r3, [r0, #8]\n"
"    ldr   r4, [r0, #12]\n"
"    ldr   r5, [r0, #16]\n"
"    ldr   lr, [r0, #20]\n"
"    ldr   r6, [r0, #24]\n"
"    mov   r7, #0x4000\n"
"    mov   r8, r3, lsr #26\n"
"    add   r8, r6, r8, lsl #3\n"
"    cmp   r5, #0\n"
"    bne   2f\n"
"1:\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    subs  lr, lr, #4\n"
"    bgt   1b\n"
"    b     3f\n"
"2:\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    add   r2, r2, #2\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    add   r2, r2, #2\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    add   r2, r2, #2\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    ldr   r9, [r8]\n"
"    ldrsh r0, [r2]\n"
"    ldr   r10, [r8, #4]\n"
"    ldrsh r11, [r2, #2]\n"
"    ldrsh r12, [r2, #4]\n"
"    ldrsh r5, [r2, #6]\n"
"    adds  r3, r3, r4\n"
"    smlabb r0, r0, r9, r7\n"
"    add   r2, r2, #2\n"
"    smlabt r11, r11, r9, r7\n"
"    addcs r2, r2, #2\n"
"    smlabb r12, r12, r10, r7\n"
"    mov   r8, r3, lsr #26\n"
"    smlabt r5, r5, r10, r7\n"
"    add   r8, r6, r8, lsl #3\n"
"    mov   r0, r0, asr #15\n"
"    add   r0, r0, r11, asr #15\n"
"    add   r0, r0, r12, asr #15\n"
"    add   r0, r0, r5, asr #15\n"
"    mov   r0, r0, lsl #15\n"
"    qadd  r0, r0, r0\n"
"    mov   r0, r0, asr #16\n"
"    strh  r0, [r1], #2\n"
"    subs  lr, lr, #4\n"
"    bgt   2b\n"
"3:\n"
"    pop   {r0}\n"
"    str   r2, [r0, #4]\n"
"    str   r3, [r0, #8]\n"
"    pop   {r4-r11, pc}\n"
);
}
#endif

static s16* __attribute__((noinline)) resample_scalar(s16* in, s16* out, u16 pitch, u32* acc, s32 nbytes) {
    u32 pitch_accumulator = *acc;
    const s16* tbl;
    s32 sample;
    int i;
    do {
        for (i = 0; i < 8; i++) {
            tbl = resample_table[pitch_accumulator * 64 >> 16];
            sample = ((in[0] * tbl[0] + 0x4000) >> 15) + ((in[1] * tbl[1] + 0x4000) >> 15) +
                     ((in[2] * tbl[2] + 0x4000) >> 15) + ((in[3] * tbl[3] + 0x4000) >> 15);
            *out++ = clamp16(sample);

            pitch_accumulator += (pitch << 1);
            in += pitch_accumulator >> 16;
            pitch_accumulator %= 0x10000;
        }
        nbytes -= 8 * sizeof(s16);
    } while (nbytes > 0);
    *acc = pitch_accumulator;
    return in;
}

AITCM static void aResampleImpl(u8 flags, u16 pitch, s16* state) {
    s16 tmp[16];
    s16* in_initial = BUF_S16(rspa.in);
    s16* in = in_initial;
    s16* out = BUF_S16(rspa.out);
    s32 nbytes = DMEM_FIT(rspa.out, ROUND_UP_16(rspa.nbytes), 16);
    u32 pitch_accumulator;
    int i;

    if (flags & A_INIT) {
        memset(tmp, 0, 5 * sizeof(s16));
    } else {
        memcpy(tmp, state, 16 * sizeof(s16));
    }
    if (flags & 2) {
        memcpy(in - 8, tmp + 8, 8 * sizeof(s16));
        /* the state saved below keeps -15..0 here; a bogus one must not move the input out of DMEM */
        if (tmp[5] >= -15 && tmp[5] <= 0) in -= tmp[5] / (s32)sizeof(s16);
    }
    in -= 4;
    pitch_accumulator = (u16)tmp[4];
    memcpy(in, tmp, 4 * sizeof(s16));

#if defined(__DSI__)
    if (gPortAudioSimd) {
        PortResampleArgs a;
        u32 step = (u32)pitch << 1;
        a.out = out;
        a.in = in;
        a.frac = pitch_accumulator << 16;
        a.stepFrac = step << 16;
        a.stepInt = step >> 16;
        a.n = nbytes > 0 ? (nbytes + 15) / 16 * 8 : 8; /* the C loop's do-while: 8 samples per 16 bytes, at least 8 */
        a.tbl = resample_table;
        resample_arm(&a);
        in = a.in;
        pitch_accumulator = a.frac >> 16;
    } else
#endif
    in = resample_scalar(in, out, pitch, &pitch_accumulator, nbytes);

    state[4] = (s16)pitch_accumulator;
    memcpy(state, in, 4 * sizeof(s16));
    i = (in - in_initial + 4) & 7;
    in -= i;
    if (i != 0) {
        i = -8 - i;
    }
    state[5] = i;
    memcpy(state + 8, in, 8 * sizeof(s16));
}

static void aEnvSetup1Impl(u8 initial_vol_wet, u16 rate_wet, u16 rate_left, u16 rate_right) {
    rspa.vol_wet = (u16)(initial_vol_wet << 8);
    rspa.rate_wet = rate_wet;
    rspa.rate[0] = rate_left;
    rspa.rate[1] = rate_right;
}

static void aEnvSetup2Impl(u16 initial_vol_left, u16 initial_vol_right) {
    rspa.vol[0] = initial_vol_left;
    rspa.vol[1] = initial_vol_right;
}

typedef struct {
    s16* in;
    s16* dry[2];
    s16* wet[2];
    s16 negs[4];
    int swapped[2];
    int n;
    u16 vols[2], rates[2], vol_wet, rate_wet;
} PortEnvMix;

static void envmix_scalar(PortEnvMix e) {
    int i, j;
    do {
        for (i = 0; i < 8; i++) {
            s16 samples[2] = { *e.in, *e.in };
            e.in++;
            for (j = 0; j < 2; j++) {
                samples[j] = (s16)((samples[j] * e.vols[j] >> 16) ^ e.negs[j]);
            }
            for (j = 0; j < 2; j++) {
                *e.dry[j] = clamp16(*e.dry[j] + samples[j]);
                e.dry[j]++;
                *e.wet[j] = clamp16(*e.wet[j] + ((samples[e.swapped[j]] * e.vol_wet >> 16) ^ e.negs[2 + j]));
                e.wet[j]++;
            }
        }
        e.vols[0] += e.rates[0];
        e.vols[1] += e.rates[1];
        e.vol_wet += e.rate_wet;
        e.n -= 8;
    } while (e.n > 0);
}

#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
/* (a * signed bottom/top half of b) >> 16, from the 48-bit product: for a u16 volume and an s16 sample this is the
 * scalar loop's (sample * vol) >> 16 */
#define SMULWB(a, b) ({ s32 r_; __asm__("smulwb %0, %1, %2" : "=r"(r_) : "r"(a), "r"(b)); r_; })
#define SMULWT(a, b) ({ s32 r_; __asm__("smulwt %0, %1, %2" : "=r"(r_) : "r"(a), "r"(b)); r_; })
#define PKHBT16(lo, hi) ({ u32 r_; __asm__("pkhbt %0, %1, %2, lsl #16" : "=r"(r_) : "r"(lo), "r"(hi)); r_; })

/* PORT PERF (2026-10-14): two samples per step in 32-bit words: SMULWB/SMULWT scale both samples of a word,
 * PKHBT packs the halves, one EOR applies the sign flip to both (it is bitwise), QADD16 = clamp16(a + b) per half.
 * Needs every buffer 4-byte aligned. */
static void envmix_simd(PortEnvMix e) {
    const u32* in = (const u32*)e.in;
    u32* d0 = (u32*)e.dry[0];
    u32* d1 = (u32*)e.dry[1];
    u32* w0 = (u32*)e.wet[0];
    u32* w1 = (u32*)e.wet[1];
    u32 n0 = (u16)e.negs[0] * 0x10001u, n1 = (u16)e.negs[1] * 0x10001u;
    u32 n2 = (u16)e.negs[2] * 0x10001u, n3 = (u16)e.negs[3] * 0x10001u;
    int sw = e.swapped[0];
    u32 v0 = e.vols[0], v1 = e.vols[1], vw = e.vol_wet;
    do {
        int i;
        for (i = 0; i < 4; i++) {
            u32 x = *in++;
            u32 l = PKHBT16(SMULWB(v0, x), SMULWT(v0, x)) ^ n0;
            u32 r = PKHBT16(SMULWB(v1, x), SMULWT(v1, x)) ^ n1;
            u32 a = sw ? r : l, b = sw ? l : r; /* wet[0] takes samples[swapped[0]], wet[1] the other */
            u32 wl = PKHBT16(SMULWB(vw, a), SMULWT(vw, a)) ^ n2;
            u32 wr = PKHBT16(SMULWB(vw, b), SMULWT(vw, b)) ^ n3;
            u32 t;
            /* the scalar loop's order (dry, wet per side), so aliased buffers saturate the same way */
            t = *d0; __asm__("qadd16 %0, %0, %1" : "+r"(t) : "r"(l)); *d0++ = t;
            t = *w0; __asm__("qadd16 %0, %0, %1" : "+r"(t) : "r"(wl)); *w0++ = t;
            t = *d1; __asm__("qadd16 %0, %0, %1" : "+r"(t) : "r"(r)); *d1++ = t;
            t = *w1; __asm__("qadd16 %0, %0, %1" : "+r"(t) : "r"(wr)); *w1++ = t;
        }
        v0 = (u16)(v0 + e.rates[0]);
        v1 = (u16)(v1 + e.rates[1]);
        vw = (u16)(vw + e.rate_wet);
        e.n -= 8;
    } while (e.n > 0);
}
#endif

#if defined(__DSI__)
/* clamp16(lo half of d + c0) | clamp16(hi half of d + c1) << 16 for s16 values c0, c1: QADD saturates the halves
 * moved to the top of a word (the hi lane keeps d's low half below it: no carry, since c1 << 16 ends in zeros) */
static inline __attribute__((always_inline)) u32 addsat2(u32 d, s32 c0, s32 c1) {
    s32 lo = __builtin_arm_qadd((s32)(d << 16), (s32)((u32)c0 << 16));
    s32 hi = __builtin_arm_qadd((s32)d, (s32)((u32)c1 << 16));
    return ((u32)hi & 0xffff0000u) | ((u32)lo >> 16);
}
#define SMULWT(a, b) ({ s32 r_; __asm__("smulwt %0, %1, %2" : "=r"(r_) : "r"(a), "r"(b)); r_; })

/* envmix_scalar two samples per word (every buffer 4-byte aligned): SMULWB/SMULWT give (sample * vol) >> 16 of each
 * half, addsat2 the clamped sums. A side whose volume, ramp and sign flip are all 0 only adds zeros and is skipped
 * (clamp16(x + 0) == x). The flags are constants in the common variants. */
static inline __attribute__((always_inline)) void envmix_dsp_body(PortEnvMix* e, int dry0_on, int dry1_on, int wet_on,
                                                                  int sw, int neg) {
    const u32* in = (const u32*)e->in;
    u32* d0 = (u32*)e->dry[0];
    u32* d1 = (u32*)e->dry[1];
    u32* w0 = (u32*)e->wet[0];
    u32* w1 = (u32*)e->wet[1];
    s32 n0 = e->negs[0], n1 = e->negs[1], n2 = e->negs[2], n3 = e->negs[3];
    u32 v0 = e->vols[0], v1 = e->vols[1], vw = e->vol_wet;
    int n = e->n;
    do {
        int i;
        for (i = 0; i < 4; i++) {
            u32 x = *in++;
            s32 l0 = SMULWB(v0, x), l1 = SMULWT(v0, x);
            s32 r0 = SMULWB(v1, x), r1 = SMULWT(v1, x);
            if (neg) l0 ^= n0, l1 ^= n0, r0 ^= n1, r1 ^= n1;
            if (dry0_on) *d0 = addsat2(*d0, l0, l1);
            d0++;
            if (wet_on) {
                s32 a0 = SMULWB(vw, sw ? r0 : l0), a1 = SMULWB(vw, sw ? r1 : l1);
                if (neg) a0 ^= n2, a1 ^= n2;
                *w0 = addsat2(*w0, a0, a1);
            }
            w0++;
            if (dry1_on) *d1 = addsat2(*d1, r0, r1);
            d1++;
            if (wet_on) {
                s32 b0 = SMULWB(vw, sw ? l0 : r0), b1 = SMULWB(vw, sw ? l1 : r1);
                if (neg) b0 ^= n3, b1 ^= n3;
                *w1 = addsat2(*w1, b0, b1);
            }
            w1++;
        }
        v0 = (u16)(v0 + e->rates[0]);
        v1 = (u16)(v1 + e->rates[1]);
        vw = (u16)(vw + e->rate_wet);
        n -= 8;
    } while (n > 0);
}

/* rare (a sign flip or one side silent): left in main RAM, ITCM is full */
static void __attribute__((noinline)) envmix_dsp_any(PortEnvMix* e, int dry0, int dry1, int wet) {
    envmix_dsp_body(e, dry0, dry1, wet, e->swapped[0], 1);
}

AITCM static void envmix_dsp(PortEnvMix e) {
    int dry0 = (e.vols[0] | e.rates[0] | e.negs[0]) != 0;
    int dry1 = (e.vols[1] | e.rates[1] | e.negs[1]) != 0;
    int wet = (e.vol_wet | e.rate_wet | e.negs[2] | e.negs[3]) != 0;
    if ((e.negs[0] | e.negs[1] | e.negs[2] | e.negs[3]) != 0 || !dry0 || !dry1) {
        if (dry0 || dry1 || wet) envmix_dsp_any(&e, dry0, dry1, wet);
    } else if (!wet) {
        envmix_dsp_body(&e, 1, 1, 0, 0, 0);
    } else if (e.swapped[0]) {
        envmix_dsp_body(&e, 1, 1, 1, 1, 0);
    } else {
        envmix_dsp_body(&e, 1, 1, 1, 0, 0);
    }
}
#endif

AITCM static void aEnvMixerImpl(u16 in_addr, u16 n_samples, int swap_reverb, int neg_3, int neg_2, int neg_left,
                          int neg_right, u32 wet_dry_addr) {
    PortEnvMix e;
    e.in = BUF_S16(in_addr);
    e.dry[0] = BUF_S16(((wet_dry_addr >> 24) & 0xFF) << 4);
    e.dry[1] = BUF_S16(((wet_dry_addr >> 16) & 0xFF) << 4);
    e.wet[0] = BUF_S16(((wet_dry_addr >> 8) & 0xFF) << 4);
    e.wet[1] = BUF_S16(((wet_dry_addr) & 0xFF) << 4);
    e.negs[0] = neg_left ? -1 : 0;
    e.negs[1] = neg_right ? -1 : 0;
    e.negs[2] = neg_3 ? -4 : 0;
    e.negs[3] = neg_2 ? -2 : 0;
    e.swapped[0] = swap_reverb ? 1 : 0;
    e.swapped[1] = swap_reverb ? 0 : 1;
    e.n = ROUND_UP_16(n_samples);
    e.vols[0] = rspa.vol[0];
    e.vols[1] = rspa.vol[1];
    e.rates[0] = rspa.rate[0];
    e.rates[1] = rspa.rate[1];
    e.vol_wet = rspa.vol_wet;
    e.rate_wet = rspa.rate_wet;
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    if (gPortAudioSimd && (((uintptr_t)e.in | (uintptr_t)e.dry[0] | (uintptr_t)e.dry[1] | (uintptr_t)e.wet[0] | (uintptr_t)e.wet[1]) &
         3) == 0) {
        envmix_simd(e);
        return;
    }
#elif defined(__DSI__)
    if (gPortAudioSimd && (((uintptr_t)e.in | (uintptr_t)e.dry[0] | (uintptr_t)e.dry[1] | (uintptr_t)e.wet[0] |
                            (uintptr_t)e.wet[1]) & 3) == 0) {
        envmix_dsp(e);
        return;
    }
#endif
    envmix_scalar(e);
}

static void mix_scalar(s32 nbytes, s16 gain, s16* in, s16* out) {
    int i;
    s32 sample;

    if (gain == -0x8000) {
        while (nbytes > 0) {
            for (i = 0; i < 16; i++) {
                sample = *out - *in++;
                *out++ = clamp16(sample);
            }
            nbytes -= 16 * sizeof(s16);
        }
    }

    while (nbytes > 0) {
        for (i = 0; i < 16; i++) {
            sample = ((*out * 0x7fff + *in++ * gain) + 0x4000) >> 15;
            *out++ = clamp16(sample);
        }
        nbytes -= 16 * sizeof(s16);
    }
}

#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
/* PORT PERF (2026-10-14): two samples per word: (out, in) pairs against (0x7fff, gain) with SMLAD, the -0x8000
 * case with QSUB16 (= clamp16(out - in) per half). Needs both buffers 4-byte aligned. */
static void mix_simd(s32 nbytes, s16 gain, s16* in_s, s16* out_s) {
    const u32* in = (const u32*)in_s;
    u32* out = (u32*)out_s;
    u32 g = 0x7fff | ((u32)(u16)gain << 16);
    s32 words = nbytes > 0 ? nbytes / 4 : 0;
    if (gain == -0x8000) {
        for (; words > 0; words--) {
            u32 t = *out;
            __asm__("qsub16 %0, %0, %1" : "+r"(t) : "r"(*in++));
            *out++ = t;
        }
        return;
    }
    for (; words > 0; words--) {
        u32 o = *out, x = *in++, p0, p1;
        s32 a0, a1;
        __asm__("pkhbt %0, %1, %2, lsl #16" : "=r"(p0) : "r"(o), "r"(x)); /* (out0, in0) */
        __asm__("pkhtb %0, %1, %2, asr #16" : "=r"(p1) : "r"(x), "r"(o)); /* (out1, in1) */
        __asm__("smlad %0, %1, %2, %3" : "=r"(a0) : "r"(p0), "r"(g), "r"(0x4000));
        __asm__("smlad %0, %1, %2, %3" : "=r"(a1) : "r"(p1), "r"(g), "r"(0x4000));
        *out++ = (u16)clamp16(a0 >> 15) | ((u32)(u16)clamp16(a1 >> 15) << 16);
    }
}
#endif

#if defined(__DSI__)
/* mix_scalar with SMLABB: out * 0x7fff + in * gain + 0x4000 never overflows 32 bits for gain != -0x8000, and
 * SAT16_SHR15 is clamp16(sum >> 15). Two samples per word (both buffers 4-byte aligned). */
AITCM static void mix_dsp(s32 nbytes, s16 gain, s16* in_s, s16* out_s) {
    const u32* in = (const u32*)in_s;
    u32* out = (u32*)out_s;
    u32 g = (u16)gain;
    s32 words = nbytes > 0 ? nbytes / 4 : 0;
    if (gain == -0x8000) {
        for (; words > 0; words--) {
            u32 o = *out, x = *in++;
            s32 lo = sat16((s32)(s16)o - (s16)x);
            s32 hi = sat16(((s32)o >> 16) - ((s32)x >> 16));
            *out++ = (u16)lo | ((u32)hi << 16);
        }
        return;
    }
    for (; words > 0; words--) {
        u32 o = *out, x = *in++;
        s32 a0 = __builtin_arm_smlabb(x, g, __builtin_arm_smlabb(o, 0x7fff, 0x4000));
        s32 a1 = __builtin_arm_smlatb(x, g, __builtin_arm_smlatb(o, 0x7fff, 0x4000));
        *out++ = ((u32)SAT16_SHR15(a0) & 0xffff) | ((u32)SAT16_SHR15(a1) << 16);
    }
}
#endif

AITCM static void aMixImpl(u16 count, s16 gain, u16 in_addr, u16 out_addr) {
    s32 nbytes = DMEM_FIT(out_addr, ROUND_UP_32(ROUND_DOWN_16(count << 4)), 32);
    s16* in = BUF_S16(in_addr);
    s16* out = BUF_S16(out_addr);
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    if (gPortAudioSimd && (((uintptr_t)in | (uintptr_t)out) & 3) == 0) {
        mix_simd(nbytes, gain, in, out);
        return;
    }
#elif defined(__DSI__)
    if (gPortAudioSimd && (((uintptr_t)in | (uintptr_t)out) & 3) == 0) {
        mix_dsp(nbytes, gain, in, out);
        return;
    }
#endif
    mix_scalar(nbytes, gain, in, out);
}

/* not used by OoT's sequences or sound effects: left in main RAM, ITCM is full */
static void aS8DecImpl(u8 flags, s16* state) {
    u8* in = BUF_U8(rspa.in);
    s16* out = BUF_S16(rspa.out);
    s32 nbytes = DMEM_FIT(rspa.out, ROUND_UP_32(rspa.nbytes) + 32, 32) - 32;
    int i;
    if (flags & A_INIT) {
        memset(out, 0, 16 * sizeof(s16));
    } else if (flags & A_LOOP) {
        if (rspa.adpcm_loop_state != NULL) {
            memcpy(out, rspa.adpcm_loop_state, 16 * sizeof(s16));
        } else {
            memset(out, 0, 16 * sizeof(s16));
        }
    } else {
        memcpy(out, state, 16 * sizeof(s16));
    }
    out += 16;

    while (nbytes > 0) {
        for (i = 0; i < 16; i++) {
            *out++ = (s16)(*in++ << 8);
        }
        nbytes -= 16 * sizeof(s16);
    }
    memcpy(state, out - 16, 16 * sizeof(s16));
}

static void aAddMixerImpl(u16 count, u16 in_addr, u16 out_addr) {
    s16* in = BUF_S16(in_addr);
    s16* out = BUF_S16(out_addr);
    s32 nbytes = DMEM_FIT(out_addr, ROUND_UP_64(ROUND_DOWN_16(count)), 32);
    int i;

    do {
        for (i = 0; i < 16; i++) {
            *out = clamp16(*out + *in++);
            out++;
        }
        nbytes -= 16 * sizeof(s16);
    } while (nbytes > 0);
}

static void aDuplicateImpl(u16 count, u16 in_addr, u16 out_addr) {
    u8* in = BUF_U8(in_addr);
    u8* out = BUF_U8(out_addr);
    u8 tmp[128];
    memcpy(tmp, in, 128);
    do {
        memcpy(out, tmp, 128);
        out += 128;
    } while (count-- > 0 && out < DMEM_U8 + sizeof(sDmem) - 128);
}

static void aResampleZohImpl(u16 pitch, u16 start_fract) {
    s16* in = BUF_S16(rspa.in);
    s16* out = BUF_S16(rspa.out);
    s32 nbytes = DMEM_FIT(rspa.out, ROUND_UP_8(rspa.nbytes), 8);
    u32 pos = start_fract;
    u32 pitch_add = pitch << 2;
    int i;

    do {
        for (i = 0; i < 4; i++) {
            *out++ = in[pos >> 17];
            pos += pitch_add;
        }
        nbytes -= 4 * sizeof(s16);
    } while (nbytes > 0);
}

AITCM static void aInterlImpl(u16 in_addr, u16 out_addr, u16 n_samples) {
    s16* in = BUF_S16(in_addr);
    s16* out = BUF_S16(out_addr);
    int n = DMEM_FIT(out_addr, DMEM_LEN(ROUND_UP_8(n_samples) * 2), 16) / 2; /* samples out; reads twice as many */
    int i;

    do {
        for (i = 0; i < 8; i++) {
            *out++ = *in++;
            in++;
        }
        n -= 8;
    } while (n > 0);
}

#if defined(__DSI__)
/* one output word: the even and odd sums interleaved, so each SMLA does not wait for the previous one's result */
#define FIR_PAIR(dst, a, b, c, d, e)                                                                           \
    {                                                                                                          \
        s32 ev = 0x4000, od = 0x4000;                                                                          \
        ev = mla16(a, 0, F3, 1, ev), od = mla16(a, 1, F3, 1, od);                                              \
        ev = mla16(a, 1, F3, 0, ev), od = mla16(b, 0, F3, 0, od);                                              \
        ev = mla16(b, 0, F2, 1, ev), od = mla16(b, 1, F2, 1, od);                                              \
        ev = mla16(b, 1, F2, 0, ev), od = mla16(c, 0, F2, 0, od);                                              \
        ev = mla16(c, 0, F1, 1, ev), od = mla16(c, 1, F1, 1, od);                                              \
        ev = mla16(c, 1, F1, 0, ev), od = mla16(d, 0, F1, 0, od);                                              \
        ev = mla16(d, 0, F0, 1, ev), od = mla16(d, 1, F0, 1, od);                                              \
        ev = mla16(d, 1, F0, 0, ev), od = mla16(e, 0, F0, 0, od);                                              \
        dst = FIR_PACK(ev, od);                                                                                \
    }
#define FIR_PACK(lo, hi) (((u32)SAT16_SHR15(lo) & 0xffff) | ((u32)SAT16_SHR15(hi) << 16))
/* filter_dsp for a single tap f[3] = c (the identity filter of lowpass cutoff 0, 42% of the filter commands on the
 * title screen): out[i] = clamp16((tmp[i + 4] * c + 0x4000) >> 15), a 4-sample delay */
AITCM static void filter1_dsp(s16* buf, int count, s16* hist, s32 c) {
    u32* p = (u32*)buf;
    u32 X2 = (u16)hist[4] | ((u32)(u16)hist[5] << 16), X3 = (u16)hist[6] | ((u32)(u16)hist[7] << 16);
    u32 X4, X5, X6, X7;
    do {
        X4 = p[0], X5 = p[1], X6 = p[2], X7 = p[3];
        p[0] = FIR_PACK(mla16(X2, 0, c, 0, 0x4000), mla16(X2, 1, c, 0, 0x4000));
        p[1] = FIR_PACK(mla16(X3, 0, c, 0, 0x4000), mla16(X3, 1, c, 0, 0x4000));
        p[2] = FIR_PACK(mla16(X4, 0, c, 0, 0x4000), mla16(X4, 1, c, 0, 0x4000));
        p[3] = FIR_PACK(mla16(X5, 0, c, 0, 0x4000), mla16(X5, 1, c, 0, 0x4000));
        X2 = X6, X3 = X7;
        p += 4;
        count -= 8 * sizeof(s16);
    } while (count > 0);
    hist[0] = (s16)X4, hist[1] = (s16)(X4 >> 16), hist[2] = (s16)X5, hist[3] = (s16)(X5 >> 16);
    hist[4] = (s16)X6, hist[5] = (s16)(X6 >> 16), hist[6] = (s16)X7, hist[7] = (s16)(X7 >> 16);
}

/* The 8-tap FIR of aFilterImpl on packed pairs: X[m] = (tmp[2m], tmp[2m + 1]), F[m] = (f[2m], f[2m + 1]);
 * out[2h] = sum_m tmp[2h + 2m] * f[7 - 2m] + tmp[2h + 2m + 1] * f[6 - 2m], out[2h + 1] likewise shifted by one.
 * The caller checks sum |f| <= 0xffff, so 0x4000 + the 8 products stay inside s32 and the s64 sum of the scalar
 * loop is not needed. buf must be 4-byte aligned. Returns the last 8 input samples in hist (the new state). */
AITCM static void filter_dsp(s16* buf, int count, s16* hist, const s16* f) {
    u32* p = (u32*)buf;
    u32 F0 = (u16)f[0] | ((u32)(u16)f[1] << 16), F1 = (u16)f[2] | ((u32)(u16)f[3] << 16);
    u32 F2 = (u16)f[4] | ((u32)(u16)f[5] << 16), F3 = (u16)f[6] | ((u32)(u16)f[7] << 16);
    u32 X0 = (u16)hist[0] | ((u32)(u16)hist[1] << 16), X1 = (u16)hist[2] | ((u32)(u16)hist[3] << 16);
    u32 X2 = (u16)hist[4] | ((u32)(u16)hist[5] << 16), X3 = (u16)hist[6] | ((u32)(u16)hist[7] << 16);
    do {
        u32 X4 = p[0], X5, X6, X7;
        FIR_PAIR(p[0], X0, X1, X2, X3, X4);
        X5 = p[1];
        FIR_PAIR(p[1], X1, X2, X3, X4, X5);
        X6 = p[2];
        FIR_PAIR(p[2], X2, X3, X4, X5, X6);
        X7 = p[3];
        FIR_PAIR(p[3], X3, X4, X5, X6, X7);
        X0 = X4, X1 = X5, X2 = X6, X3 = X7;
        p += 4;
        count -= 8 * sizeof(s16);
    } while (count > 0);
    hist[0] = (s16)X0, hist[1] = (s16)(X0 >> 16), hist[2] = (s16)X1, hist[3] = (s16)(X1 >> 16);
    hist[4] = (s16)X2, hist[5] = (s16)(X2 >> 16), hist[6] = (s16)X3, hist[7] = (s16)(X3 >> 16);
}
#endif

/* The 8-tap FIR of aFilterImpl, the reference loop (main RAM: the DSi takes filter_dsp / filter1_dsp) */
static void __attribute__((noinline)) filter_scalar(s16* buf, int count, s16* tmp) {
    int i, j;
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    /* PORT PERF (2026-09-30): the 8-tap FIR with ARMv6 SMLALD (two 16x16 products accumulated into 64
     * bits per instruction; same sums as the scalar loop). Reversed coefficients are packed in pairs
     * (frev[j] = filter[7 - j]), the input pairs are read straight from tmp. */
    s16 frev[8] __attribute__((aligned(4)));
    for (j = 0; j < 8; j++) frev[j] = rspa.filter[7 - j];
#endif
    do {
        memcpy(tmp + 8, buf, 8 * sizeof(s16));
        for (i = 0; i < 8; i++) {
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
            u32 lo = 0x4000, hi = 0; /* round term */
            const u32* fp = (const u32*)frev;
            for (j = 0; j < 8; j += 2) {
                /* tmp[i + j] and tmp[i + j + 1] as one word (unaligned when i is odd: build it) */
                u32 x = (u16)tmp[i + j] | ((u32)(u16)tmp[i + j + 1] << 16);
                __asm__("smlald %0, %1, %2, %3" : "+r"(lo), "+r"(hi) : "r"(x), "r"(fp[j >> 1]));
            }
            {
                s64 sample = (s64)(((u64)hi << 32) | lo);
                buf[i] = clamp16((s32)(sample >> 15));
            }
#else
            s64 sample = 0x4000; // round term
            for (j = 0; j < 8; j++) {
                sample += tmp[i + j] * rspa.filter[7 - j];
            }
            buf[i] = clamp16((s32)(sample >> 15));
#endif
        }
        memcpy(tmp, tmp + 8, 8 * sizeof(s16));
        buf += 8;
        count -= 8 * sizeof(s16);
    } while (count > 0);
}

AITCM static void aFilterImpl(u8 flags, u16 count_or_buf, u32 addr) {
    s16* state_or_filter = ext_state(addr);
    if (flags > A_INIT) {
        rspa.filter_count = DMEM_LEN(ROUND_UP_16(count_or_buf));
        memcpy(rspa.filter, state_or_filter, sizeof(rspa.filter));
    } else {
        s16 tmp[16], tmp2[8];
        int count = DMEM_FIT(count_or_buf, rspa.filter_count, 16);
        s16* buf = BUF_S16(count_or_buf);
        int i;

        if (flags == A_INIT) {
            memset(tmp, 0, 8 * sizeof(s16));
            memset(tmp2, 0, 8 * sizeof(s16));
        } else {
            memcpy(tmp, state_or_filter, 8 * sizeof(s16));
            memcpy(tmp2, state_or_filter + 8, 8 * sizeof(s16));
        }

        for (i = 0; i < 8; i++) {
            rspa.filter[i] = (tmp2[i] + rspa.filter[i]) / 2;
        }

#if defined(__DSI__)
        if (gPortAudioSimd && ((uintptr_t)buf & 3) == 0) {
            u32 l1 = 0;
            for (i = 0; i < 8; i++) l1 += rspa.filter[i] < 0 ? -rspa.filter[i] : rspa.filter[i];
            if ((rspa.filter[0] | rspa.filter[1] | rspa.filter[2] | rspa.filter[4] | rspa.filter[5] | rspa.filter[6] |
                 rspa.filter[7]) == 0) {
                filter1_dsp(buf, count, tmp, rspa.filter[3]);
            } else if (l1 <= 0xffff) {
                filter_dsp(buf, count, tmp, rspa.filter);
            } else {
                filter_scalar(buf, count, tmp);
            }
        } else
#endif
        filter_scalar(buf, count, tmp);

        memcpy(state_or_filter, tmp, 8 * sizeof(s16));
        memcpy(state_or_filter + 8, rspa.filter, 8 * sizeof(s16));
    }
}

static void aHiLoGainImpl(u8 g, u16 count, u16 addr) {
    s16* samples = BUF_S16(addr);
    s32 nbytes = DMEM_FIT(addr, 2 * DMEM_LEN(ROUND_UP_32(count)), 32) / 2; /* writes 2 * nbytes */
    int i;

    do {
        for (i = 0; i < 8; i++) {
            *samples = clamp16((*samples * g) >> 4);
            samples++;
        }
        nbytes -= 8;
    } while (nbytes > 0);
}

static void aUnkCmd19Impl(u8 f, u16 count, u16 out_addr, u16 in_addr) {
    s32 nbytes = DMEM_FIT(out_addr, DMEM_LEN(ROUND_UP_64(count)), 64);
    s16* in = BUF_S16(in_addr + f);
    s16* out = BUF_S16(out_addr);
    s16 tbl[32];
    int i;

    memcpy(tbl, in, 32 * sizeof(s16));
    do {
        for (i = 0; i < 32; i++) {
            out[i] = clamp16(out[i] * tbl[i]);
        }
        out += 32;
        nbytes -= 32 * sizeof(s16);
    } while (nbytes > 0);
}

#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
/* PORT (2026-09-30): self-test of the ARMv6 SIMD paths against the scalar reference (random inputs);
 * logged once at the first audio task. Mismatches = the optimization is not bit-exact. */
static void PortAudio_SimdSelfTest(void) {
    u32 seed = 12345, bad = 0, n;
    for (n = 0; n < 20000; n++) {
        s32 v;
        s16 a, b;
        seed = seed * 1664525u + 1013904223u;
        v = (s32)seed >> 8; /* wide range around +-2^23 */
        a = clamp16(v);
        b = (v < -0x8000) ? -0x8000 : (v > 0x7fff) ? 0x7fff : (s16)v;
        if (a != b) bad++;
    }
    for (n = 0; n < 2000; n++) {
        s16 tmp[16], filt[8], frev[8] __attribute__((aligned(4)));
        int i, j;
        for (i = 0; i < 16; i++) { seed = seed * 1664525u + 1013904223u; tmp[i] = (s16)(seed >> 16); }
        for (i = 0; i < 8; i++) { seed = seed * 1664525u + 1013904223u; filt[i] = (s16)(seed >> 16); }
        for (j = 0; j < 8; j++) frev[j] = filt[7 - j];
        for (i = 0; i < 8; i++) {
            s64 ref = 0x4000;
            u32 lo = 0x4000, hi = 0;
            const u32* fp = (const u32*)frev;
            for (j = 0; j < 8; j++) ref += tmp[i + j] * filt[7 - j];
            for (j = 0; j < 8; j += 2) {
                u32 x = (u16)tmp[i + j] | ((u32)(u16)tmp[i + j + 1] << 16);
                __asm__("smlald %0, %1, %2, %3" : "+r"(lo), "+r"(hi) : "r"(x), "r"(fp[j >> 1]));
            }
            if ((s64)(((u64)hi << 32) | lo) != ref) bad++;
        }
    }
    for (n = 0; n < 20000; n++) { /* QADD16 lanes vs clamp16(a + b) */
        u32 a2, b2, r2;
        s16 a0, a1, b0, b1;
        seed = seed * 1664525u + 1013904223u; a2 = seed;
        seed = seed * 1664525u + 1013904223u; b2 = seed;
        a0 = (s16)a2, a1 = (s16)(a2 >> 16), b0 = (s16)b2, b1 = (s16)(b2 >> 16);
        r2 = a2;
        __asm__("qadd16 %0, %0, %1" : "+r"(r2) : "r"(b2));
        if ((s16)r2 != clamp16(a0 + b0) || (s16)(r2 >> 16) != clamp16(a1 + b1)) bad++;
    }
    { /* ADPCM: SMLAD decode vs the scalar one, random codebooks, prediction state and data, both frame kinds */
        static s16 refb[2 + 64], simb[2 + 64];
        u8 data[18];
        s16 saveTbl[8][2][8];
        memcpy(saveTbl, rspa.adpcm_table, sizeof(saveTbl));
        for (n = 0; n < 3000; n++) {
            int i, kind = n & 1;
            for (i = 0; i < 8 * 2 * 8; i++) {
                seed = seed * 1664525u + 1013904223u;
                ((s16*)rspa.adpcm_table)[i] = (s16)(seed >> 16);
            }
            sAdpcmPkValid = 0;
            for (i = 0; i < 18; i++) { seed = seed * 1664525u + 1013904223u; data[i] = (u8)(seed >> 24); }
            seed = seed * 1664525u + 1013904223u;
            refb[0] = simb[0] = (s16)seed;
            refb[1] = simb[1] = (s16)(seed >> 16);
            adpcm_dec_scalar(kind ? 4 : 0, data, refb + 2, 64);
            adpcm_dec_smlad(kind ? 4 : 0, data, simb + 2, 64);
            for (i = 0; i < 32; i++) if (refb[2 + i] != simb[2 + i]) { bad++; break; }
        }
        memcpy(rspa.adpcm_table, saveTbl, sizeof(saveTbl));
        sAdpcmPkValid = 0;
    }
    { /* ENVMIXER: the SIMD loop vs the scalar one; every 4th case with wet = dry of the other side (aliased) */
        static s16 ref[5][32] __attribute__((aligned(4))), sim[5][32] __attribute__((aligned(4)));
        for (n = 0; n < 3000; n++) {
            PortEnvMix e;
            int i, k;
            for (k = 0; k < 5; k++)
                for (i = 0; i < 32; i++) {
                    seed = seed * 1664525u + 1013904223u;
                    ref[k][i] = sim[k][i] = (s16)(seed >> 16);
                }
            seed = seed * 1664525u + 1013904223u;
            e.negs[0] = (seed & 1) ? -1 : 0;
            e.negs[1] = (seed & 2) ? -1 : 0;
            e.negs[2] = (seed & 4) ? -4 : 0;
            e.negs[3] = (seed & 8) ? -2 : 0;
            e.swapped[0] = (seed & 16) ? 1 : 0;
            e.swapped[1] = !e.swapped[0];
            e.n = 32;
            for (k = 0; k < 2; k++) {
                seed = seed * 1664525u + 1013904223u;
                e.vols[k] = (u16)seed;
                e.rates[k] = (u16)(seed >> 16);
            }
            seed = seed * 1664525u + 1013904223u;
            e.vol_wet = (u16)seed;
            e.rate_wet = (u16)(seed >> 16);
            e.in = ref[0], e.dry[0] = ref[1], e.dry[1] = ref[2], e.wet[0] = ref[3], e.wet[1] = ref[4];
            if ((n & 3) == 3) e.wet[0] = ref[2];
            envmix_scalar(e);
            e.in = sim[0], e.dry[0] = sim[1], e.dry[1] = sim[2], e.wet[0] = sim[3], e.wet[1] = sim[4];
            if ((n & 3) == 3) e.wet[0] = sim[2];
            envmix_simd(e);
            if (memcmp(ref, sim, sizeof(ref)) != 0) bad++;
        }
    }
    { /* MIXER: SMLAD / QSUB16 vs the scalar loop, every 8th case with gain -0x8000 */
        static s16 rin[64] __attribute__((aligned(4))), rout[64] __attribute__((aligned(4)));
        static s16 sout[64] __attribute__((aligned(4)));
        for (n = 0; n < 3000; n++) {
            s16 gain;
            int i;
            for (i = 0; i < 64; i++) {
                seed = seed * 1664525u + 1013904223u;
                rin[i] = (s16)seed;
                rout[i] = sout[i] = (s16)(seed >> 16);
            }
            seed = seed * 1664525u + 1013904223u;
            gain = (n & 7) == 7 ? -0x8000 : (s16)(seed >> 16);
            mix_scalar(128, gain, rin, rout);
            mix_simd(128, gain, rin, sout);
            if (memcmp(rout, sout, sizeof(rout)) != 0) bad++;
        }
    }
    PortDbgX("[audio] SIMD self-test mismatches (must be 0)", bad);
}
#endif

#if defined(__DSI__) && defined(DSI_AUDIO_BENCH)
/* DSI_AUDIO_BENCH (test build): the DSi fast kernels against the scalar reference on random inputs (mismatches must be
 * 0), then the fast kernels' cost in ARM9 cycles per sample (bus-cycle timer x 4), logged once at the first task */
static u32 sBenchSeed = 12345;
static u32 bench_rand(void) {
    sBenchSeed = sBenchSeed * 1664525u + 1013904223u;
    return sBenchSeed >> 8;
}
static s16 bench_s16(void) {
    u32 r = bench_rand();
    if ((r & 15) == 0) return (r & 16) ? 0x7fff : -0x8000; /* extremes for the saturations */
    return (s16)(r >> 4);
}
static void bench_fill(u16 addr, int nbytes) {
    s16* p = BUF_S16(addr);
    int i;
    for (i = 0; i < nbytes / 2; i++) p[i] = bench_s16();
}
static u32 bench_sum(u16 addr, int nbytes, u32 h) {
    const u8* p = BUF_U8(addr);
    int i;
    for (i = 0; i < nbytes; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}
#define BENCH_N 160 /* samples per call, about one tick at 16 kHz */
static const char* sBenchName[8];
static u32 sBenchVal[8], sBenchCount;
#define BENCH_LOG(name, v) (sBenchName[sBenchCount] = (name), sBenchVal[sBenchCount++] = (v))
static void PortAudio_DsiBenchLog(void) { /* repeated: the on-screen log is a ring */
    u32 i;
    for (i = 0; i < sBenchCount; i++) PortDbgX(sBenchName[i], sBenchVal[i]);
}
static void PortAudio_DsiBench(void) {
    extern u32 (*rsp_prof_clock)(void);
    /* through volatile pointers: no constant-argument clones of the ITCM kernels */
    void (*volatile resample)(u8, u16, s16*) = aResampleImpl;
    void (*volatile adpcm)(u8, s16*) = aADPCMdecImpl;
    void (*volatile envmix)(u16, u16, int, int, int, int, int, u32) = aEnvMixerImpl;
    void (*volatile mix)(u16, s16, u16, u16) = aMixImpl;
    static s16 st0[16], st1[16];
    static u8 save[0xc00];
    int bad = 0, t, k;
    u32 c0, c1, h0, h1;
    /* resample: pitch 0.25x .. 2x, flags continue and loop */
    for (t = 0; t < 400; t++) {
        u16 pitch = (u16)(0x2000 + bench_rand() % 0xe000);
        u8 fl = (t & 3) == 3 ? 2 : 0;
        for (k = 0; k < 16; k++) st0[k] = bench_s16();
        st0[4] = (s16)bench_rand(), st0[5] = -(s16)(bench_rand() % 16) & ~1;
        memcpy(st1, st0, sizeof st0);
        bench_fill(0x400, 0x600);
        memcpy(save, BUF_U8(0x400), 0x600);
        rspa.in = 0x420, rspa.out = 0xc00, rspa.nbytes = BENCH_N * 2;
        gPortAudioSimd = 0;
        resample(fl, pitch, st0);
        h0 = bench_sum(0xc00, BENCH_N * 2, bench_sum(0x400, 0x600, 0));
        memcpy(BUF_U8(0x400), save, 0x600);
        gPortAudioSimd = 1;
        resample(fl, pitch, st1);
        h1 = bench_sum(0xc00, BENCH_N * 2, bench_sum(0x400, 0x600, 0));
        bad += h0 != h1 || memcmp(st0, st1, sizeof st0) != 0;
    }
    BENCH_LOG("resample mismatches", bad);
    c0 = rsp_prof_clock();
    for (t = 0; t < 64; t++) {
        memset(st1, 0, sizeof st1);
        resample(0, (u16)(0x6000 + t * 0x111), st1);
    }
    c1 = rsp_prof_clock();
    BENCH_LOG("resample cyc/sample x100", (c1 - c0) * 400 / (64 * BENCH_N));
    /* ADPCM: random codebooks, 4-bit and 2-bit frames */
    bad = 0;
    for (t = 0; t < 200; t++) {
        u8 fl = (t & 1) ? 4 : 0;
        for (k = 0; k < 8 * 2 * 8; k++) ((s16*)rspa.adpcm_table)[k] = (t & 2) ? bench_s16() : (s16)(bench_s16() >> 3);
        for (k = 0; k < 16; k++) st0[k] = bench_s16();
        memcpy(st1, st0, sizeof st0);
        bench_fill(0x400, 0x200);
        rspa.in = 0x400, rspa.out = 0x800, rspa.nbytes = BENCH_N * 2;
        gPortAudioSimd = 0;
        adpcm(fl, st0);
        h0 = bench_sum(0x800, BENCH_N * 2 + 32, 0);
        gPortAudioSimd = 1;
        adpcm(fl, st1);
        h1 = bench_sum(0x800, BENCH_N * 2 + 32, 0);
        bad += h0 != h1 || memcmp(st0, st1, sizeof st0) != 0;
    }
    BENCH_LOG("adpcm mismatches", bad);
    c0 = rsp_prof_clock();
    for (t = 0; t < 64; t++) adpcm(0, st1); /* 4-bit frames, the common ones */
    c1 = rsp_prof_clock();
    BENCH_LOG("adpcm cyc/sample x100", (c1 - c0) * 400 / (64 * BENCH_N));
    /* envelope mixer: random volumes, ramps and flags */
    bad = 0;
    for (t = 0; t < 400; t++) {
        u32 r = bench_rand();
        u32 dests = (0x40u << 24) | (0x60u << 16) | (0x80u << 8) | 0xa0u;
        int sw = r & 1, n3 = (r >> 1) & 1, n2 = (r >> 2) & 1, nl = (r >> 3) & 1, nr = (r >> 4) & 1;
        if ((r & 0x60) != 0) n3 = n2 = nl = nr = 0; /* mostly the common unflipped variants */
        rspa.vol[0] = (r & 0x80) ? 0 : (u16)bench_rand(), rspa.vol[1] = (u16)bench_rand();
        rspa.rate[0] = (r & 0x100) ? 0 : (u16)bench_rand(), rspa.rate[1] = (u16)bench_rand();
        rspa.vol_wet = (r & 0x200) ? 0 : (u16)bench_rand(), rspa.rate_wet = (r & 0x200) ? 0 : (u16)bench_rand();
        bench_fill(0x200, 0xa00);
        memcpy(save, BUF_U8(0x200), 0xa00);
        gPortAudioSimd = 0;
        envmix(0x200, BENCH_N, sw, n3, n2, nl, nr, dests);
        h0 = bench_sum(0x200, 0xa00, 0);
        memcpy(BUF_U8(0x200), save, 0xa00);
        gPortAudioSimd = 1;
        envmix(0x200, BENCH_N, sw, n3, n2, nl, nr, dests);
        h1 = bench_sum(0x200, 0xa00, 0);
        bad += h0 != h1;
    }
    BENCH_LOG("envmix mismatches", bad);
    rspa.vol[0] = 0x4000, rspa.vol[1] = 0x3000, rspa.rate[0] = 0x10, rspa.rate[1] = 0xfff0;
    rspa.vol_wet = 0x2000, rspa.rate_wet = 0;
    c0 = rsp_prof_clock();
    for (t = 0; t < 64; t++) envmix(0x200, BENCH_N, 0, 0, 0, 0, 0, (0x40u << 24) | (0x60u << 16) | (0x80u << 8) | 0xa0u);
    c1 = rsp_prof_clock();
    BENCH_LOG("envmix cyc/sample x100", (c1 - c0) * 400 / (64 * BENCH_N));
    /* gain mixer */
    bad = 0;
    for (t = 0; t < 200; t++) {
        s16 g = (t & 7) == 0 ? -0x8000 : (s16)bench_rand();
        bench_fill(0x400, 0x800);
        memcpy(save, BUF_U8(0x400), 0x800);
        gPortAudioSimd = 0;
        mix(BENCH_N * 2 / 16, g, 0x400, 0x800);
        h0 = bench_sum(0x400, 0x800, 0);
        memcpy(BUF_U8(0x400), save, 0x800);
        gPortAudioSimd = 1;
        mix(BENCH_N * 2 / 16, g, 0x400, 0x800);
        h1 = bench_sum(0x400, 0x800, 0);
        bad += h0 != h1;
    }
    BENCH_LOG("mix mismatches", bad);
    c0 = rsp_prof_clock();
    for (t = 0; t < 64; t++) mix(BENCH_N * 2 / 16, 0x1234, 0x400, 0x800);
    c1 = rsp_prof_clock();
    BENCH_LOG("mix cyc/sample x100", (c1 - c0) * 400 / (64 * BENCH_N));
    gPortAudioSimd = 1;
}
#endif

/* ---- dispatcher: decode the Acmd words exactly as abi.h / synthesis.c encode them --------- */

void PortAudio_RunTask(OSTask* task) {
    const Acmd* cmd;
    u32 n, k;
    if (task == NULL || task->t.data_ptr == NULL || !sPortAudioUcodeEnable) return;
    cmd = (const Acmd*)task->t.data_ptr;
    n = (u32)(task->t.data_size / sizeof(Acmd));
#if defined(__3DS__) && defined(__ARM_ARCH_6K__)
    {
        static int sTested;
        if (!sTested) {
            sTested = 1;
            PortAudio_SimdSelfTest();
        }
    }
#endif
    if (n > 8192) n = 8192;
#if defined(__DSI__) && !defined(DSI_DMEM_DTCM)
    {
        u8* sp;
        __asm__("mov %0, sp" : "=r"(sp));
#ifdef DSI_DMEM_RAM /* test switch: DMEM always in main RAM (sDmem), DTCM left to the stack */
        sDmemBase = sDmem.as_u8;
        (void)sp;
#else
        sDmemBase = sp >= __dtcm_bss_end && sp < gPortDmemDtcmEnd + DMEM_STACK_MARGIN ? sDmem.as_u8 : __dtcm_bss_end;
#endif
#ifdef DSI_AUDIO_PROF
        {
            extern u32 gPortAudioSpMin;
            if (gPortAudioSpMin == 0 || (u32)sp < gPortAudioSpMin) gPortAudioSpMin = (u32)sp;
        }
#endif
    }
#endif
#if defined(__DSI__) && defined(DSI_AUDIO_BENCH)
    {
        static int sBenched;
        if (!sBenched) PortAudio_DsiBench();
        if ((sBenched++ & 255) == 0) PortAudio_DsiBenchLog();
    }
#endif
    for (k = 0; k < n; k++) {
        u32 w0 = cmd[k].words.w0, w1 = cmd[k].words.w1;
#ifdef __3DS__
        /* perf_stages=1: time per microcode operation (3ds_main.c reports the most expensive) */
        extern int gPortPerfStagesOn;
        extern u64 gPortPerfAudOpTicks[32];
#ifdef __DSI__
        /* the bus-cycle timer (33.5 MHz; x8 = 3DS ticks): svcGetSystemTick is 32 kHz and costly here */
        extern u32 (*rsp_prof_clock)(void);
        u32 tOp = gPortPerfStagesOn ? rsp_prof_clock() : 0;
#else
        extern u64 svcGetSystemTick(void);
        u64 tOp = gPortPerfStagesOn ? svcGetSystemTick() : 0;
#endif
#endif
        switch (w0 >> 24) {
            case A_SPNOOP:
            case A_UNK3:
                break;
            case A_ADPCM:
                aADPCMdecImpl((w0 >> 16) & 0xFF, ext_state(w1));
                break;
            case A_CLEARBUFF:
                aClearBufferImpl(w0 & 0xFFFF, w1 & 0xFFFF);
                break;
            case A_ADDMIXER:
                aAddMixerImpl(((w0 >> 16) & 0xFF) << 4, w1 >> 16, w1 & 0xFFFF);
                break;
            case A_RESAMPLE:
                aResampleImpl((w0 >> 16) & 0xFF, w0 & 0xFFFF, ext_state(w1));
                break;
            case A_RESAMPLE_ZOH:
                aResampleZohImpl(w0 & 0xFFFF, w1 & 0xFFFF);
                break;
            case A_FILTER:
                aFilterImpl((w0 >> 16) & 0xFF, w0 & 0xFFFF, w1);
                break;
            case A_SETBUFF:
                aSetBufferImpl(w0 & 0xFFFF, w1 >> 16, w1 & 0xFFFF);
                break;
            case A_DUPLICATE:
                aDuplicateImpl((w0 >> 16) & 0xFF, w0 & 0xFFFF, w1 >> 16);
                break;
            case A_DMEMMOVE:
                aDMEMMoveImpl(w0 & 0xFFFF, w1 >> 16, w1 & 0xFFFF);
                break;
            case A_LOADADPCM:
                aLoadADPCMImpl(w0 & 0xFFFFFF, w1);
                break;
            case A_MIXER:
                aMixImpl((w0 >> 16) & 0xFF, (s16)(w0 & 0xFFFF), w1 >> 16, w1 & 0xFFFF);
                break;
            case A_INTERLEAVE:
                aInterleaveImpl(w0 & 0xFFFF, w1 >> 16, w1 & 0xFFFF, ((w0 >> 16) & 0xFF) << 4);
                break;
            case A_HILOGAIN:
                aHiLoGainImpl((w0 >> 16) & 0xFF, w0 & 0xFFFF, w1 >> 16);
                break;
            case A_SETLOOP:
                aSetLoopImpl(w1);
                break;
            case A_INTERL:
                aInterlImpl(w1 >> 16, w1 & 0xFFFF, w0 & 0xFFFF);
                break;
            case A_ENVSETUP1:
                aEnvSetup1Impl((w0 >> 16) & 0xFF, w0 & 0xFFFF, w1 >> 16, w1 & 0xFFFF);
                break;
            case A_ENVMIXER:
                aEnvMixerImpl(((w0 >> 16) & 0xFF) << 4, (w0 >> 8) & 0xFF, (w0 >> 4) & 1, (w0 >> 3) & 1,
                              (w0 >> 2) & 1, (w0 >> 1) & 1, w0 & 1, w1);
                break;
            case A_LOADBUFF:
                aLoadBufferImpl(w1, w0 & 0xFFFF, ((w0 >> 16) & 0xFF) << 4);
                break;
            case A_SAVEBUFF:
                aSaveBufferImpl(w0 & 0xFFFF, w1, ((w0 >> 16) & 0xFF) << 4);
                break;
            case A_ENVSETUP2:
                aEnvSetup2Impl(w1 >> 16, w1 & 0xFFFF);
                break;
            case A_S8DEC:
                aS8DecImpl((w0 >> 16) & 0xFF, ext_state(w1));
                break;
            case A_UNK19:
                aUnkCmd19Impl((w0 >> 16) & 0xFF, w0 & 0xFFFF, w1 >> 16, w1 & 0xFFFF);
                break;
            default: {
                static unsigned sUnk = 0;
                if ((sUnk++ & 1023) == 0) PortDbgX("[audio] ucode: unknown command", w0 >> 24);
                break;
            }
        }
#ifdef __3DS__
#ifdef __DSI__
        if (gPortPerfStagesOn) gPortPerfAudOpTicks[(w0 >> 24) & 31] += (u64)(u32)(rsp_prof_clock() - tOp) * 8u;
#else
        if (gPortPerfStagesOn) gPortPerfAudOpTicks[(w0 >> 24) & 31] += svcGetSystemTick() - tOp;
#endif
#endif
    }
}
