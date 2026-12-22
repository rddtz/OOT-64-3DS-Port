#ifndef ULTRA64_CONVERT_H
#define ULTRA64_CONVERT_H

#define OS_CLOCK_RATE           62500000LL
#define OS_CPU_COUNTER          (OS_CLOCK_RATE*3/4)

#define OS_NSEC_TO_CYCLES(n)    (((u64)(n)*(OS_CPU_COUNTER/15625000LL))/(1000000000LL/15625000LL))
#define OS_USEC_TO_CYCLES(n)    (((u64)(n)*(OS_CPU_COUNTER/15625LL))/(1000000LL/15625LL))
#define OS_CYCLES_TO_NSEC(c)    (((u64)(c)*(1000000000LL/15625000LL))/(OS_CPU_COUNTER/15625000LL))
#define OS_CYCLES_TO_USEC(c)    (((u64)(c)*(1000000LL/15625LL))/(OS_CPU_COUNTER/15625LL))

/* PORT native guard: 3DS host pointers pass through; N64/GC/iQue keep the stock
 * macros so the ROM byte-matches. */
#if defined(__DSI__)
/* DSi: RAM pointers are used as they are (no KSEG); segment addresses (0xF tag) are not pointers. K1 still maps the
 * cartridge addresses: the SRAM is at 0xA8000000 (z_sram.c), and the save layer looks for it at 0x08000000 */
#define OS_K0_TO_PHYSICAL(x)    ((u32)(x))
#define OS_K1_TO_PHYSICAL(x)    ((u32)(x) - 0xA0000000u < 0x20000000u ? (u32)(x) - 0xA0000000u : (u32)(x))

#define OS_PHYSICAL_TO_K0(x)    ((void*)(u32)(x))
#define OS_PHYSICAL_TO_K1(x)    ((void*)(u32)(x))
#elif defined(__3DS__)
#define OS_K0_TO_PHYSICAL(x)    ((u32)(x) >= 0x80000000u ? (u32)((char*)(x)-0x80000000) : (u32)(x))
#define OS_K1_TO_PHYSICAL(x)    ((u32)(x) >= 0xA0000000u ? (u32)((char*)(x)-0xA0000000) : (u32)(x))

#define OS_PHYSICAL_TO_K0(x)    ((u32)(x) >= 0x10000000u ? (void*)(u32)(x) : (void*)((u32)(x)+0x80000000))
#define OS_PHYSICAL_TO_K1(x)    ((u32)(x) >= 0x10000000u ? (void*)(u32)(x) : (void*)((u32)(x)+0xA0000000))
#else
#define OS_K0_TO_PHYSICAL(x)    (u32)(((char*)(x)-0x80000000))
#define OS_K1_TO_PHYSICAL(x)    (u32)(((char*)(x)-0xA0000000))

#define OS_PHYSICAL_TO_K0(x)    (void*)(((u32)(x)+0x80000000))
#define OS_PHYSICAL_TO_K1(x)    (void*)(((u32)(x)+0xA0000000))
#endif

u32 osVirtualToPhysical(void* vaddr);

#endif
