// PSY-Z software rasterizer - portable core.
//
// Plain C over a u16[512][1024] VRAM in native PSX RGB5551. No SDL, no OS, no
// allocations: this translation unit is compiled unchanged into both the PC
// harness (soft_gpu.c includes it) and the ESP32-S3 firmware. Anything
// platform-shaped belongs in the including shell, not here.
//
// It is written as an includable .inc.c on purpose: the shell provides `vram`
// resolution and the packet parser, the core provides state + rasterization +
// VRAM block ops, and both compile as ONE unit so the hot paths inline.

/* Two rasterizer workers (one per core) execute the same command stream over
 * different bands of rows, so every piece of drawing state is per core:
 * the draw area and offset, the mask, the texpage mode, the CLUT cache. */
#if defined(ESP_PLATFORM) && defined(__riscv)
#include "esp_cpu.h"
/* mhartid, read without esp_cpu_get_core_id()'s volatile: the workers are
 * pinned to their cores, so the compiler may read it once and reuse it.
 * Through the volatile read every access to the per-core state (st.x0,
 * st.ox, the window, the mask...) re-read the CSR and rebuilt the address,
 * about six instructions each, dozens of times a triangle. */
static inline __attribute__((always_inline)) int soft_core(void) {
    int id;
    __asm__("csrr %0, mhartid" : "=r"(id));
    return id;
}
#elif defined(ESP_PLATFORM)
#include "esp_cpu.h"
static inline int soft_core(void) { return (int)esp_cpu_get_core_id(); }
#elif defined(SOFT_RASTER_HOST_CORES)
/* a desktop shell running two workers says which one each thread is */
extern __thread int psyz_host_core;
static inline int soft_core(void) { return psyz_host_core; }
#else
static inline int soft_core(void) { return 0; }
#endif

// ---- shared-macro shims -----------------------------------------------------
// When the PC shell includes sdl3_common.h first it already provides these;
// the ESP32 build defines SOFT_RASTER_STANDALONE and gets them here.
#ifdef SOFT_RASTER_STANDALONE
#include <stdbool.h>
// PS1_RECT is sdl3_common's rename of libgpu's RECT (dodging windef's on
// Windows); standalone builds have no windef to dodge.
#define PS1_RECT RECT
#define SEMITRANSP 0x02
#define TEXTURED 0x04
#define EXTRA_VERTEX 0x08
#define GOURAUD 0x10
#define TRIANGLE 0x20
static unsigned short cur_tpage_c[2];
#define cur_tpage cur_tpage_c[soft_core()]
#ifdef ESP_PLATFORM
#include "psyz_prof.h"
PsyzProf psyz_prof_c[2];
#define PROFC (psyz_prof_c[soft_core()])
#endif
static short s11(short v) { return (short)(((v & 0x7FF) ^ 1024) - 1024); }
#ifndef WARNF
#define WARNF(...)
#endif
void Draw_SetTexpageMode(ParamDrawTexpageMode* p) {
    cur_tpage = (*(unsigned short*)p) & 0x1FF;
}
void Draw_SetTextureWindow(unsigned int mask_x, unsigned int mask_y,
                           unsigned int off_x, unsigned int off_y) {
    (void)mask_x; (void)mask_y; (void)off_x; (void)off_y;
}
#endif // SOFT_RASTER_STANDALONE

// ==================== core (SDL-free, ESP32-ready) ====================

// The game's VRAM when linked into SOTN; local fallback otherwise. Declared
// weak so psyz still links standalone.
#ifdef SOFT_RASTER_NO_FALLBACK
// The embedding shell owns VRAM placement outright (the ESP32 build puts it in
// PSRAM with an explicit attribute); a megabyte of fallback .bss would not
// even link against 512KB of internal RAM.
#elif defined(_MSC_VER)
static u16 soft_vram_fallback[VRAM_H * VRAM_W];
#define SOFT_VRAM soft_vram_fallback
#else
#ifdef ESP_PLATFORM
extern u16* g_RawVram; /* port/esp32_arena.c */
#else
extern u16 g_RawVram[VRAM_H * VRAM_W] __attribute__((weak));
#endif
static u16 soft_vram_fallback[VRAM_H * VRAM_W];
#define SOFT_VRAM (g_RawVram ? g_RawVram : soft_vram_fallback)
#endif

static u16* vram; // resolved once in InitPlatform

#ifdef SOFT_TILED_TEX
/* Texture fetches read a tiled shadow of VRAM instead of VRAM itself.
 * VRAM is linear, 2 KB per row: a texture walked along v touches a new cache
 * line for every texel, and on this board that line change costs ~125
 * cycles whether the page is warm or cold (measured: 60 cy/px along u,
 * 185 along v). The shadow stores 8x8-halfword tiles (128 B, one L2 line),
 * so a line holds an 8-row block of texels and the v walk changes lines
 * once per 8 texels. The shadow is rebuilt lazily: every VRAM write marks
 * its 64-halfword x 256-row regions dirty (one bit each, 32 regions), and
 * tex_from re-tiles the dirty regions a page covers before the primitive is
 * drawn. Both rasterizer workers share the dirty word atomically; two
 * workers re-tiling the same region write identical bytes. */
#include <stdlib.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif
static u16* vram_tiled;
/* dirty regions: 64 halfwords x 32 rows, bit (row * 16 + col), row = y >> 5,
 * col = x >> 6; 256 bits in 8 words, a word per pair of rows. Small, because
 * the game redraws parts of the texture area every frame (the radar, the
 * movie strips) and whatever is dirty is re-copied by the next primitive
 * that samples it. */
static volatile uint32_t tex_dirty[8] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
#define TEX_HW(tbase, page, hx, v) \
    vram_tiled[(tbase) + (((v) >> 3) << 13) + (((hx) >> 3) << 6) + (((v) & 7) << 3) + ((hx) & 7)]
static inline void tex_mark_dirty(int x0, int y0, int x1, int y1) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > VRAM_W - 1) x1 = VRAM_W - 1;
    if (y1 > VRAM_H - 1) y1 = VRAM_H - 1;
    if (x0 > x1 || y0 > y1) {
        return;
    }
    const uint32_t m16 = (2u << (x1 >> 6)) - (1u << (x0 >> 6));
    for (int r = y0 >> 5; r <= (y1 >> 5); r++) {
        const uint32_t m = m16 << ((r & 1) * 16);
        if ((tex_dirty[r >> 1] & m) != m) {
            __atomic_fetch_or(&tex_dirty[r >> 1], m, __ATOMIC_RELAXED);
        }
    }
}
static void tex_retile_region(int col, int row) {
#ifdef ESP_PLATFORM
    const uint32_t t0 = esp_cpu_get_cycle_count();
#endif
    for (int y = row * 32; y < row * 32 + 32; y++) {
        const uint32_t* src = (const uint32_t*)(vram + y * VRAM_W + col * 64);
        uint32_t* dst = (uint32_t*)(vram_tiled + ((y >> 3) << 13) + ((col * 8) << 6) + ((y & 7) << 3));
        for (int tx = 0; tx < 8; tx++, src += 4, dst += 32) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        }
    }
#ifdef ESP_PLATFORM
    PROFC.retile_cy += esp_cpu_get_cycle_count() - t0;
    PROFC.retile_n++;
#endif
}
/* re-tile the dirty regions a page (ncols columns, 256 rows from py) covers.
 * The bits are cleared first, then copied: a write that lands during the
 * copy re-marks the region and it is re-tiled next time, never missed. */
static inline void tex_sync_page(int px, int py, int ncols) {
    uint32_t cm = ((1u << ncols) - 1) << (px >> 6);
    const uint32_t m16 = (cm | (cm >> 16)) & 0xFFFFu;
    const uint32_t need = m16 | (m16 << 16);
    const int w0 = py >> 6; /* 2 rows of 32 per word: 4 words per 256 rows */
    for (int w = w0; w < w0 + 4; w++) {
        if (tex_dirty[w] & need) {
            uint32_t bits = __atomic_fetch_and(&tex_dirty[w], ~need, __ATOMIC_ACQ_REL) & need;
            while (bits) {
                const int b = __builtin_ctz(bits);
                bits &= bits - 1;
                tex_retile_region(b & 15, w * 2 + (b >> 4));
            }
        }
    }
}
static inline void tex_dirty_all(void) {
    for (int w = 0; w < 8; w++) {
        tex_dirty[w] = ~0u;
    }
}
void Draw_TiledInit(void) {
    if (!vram_tiled) {
#ifdef ESP_PLATFORM
        vram_tiled = heap_caps_malloc((size_t)VRAM_W * VRAM_H * sizeof(u16), MALLOC_CAP_SPIRAM);
#else
        vram_tiled = malloc((size_t)VRAM_W * VRAM_H * sizeof(u16));
#endif
        if (!vram_tiled) {
            printf("[soft] no PSRAM for the tiled texture shadow\n");
            abort();
        }
    }
    tex_dirty_all();
}
void** Draw_TiledSlot(void) { return (void**)&vram_tiled; } /* for save states */
#else
#define TEX_HW(tbase, page, hx, v) (page)[((v) << vshift) + (hx)]
#ifdef SOFT_MIP_TEX
#define TEX_VSHIFT(t) ((t)->vshift)
#else
#define TEX_VSHIFT(t) 10 /* a page row is always 1024 halfwords: a constant shift */
#endif
void Draw_TiledInit(void) {}
static void* tiled_none;
void** Draw_TiledSlot(void) { return &tiled_none; }
#ifdef SOFT_MIP_TEX
/* Decimated copies of VRAM for minified textures. A triangle far from the
 * camera steps several texels per pixel, so every pixel's texel sits on a
 * fresh cache line (~125 cycles on this board) and the fetch dominates the
 * span. Level k holds every 2^k-th texel in both directions, in the same
 * packed format as VRAM but at 1/2^k the width and height, so a minified
 * triangle sampled at level k walks the shadow at about one texel per pixel.
 * The format depends on how a page is read (4/8/15 bpp), which VRAM does
 * not record: there is a shadow per (bpp, level), each built lazily.
 * Staleness: every VRAM write bumps a generation per 64x32 region; a page
 * sampled at level k rebuilds the regions whose generation moved since the
 * shadow was built. The frame buffer and the radar are sampled at level 0,
 * which always reads VRAM itself. */
#include <stdlib.h>
#include <string.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif
#define MIP_LEVELS 3
int psyz_mip_enable = 0; /* measured no gain on the dock replay frame; kept for experiments */
static u16* mip_shadow[3][MIP_LEVELS];       /* [bpp][level-1] */
static uint32_t* region_gen;                 /* [256], internal RAM */
static uint32_t mip_built[3][MIP_LEVELS][256]; /* generation each region was built at */
static inline void tex_mark_dirty(int x0, int y0, int x1, int y1) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > VRAM_W - 1) x1 = VRAM_W - 1;
    if (y1 > VRAM_H - 1) y1 = VRAM_H - 1;
    if (x0 > x1 || y0 > y1 || !region_gen) {
        return;
    }
    for (int r = y0 >> 5; r <= (y1 >> 5); r++) {
        for (int c = x0 >> 6; c <= (x1 >> 6); c++) {
            __atomic_fetch_add(&region_gen[r * 16 + c], 1u, __ATOMIC_RELAXED);
        }
    }
}
static void mip_build_region(int bpp, int k, int col, int row) {
#ifdef ESP_PLATFORM
    const uint32_t t0 = esp_cpu_get_cycle_count();
#endif
    u16* const out = mip_shadow[bpp][k - 1];
    const int ow = VRAM_W >> k;
    for (int yo = (row * 32) >> k; yo < ((row + 1) * 32) >> k; yo++) {
        const u16* src = vram + (yo << k) * VRAM_W;
        u16* dst = out + yo * ow;
        const int hx0 = (col * 64) >> k, hx1 = ((col + 1) * 64) >> k;
        if (bpp == 2) {
            for (int hx = hx0; hx < hx1; hx++) {
                dst[hx] = src[hx << k];
            }
        } else if (bpp == 1) {
            for (int hx = hx0; hx < hx1; hx++) {
                const int t0x = hx << (k + 1), t1x = t0x + (1 << k);
                const unsigned b0 = (src[t0x >> 1] >> ((t0x & 1) * 8)) & 0xFF;
                const unsigned b1 = (src[t1x >> 1] >> ((t1x & 1) * 8)) & 0xFF;
                dst[hx] = (u16)(b0 | (b1 << 8));
            }
        } else {
            for (int hx = hx0; hx < hx1; hx++) {
                unsigned o = 0;
                for (int i = 0; i < 4; i++) {
                    const int tx = (hx << (k + 2)) + (i << k);
                    o |= ((src[tx >> 2] >> ((tx & 3) * 4)) & 0xF) << (i * 4);
                }
                dst[hx] = (u16)o;
            }
        }
    }
#ifdef ESP_PLATFORM
    PROFC.retile_cy += esp_cpu_get_cycle_count() - t0;
    PROFC.retile_n++;
#endif
}
void Draw_MipInit(void) {
    if (!region_gen) {
        region_gen = heap_caps_calloc(256, sizeof(uint32_t), MALLOC_CAP_INTERNAL);
    }
    memset(mip_built, 0xFF, sizeof mip_built);
}
/* save states: the shadow pointers and the generation table are this run's */
void** Draw_MipSlot(int* count) { *count = 3 * MIP_LEVELS; return (void**)mip_shadow; }
void** Draw_MipGenSlot(void) { return (void**)&region_gen; }
static inline void mip_flush(void) { memset(mip_built, 0xFF, sizeof mip_built); }
#else
#define tex_mark_dirty(x0, y0, x1, y1) ((void)0)
void Draw_MipInit(void) {}
static void* mip_none[9];
static void* mip_gen_none;
void** Draw_MipSlot(int* count) { *count = 9; return mip_none; }
void** Draw_MipGenSlot(void) { return &mip_gen_none; }
#define mip_flush() ((void)0)
#endif
#endif

typedef struct {
    int x0, y0, x1, y1; // effective clip, inclusive: draw area within the band
    int ox, oy;         // draw offset
    // GP0 E6, the mask bit: mask_or is 0x8000 while "set mask bit on drawn
    // pixels" is on; mask_check skips pixels whose bit 15 is set.
    u16 mask_or;
    int mask_check;
    int area_y0, area_y1; // the draw area as set by E3/E4
    int band_y0, band_y1; // this worker's rows
} SoftState;
static SoftState st_c[2] = {
    {0, 0, VRAM_W - 1, VRAM_H - 1, 0, 0, 0, 0, 0, VRAM_H - 1, 0, VRAM_H - 1},
    {0, 0, VRAM_W - 1, VRAM_H - 1, 0, 0, 0, 0, 0, VRAM_H - 1, 0, VRAM_H - 1},
};
#define st st_c[soft_core()]
/* a frame that samples the frame buffer as a texture (the zoom blur, the
 * water refraction) must be drawn by one worker: the other band's rows may
 * not be there yet */
int psyz_fb_texture_seen;

// every pixel write goes through this: honours both mask modes
#define MASK_WRITE(dstp, val)                                                  \
    do {                                                                       \
        u16* mw_d_ = (dstp);                                                   \
        if (!(st.mask_check && (*mw_d_ & 0x8000))) {                           \
            *mw_d_ = (u16)((val) | st.mask_or);                                \
        }                                                                      \
    } while (0)
// true while either mode is on: the paired-store fast paths step aside
#define MASK_ACTIVE() (st.mask_or | st.mask_check)
/* Setting the mask bit alone (no check) only ORs 0x8000 into every pixel
 * written, which the fast paths do themselves: they step aside for the check
 * only. MGS draws everything with the bit set. The reference mode
 * (psyz_tex_rows 0) keeps MASK_WRITE for both, so comparing the modes covers
 * these paths too. */
extern int psyz_tex_rows;
#define MASK_FAST() (!st.mask_check && (!st.mask_or || psyz_tex_rows))

#ifdef SOFT_RASTER_STANDALONE
void Draw_SetMask(int bit0, int bit1) {
    st.mask_or = bit0 ? 0x8000 : 0;
    st.mask_check = bit1;
}
#endif


// One vertex after packet parsing. Colors stay 8-bit until the pixel write.
typedef struct {
    int x, y;
    int u, v;
    int r, g, b;
} SV;

// The embedded build attributes the rasterizer loops into IRAM and swaps the
// PSRAM CLUT pointer for a small internal-SRAM cache; on PC both default off.
#ifndef SOFT_RASTER_IRAM
#define SOFT_RASTER_IRAM
#endif

/* tex_from's memo (below) is valid while this stands still: the palette
 * caches flushed move it */
/* Generation counters both workers bump (each runs the fills and uploads
 * of its bands): atomic, or a worker paused between the load and the store
 * (the helper runs below the game) could write back an older value over
 * the other's bumps and make a stale memo or palette valid again. */
#if defined(_MSC_VER)
#include <intrin.h>
typedef volatile long soft_gen_t;
#define GEN_BUMP(g) ((void)_InterlockedIncrement(&(g)))
#define GEN_LOAD(g) ((unsigned)(g))
#else
typedef unsigned soft_gen_t;
#define GEN_BUMP(g) ((void)__atomic_fetch_add(&(g), 1u, __ATOMIC_SEQ_CST))
#define GEN_LOAD(g) ((unsigned)__atomic_load_n(&(g), __ATOMIC_ACQUIRE))
#endif
static soft_gen_t tex_gen = 1;
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "soc/soc_caps.h"
/* The internal heap also covers the P4's LP SRAM, which is much slower to
 * read than the main SRAM or the TCM. Which one an allocation gets depends on
 * what else is allocated, so a few KB less free RAM (the USB drive's buffers)
 * once put a cache there and made sprites four times slower. Keep only a
 * block in the main SRAM or the TCM: hold each other one while asking again,
 * so the allocator moves on, then hand them all back. And take them before
 * the game starts (Draw_ClutCacheInit()): by its first textured primitive the
 * main SRAM may have no 4 KB left. */
static inline bool fast_ram(const void* p) {
#if SOC_MEM_SPM_SUPPORTED
    if (esp_ptr_in_spm(p)) {
        return true;
    }
#endif
    return esp_ptr_in_dram(p);
}
static inline void* fast_alloc(size_t bytes, uint32_t caps) {
    void* rejects[32]; /* the P4's LP SRAM alone holds 7 of the 4 KB caches */
    int n = 0;
    void* p;
    while ((p = heap_caps_malloc(bytes, caps)) && !fast_ram(p) && n < 32) {
        rejects[n++] = p;
    }
    if (p && !fast_ram(p)) {
        heap_caps_free(p);
        p = NULL;
    }
    while (n > 0) {
        heap_caps_free(rejects[--n]);
    }
    return p;
}
#endif
#ifndef SOFT_CLUT_CACHE_CAPS
#define SOFT_CLUT_CACHE_CAPS MALLOC_CAP_INTERNAL /* where the board keeps the CLUT cache */
#endif
#ifdef SOFT_CLUT_CACHE
// 8-way store of recently used CLUTs (4KB DRAM). Texel fetches then cost one
// PSRAM read instead of two. Any VRAM image op invalidates everything - CLUT
// uploads and palette animation go through LoadImage.
#ifdef ESP_PLATFORM
/* a platform may place this file's statics in PSRAM wholesale (a linker
 * fragment covering the archive); the cache is the one thing that must be
 * internal, so it is taken from the internal heap on first use */
static u16 (*clut_cache_c[2])[256];
#define clut_cache clut_cache_c[soft_core()]
static u8 clut_cache_tried_c[2]; /* do not ask the heap again on every primitive */
void Draw_ClutCacheInit(void) {
    for (int c = 0; c < 2; c++) {
        if (!clut_cache_c[c]) {
            clut_cache_c[c] = fast_alloc(8 * 256 * sizeof(u16), SOFT_CLUT_CACHE_CAPS);
        }
        clut_cache_tried_c[c] = 1;
    }
    if (!clut_cache_c[0] || !clut_cache_c[1]) {
        printf("[soft] no fast internal RAM for the CLUT caches: palettes come from PSRAM\n");
    }
}
#else
static u16 clut_cache_storage_c[2][8][256];
#define clut_cache clut_cache_storage_c[soft_core()]
void Draw_ClutCacheInit(void) {}
#endif
/* a palette's place, and over it how many colours were taken (0: nothing is
 * here): 16 of them are not the 256 that another texture finds there */
static u32 clut_cache_key_c[2][8];
#define clut_cache_key clut_cache_key_c[soft_core()]
static u8 clut_cache_next_c[2];
#define clut_cache_next clut_cache_next_c[soft_core()]
static void clut_cache_flush(void) {
    /* both cores': a VRAM block operation executed on one worker (MoveImage
     * between barriers) invalidates the other's cached palettes too */
    GEN_BUMP(tex_gen);
    for (int c = 0; c < 2; c++) {
        for (int i = 0; i < 8; i++) {
            clut_cache_key_c[c][i] = 0;
        }
    }
}
static inline const u16* clut_cached(u16 id, const u16* src, int n) {
#ifdef ESP_PLATFORM
    if (!clut_cache) {
        if (!clut_cache_tried_c[soft_core()]) {
            clut_cache_tried_c[soft_core()] = 1;
            clut_cache = fast_alloc(8 * 256 * sizeof(u16), SOFT_CLUT_CACHE_CAPS);
        }
        if (!clut_cache) {
            return src;
        }
        clut_cache_flush();
    }
#endif
    const u32 key = id | (u32)n << 16;
    for (int i = 0; i < 8; i++) {
        if (clut_cache_key[i] == key) {
            return clut_cache[i];
        }
    }
    int slot = clut_cache_next++ & 7;
    memcpy(clut_cache[slot], src, n * sizeof(u16));
    clut_cache_key[slot] = key;
    return clut_cache[slot];
}
#else
#define clut_cache_flush()
void Draw_ClutCacheInit(void) {}
#endif
#ifdef ESP_PLATFORM
#ifdef SOFT_CLUT_CACHE
/* for save states: the cache memory is this run's, its contents stale */
void** Draw_ClutCacheSlot(void) { return (void**)clut_cache_c; } /* both cores' */
#endif
/* at cart shutdown: every heap allocation of the rasterizer (the statics
 * holding the pointers are reset before the next launch) */
void Draw_FreeCaches(void) {
    GEN_BUMP(tex_gen); /* tex_from's memo points into the palette caches freed here */
#ifdef SOFT_CLUT_CACHE
    for (int c = 0; c < 2; c++) {
        free(clut_cache_c[c]);
        clut_cache_c[c] = NULL;
        for (int i = 0; i < 8; i++) {
            clut_cache_key_c[c][i] = 0;
        }
    }
#endif
#ifdef SOFT_TILED_TEX
    free(vram_tiled);
    vram_tiled = NULL;
#endif
#ifdef SOFT_MIP_TEX
    free(region_gen);
    region_gen = NULL;
    for (int b = 0; b < 3; b++) {
        for (int k = 0; k < MIP_LEVELS; k++) {
            free(mip_shadow[b][k]);
            mip_shadow[b][k] = NULL;
        }
    }
#endif
}
static soft_gen_t mclut_gen; /* (below) */
void Draw_FlushCaches(void) {
    GEN_BUMP(mclut_gen); /* the modulated palettes, built from what VRAM held */
    GEN_BUMP(tex_gen);
#ifdef SOFT_TILED_TEX
    tex_dirty_all();
#else
    mip_flush();
#endif
    clut_cache_flush();
}
#endif

// ---- pixel write -----------------------------------------------------------

// Semi-transparency modes, tpage bits 5-6. B = background (dest), F = front.
//   0: B/2 + F/2    1: B + F    2: B - F    3: B + F/4
static inline u16 blend5551(u16 back, int fr5, int fg5, int fb5, int abr) {
    int br = back & 0x1F, bg = (back >> 5) & 0x1F, bb = (back >> 10) & 0x1F;
    int r, g, b;
    switch (abr) {
    case 0:
        r = (br + fr5) >> 1;
        g = (bg + fg5) >> 1;
        b = (bb + fb5) >> 1;
        break;
    case 1:
        r = br + fr5;
        g = bg + fg5;
        b = bb + fb5;
        break;
    case 2:
        r = br - fr5;
        g = bg - fg5;
        b = bb - fb5;
        break;
    default:
        r = br + (fr5 >> 2);
        g = bg + (fg5 >> 2);
        b = bb + (fb5 >> 2);
        break;
    }
    if (r < 0) r = 0; else if (r > 31) r = 31;
    if (g < 0) g = 0; else if (g > 31) g = 31;
    if (b < 0) b = 0; else if (b > 31) b = 31;
    return (u16)(r | (g << 5) | (b << 10));
}

// PS1 texture modulation: out5 = min(31, tex5 * col8 >> 7). 0x80 is neutral.
static inline int mod5(int tex5, int col8) {
    int v = (tex5 * col8) >> 7;
    return v > 31 ? 31 : v;
}

// ---- texture fetch ---------------------------------------------------------

typedef struct {
    const u16* page;  // top-left of the texture page in VRAM
    const u16* clut;  // 16 or 256 entries
    int bpp;          // 0=4bpp, 1=8bpp, 2=15bpp
    int abr;          // semi-transparency mode from the tpage
    int tbase;        // tiled shadow: halfword index of the page's first tile
    int px, py;       // page origin in VRAM, halfwords
    int vshift;       // log2 of the page's row stride in halfwords (10, or less in a mip level)
    int umask, vmask; // texel coordinate wrap (0xFF, or less in a mip level)
    int uor, vor;     // GP0 E2 texture window: u = (u & umask) | uor
} Tex;

/* GP0 E2, the texture window, per core like the rest of the drawing state:
 * texcoord = (texcoord & ~(mask * 8)) | ((offset & mask) * 8). All zero
 * (the default) is no window. */
typedef struct { int uand, uor, vand, vor; } TexWindow;
static TexWindow tw_c[2] = {{0xFF, 0, 0xFF, 0}, {0xFF, 0, 0xFF, 0}};
#define tw tw_c[soft_core()]
void Draw_SetTextureWindowE2(unsigned int e2) {
    const int mx = e2 & 0x1F, my = (e2 >> 5) & 0x1F;
    const int ox = (e2 >> 10) & 0x1F, oy = (e2 >> 15) & 0x1F;
    tw.uand = 0xFF & ~(mx << 3);
    tw.uor = (ox & mx) << 3;
    tw.vand = 0xFF & ~(my << 3);
    tw.vor = (oy & my) << 3;
}

/* the last page and palette each core set up: consecutive triangles mostly
 * share them, and the setup (palette cache lookup, window, pointers) cost
 * ~300 cycles a triangle */
typedef struct {
    unsigned gen;
    u16 tpage, clut;
    int fb; /* it samples the frame buffer */
    Tex t;
} TexMemo;
static TexMemo tex_memo_c[2];
static inline Tex tex_from(u16 tpage, u16 clut) {
#ifndef SOFT_TILED_TEX
    const int core = soft_core();
    TexMemo* const m = &tex_memo_c[core];
    const TexWindow* const w = &tw_c[core];
    const unsigned gen = GEN_LOAD(tex_gen);
    if (m->gen == gen && m->tpage == tpage && m->clut == clut && m->t.umask == w->uand &&
        m->t.uor == w->uor && m->t.vmask == w->vand && m->t.vor == w->vor) {
        if (m->fb) {
            psyz_fb_texture_seen = 1;
        }
        return m->t;
    }
#endif
    Tex t;
    int px = (tpage & 0xF) * 64;         // halfword units
    int py = ((tpage >> 4) & 1) * 256;
    t.page = vram + py * VRAM_W + px;
    t.bpp = (tpage >> 7) & 3;
    if (t.bpp >= 2 && py == 0 && px < 640) {
        psyz_fb_texture_seen = 1;
    }
    t.tbase = ((py >> 3) << 13) + ((px >> 3) << 6);
    t.px = px;
    t.py = py;
    t.vshift = 10;
    t.umask = tw.uand;
    t.vmask = tw.vand;
    t.uor = tw.uor;
    t.vor = tw.vor;
#ifdef SOFT_TILED_TEX
    /* the page covers 1, 2 or 4 columns of 64 halfwords */
    tex_sync_page(px, py, 1 << (t.bpp > 2 ? 2 : t.bpp));
#endif
    t.abr = (tpage >> 5) & 3;
    t.clut = vram + ((clut >> 6) & 0x1FF) * VRAM_W + (clut & 0x3F) * 16;
#ifdef SOFT_CLUT_CACHE
    if (t.bpp <= 1) {
        t.clut = (u16*)clut_cached(clut, t.clut, t.bpp == 0 ? 16 : 256);
    }
#endif
#ifndef SOFT_TILED_TEX
    m->gen = gen; /* (as read before: a flush meanwhile leaves it stale) */
    m->tpage = tpage;
    m->clut = clut;
    m->fb = t.bpp >= 2 && py == 0 && px < 640;
    m->t = t;
#endif
    return t;
}

#ifdef SOFT_MIP_TEX
/* point t at level k of its page, rebuilding stale regions first */
static void tex_mip(Tex* t, int k) {
    const int bpp = t->bpp > 2 ? 2 : t->bpp;
    if (!mip_shadow[bpp][k - 1]) {
        mip_shadow[bpp][k - 1] = heap_caps_malloc(((size_t)VRAM_W >> k) * (VRAM_H >> k) * sizeof(u16),
                                                  MALLOC_CAP_SPIRAM);
        if (!mip_shadow[bpp][k - 1]) {
            return; /* stay at level 0 */
        }
        memset(mip_built[bpp][k - 1], 0xFF, sizeof mip_built[bpp][k - 1]);
    }
    const int ncols = 1 << bpp, col0 = t->px >> 6, row0 = t->py >> 5;
    for (int r = row0; r < row0 + 8; r++) {
        for (int c = 0; c < ncols; c++) {
            const int reg = r * 16 + ((col0 + c) & 15);
            const uint32_t gen = region_gen[reg];
            if (mip_built[bpp][k - 1][reg] != gen) {
                mip_built[bpp][k - 1][reg] = gen; /* before the copy: a write during it re-marks */
                mip_build_region(bpp, k, (col0 + c) & 15, r);
            }
        }
    }
    t->page = mip_shadow[bpp][k - 1] + (t->py >> k) * (VRAM_W >> k) + (t->px >> k);
    t->vshift = 10 - k;
    t->umask = 0xFF >> k;
    t->vmask = 0xFF >> k;
    t->uor = t->vor = 0; /* (minified triangles ignore a texture window) */
}
#endif

static inline u16 tex_fetch(const Tex* t, int u, int v) {
    const int vshift = t->vshift;
    (void)vshift;
    u = (u & t->umask) | t->uor;
    v = (v & t->vmask) | t->vor;
    switch (t->bpp) {
    case 0: { // 4bpp: 4 texels per halfword
        u16 hw = TEX_HW(t->tbase, t->page, u >> 2, v);
        return t->clut[(hw >> ((u & 3) * 4)) & 0xF];
    }
    case 1: { // 8bpp: 2 texels per halfword
        u16 hw = TEX_HW(t->tbase, t->page, u >> 1, v);
        return t->clut[(hw >> ((u & 1) * 8)) & 0xFF];
    }
    default: // 15bpp direct
        return TEX_HW(t->tbase, t->page, u, v);
    }
}

// ---- primitive rasterizers -------------------------------------------------

// Shared per-pixel tail for textured pixels. Returns without writing on the
// PSX "texel 0000 is never drawn" rule; blends only texels with the STP bit
// when the primitive is semi-transparent.
#ifdef ESP_PLATFORM
unsigned psyz_texel_zero, psyz_texel_ok, psyz_flat_px;
/* per-pixel statistics are read-modify-writes in the inner loops: opt-in */
#ifdef SOFT_RASTER_STATS
#define STAT_INC(c) ((c)++)
#else
#define STAT_INC(c) ((void)0)
#endif
/* where the raster time goes, by primitive class: cycles and calls for
 * textured triangles, generic (semi-transparent) flat triangles, fast-path
 * flat triangles, sprites, tiles, lines */
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#define psyz_prof_cy PROFC.cy
#define psyz_prof_n PROFC.n
/* finer: textured rows, textured pixels, cycles inside the span loops, cycles
 * in tex_from (CLUT cache) */
#define psyz_prof_rows PROFC.rows
#define psyz_prof_px PROFC.px
#define psyz_prof_span_cy PROFC.span_cy
#define psyz_prof_texfrom_cy PROFC.texfrom_cy
#define psyz_tri_off PROFC.tri_off
#define psyz_tri_tiny PROFC.tri_tiny
#define psyz_tri_ok PROFC.tri_ok
#define psyz_tri_huge PROFC.tri_huge

#define PROF_BEGIN() uint32_t prof_t0_ = esp_cpu_get_cycle_count()
#define PROF_END(k) (psyz_prof_cy[k] += esp_cpu_get_cycle_count() - prof_t0_, psyz_prof_n[k]++)
/* tri_huge: polygons the PSX GPU would have refused for exceeding 1023x511 */
#endif
#if defined(ESP_PLATFORM) && defined(SOFT_RASTER_PROF_SPANS)
/* the drawing loops' profile (Draw_ProfReport): cycles, pixels and calls */
enum { PSLOT_SETUP, PSLOT_SPRITE, PSLOT_TILE, PSLOT_FLAT, PSLOT_FLAT_GEN, PSLOT_TEX_GEN,
       PSLOT_LINE, PSLOT_FILL, PSLOT_LOAD, PSLOT_MOVE, PSLOT_STORE, PSLOT_N,
       /* the triangle setup's phases (part of PSLOT_SETUP's time) */
       PSLOT_SU_CLIP = PSLOT_N, PSLOT_SU_TEX, PSLOT_SU_EDGE, PSLOT_SU_MOD, PSLOT_SU_GRAD, PSLOT_ALL };
/* a phase of the triangle setup: the cycles since the last one */
#define PSUB(k)                                                                \
    do {                                                                       \
        const uint32_t n_ = esp_cpu_get_cycle_count(), ni_ = prof_instret();   \
        PsyzProf* pp_ = &PROFC;                                                \
        pp_->slot_cy[k] += n_ - pt_c;                                          \
        pp_->slot_in[k] += ni_ - pt_ci;                                        \
        pp_->slot_n[k]++;                                                      \
        pt_c = n_;                                                             \
        pt_ci = ni_;                                                           \
    } while (0)
static inline uint32_t prof_instret(void) {
    uint32_t v;
    __asm__ volatile("csrr %0, instret" : "=r"(v));
    return v;
}
#ifdef SOFT_RASTER_PROF_MISS
/* The cache's access counters, per core: L1 instruction, L1 data and L2
 * instruction misses. Three register reads at each end of a measurement,
 * which is why it is a profile of its own. Draw_ProfReset turns them on. */
#include "soc/cache_reg.h"
typedef struct {
    uint32_t im, dm, i2;
} ProfMiss;
static inline ProfMiss prof_miss(void) {
    const int c = soft_core();
    ProfMiss m;
    m.im = REG_READ(c ? CACHE_L1_IBUS1_ACS_MISS_CNT_REG : CACHE_L1_IBUS0_ACS_MISS_CNT_REG);
    m.dm = REG_READ(c ? CACHE_L1_DBUS1_ACS_MISS_CNT_REG : CACHE_L1_DBUS0_ACS_MISS_CNT_REG);
    m.i2 = REG_READ(c ? CACHE_L2_IBUS1_ACS_MISS_CNT_REG : CACHE_L2_IBUS0_ACS_MISS_CNT_REG);
    return m;
}
static inline void prof_miss_on(void) {
    REG_SET_BIT(CACHE_L1_CACHE_ACS_CNT_CTRL_REG, CACHE_L1_IBUS0_CNT_ENA | CACHE_L1_IBUS1_CNT_ENA |
                                                     CACHE_L1_DBUS0_CNT_ENA | CACHE_L1_DBUS1_CNT_ENA);
    REG_SET_BIT(CACHE_L2_CACHE_ACS_CNT_CTRL_REG, CACHE_L2_IBUS0_CNT_ENA | CACHE_L2_IBUS1_CNT_ENA);
}
#define PMISS_T0(name) const ProfMiss name##_m = prof_miss()
#define PMISS_ADD(pfx, k, t0)                                                  \
    do {                                                                       \
        const ProfMiss m_ = prof_miss();                                       \
        pp_->pfx##_im[k] += m_.im - t0##_m.im;                                 \
        pp_->pfx##_dm[k] += m_.dm - t0##_m.dm;                                 \
        pp_->pfx##_i2[k] += m_.i2 - t0##_m.i2;                                 \
    } while (0)
#else
#define PMISS_T0(name) ((void)0)
#define PMISS_ADD(pfx, k, t0) ((void)0)
static inline void prof_miss_on(void) {}
#endif
#define PSLOT_T0(name)                                                         \
    PMISS_T0(name);                                                            \
    const uint32_t name##_i = prof_instret();                                  \
    const uint32_t name = esp_cpu_get_cycle_count()
#define PSLOT_ADD(k, t0, px)                                                   \
    do {                                                                       \
        PsyzProf* pp_ = &PROFC;                                                \
        pp_->slot_cy[k] += esp_cpu_get_cycle_count() - (t0);                   \
        pp_->slot_in[k] += prof_instret() - t0##_i;                            \
        PMISS_ADD(slot, k, t0);                                                \
        pp_->slot_px[k] += (unsigned)(px);                                     \
        pp_->slot_n[k]++;                                                      \
    } while (0)
#define PSLOT_PX(k, px) (PROFC.slot_px[k] += (unsigned)(px))
#define PCASE_ADD(idx)                                                         \
    do {                                                                       \
        PsyzProf* pp_ = &PROFC;                                                \
        const int k_ = (idx);                                                  \
        pp_->case_cy[k_] += esp_cpu_get_cycle_count() - pl_t0;                 \
        pp_->case_in[k_] += prof_instret() - pl_t0_i;                          \
        PMISS_ADD(case, k_, pl_t0);                                            \
        pp_->case_n[k_]++;                                                     \
        pp_->case_rows[k_] += prof_acc[0];                                     \
        pp_->case_px[k_] += prof_acc[1];                                       \
    } while (0)
#else
#define PSLOT_T0(name) ((void)0)
#define PSLOT_ADD(k, t0, px) ((void)0)
#define PSLOT_PX(k, px) ((void)0)
#define PCASE_ADD(idx) ((void)0)
#define PSUB(k) ((void)0)
#endif
static inline void put_texel(u16* dst, u16 texel, int r8, int g8, int b8,
                             int semi, int abr) {
    if (texel == 0) {
#ifdef ESP_PLATFORM
        STAT_INC(psyz_texel_zero);
#endif
        return;
    }
#ifdef ESP_PLATFORM
    STAT_INC(psyz_texel_ok);
#endif
    // 0x80 modulation is neutral: mod5(t,128)==t, so the whole mul/clamp
    // chain collapses to a passthrough (bit-exact with the general form)
    if (r8 == 0x80 && g8 == 0x80 && b8 == 0x80) {
        if (semi && (texel & 0x8000)) {
            // A textured pixel keeps the texel's own bit 15 when written
            // (the GPU ORs the texel's STP bit into the result). Dropping it
            // here turned every frame-buffer feedback effect -- the zoom
            // blur, the underwater refraction -- into a one-way copy: the
            // next frame found no STP bit, drew its copy opaque, and the
            // picture froze.
            MASK_WRITE(dst, blend5551(*dst, texel & 0x1F, (texel >> 5) & 0x1F,
                                      (texel >> 10) & 0x1F, abr) | 0x8000);
        } else {
            MASK_WRITE(dst, texel);
        }
        return;
    }
    int r = mod5(texel & 0x1F, r8);
    int g = mod5((texel >> 5) & 0x1F, g8);
    int b = mod5((texel >> 10) & 0x1F, b8);
    if (semi && (texel & 0x8000)) {
        MASK_WRITE(dst, blend5551(*dst, r, g, b, abr) | 0x8000);
    } else {
        MASK_WRITE(dst, (u16)(r | (g << 5) | (b << 10) | (texel & 0x8000)));
    }
}

static inline void put_flat(u16* dst, int r8, int g8, int b8, int semi,
                            int abr) {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
    psyz_flat_px++;
#endif
    int r = r8 >> 3, g = g8 >> 3, b = b8 >> 3;
    if (semi) {
        MASK_WRITE(dst, blend5551(*dst, r, g, b, abr));
    } else {
        MASK_WRITE(dst, (u16)(r | (g << 5) | (b << 10)));
    }
}

// ---- two pixels in a word --------------------------------------------------

/* Both blended, b the background's word, f the front's: blend5551 for all six
 * colours at once; the top bits come out as anything. Red and blue have a free
 * bit over them once green is out of the way, and green has one by itself: a sum
 * over 31 shows there and fills its colour, a difference below 0 takes it from
 * there and clears its colour. */
#define RB2 0x7C1F7C1Fu
#define RB2_OVER 0x80208020u
#define G2 0x03E003E0u
#define G2_OVER 0x04000400u
static inline __attribute__((always_inline)) u32 blend2(u32 b, u32 f, const int abr) {
    if (abr == 0) return (b & f) + (((b ^ f) & 0x7BDE7BDE) >> 1); /* what both have, and half of what one has */
    if (abr == 3) f = f >> 2 & 0x1CE71CE7;
    if (abr == 2) {
        const u32 rb = ((b & RB2) | RB2_OVER) - (f & RB2), g = ((b & G2) | G2_OVER) - (f & G2);
        const u32 ro = rb & RB2_OVER, go = g & G2_OVER;
        return (rb & (ro - (ro >> 5))) | (g & (go - (go >> 5)));
    }
    const u32 rb = (b & RB2) + (f & RB2), g = (b & G2) + (f & G2), ro = rb & RB2_OVER, go = g & G2_OVER;
    return ((rb | (ro - (ro >> 5))) & RB2) | ((g | (go - (go >> 5))) & G2);
}
/* Two texels in the light r, g, b: mod5 for all six at once, as each colour's
 * product has 13 bits. clamp: some light is over 0x80. */
static inline __attribute__((always_inline)) u32 mod2(u32 t, u32 r, u32 g, u32 b, const int clamp) {
    r = (t & 0x001F001F) * r >> 7 & 0x003F003F;
    g = (t >> 5 & 0x001F001F) * g >> 7 & 0x003F003F;
    b = (t >> 10 & 0x001F001F) * b >> 7 & 0x003F003F;
    if (clamp) { /* 32 and more: 31 */
        const u32 ro = r & 0x00200020, go = g & 0x00200020, bo = b & 0x00200020;
        r = (r | (ro - (ro >> 5))) & 0x001F001F;
        g = (g | (go - (go >> 5))) & 0x001F001F;
        b = (b | (bo - (bo >> 5))) & 0x001F001F;
    }
    return r | g << 5 | b << 10;
}

/* n pixels of a sprite from a 15-bit page, one texel after the other. MGS's
 * water copies the picture's rows onto themselves in this way, and what is
 * read may have been drawn a pixel before: two at a time are only read
 * together where the second is not what the first writes. */
static inline __attribute__((always_inline)) void sprite_direct_body(u16* d, const u16* s, int n, const SV* v,
                                                                     const int semi, const int abr, const int lit,
                                                                     const int clamp) {
    const u32 mor = (u32)st.mask_or * 0x10001u, r = (u32)v->r, g = (u32)v->g, b = (u32)v->b;
    if (n > 0 && ((uintptr_t)d & 2)) {
        put_texel(d++, *s++, v->r, v->g, v->b, semi, abr);
        n--;
    }
    if (d != s + 1) {
        for (; n >= 2; n -= 2, d += 2, s += 2) {
            const u32 t = ((uintptr_t)s & 2) ? s[0] | (u32)s[1] << 16 : *(const u32*)s;
            if (!(t << 16) || !(t >> 16) || (semi && (t & 0x80008000) != 0x80008000 && (t & 0x80008000))) {
                put_texel(d, (u16)t, v->r, v->g, v->b, semi, abr);
                put_texel(d + 1, (u16)(t >> 16), v->r, v->g, v->b, semi, abr);
                continue;
            }
            u32 c = lit ? mod2(t, r, g, b, clamp) | (t & 0x80008000) : t;
            if (semi && (t & 0x80008000)) c = blend2(*(const u32*)d, c, abr) | 0x80008000;
            *(u32*)d = c | mor;
        }
    }
    for (; n > 0; n--) put_texel(d++, *s++, v->r, v->g, v->b, semi, abr);
}
static void sprite_direct(u16* d, const u16* s, int n, const SV* v, int semi, int abr) {
    const int lit = !(v->r == 0x80 && v->g == 0x80 && v->b == 0x80), clamp = v->r > 0x80 || v->g > 0x80 || v->b > 0x80;
    if (!semi) {
        if (!lit) sprite_direct_body(d, s, n, v, 0, 0, 0, 0);
        else if (!clamp) sprite_direct_body(d, s, n, v, 0, 0, 1, 0);
        else sprite_direct_body(d, s, n, v, 0, 0, 1, 1);
    } else if (abr == 0) {
        sprite_direct_body(d, s, n, v, 1, 0, 1, 1);
    } else {
        sprite_direct_body(d, s, n, v, 1, abr, 1, 1);
    }
}

// Axis-aligned textured sprite (SPRT/SPRT_8/SPRT_16). PSX-exact sampling:
// u advances one texel per pixel, no interpolation.
SOFT_RASTER_IRAM static void raster_sprite(const SV* v, int w, int h, u16 tpage, u16 clut,
                          int semi) {
    Tex t = tex_from(tpage, clut);
    const int vshift = t.vshift;
    (void)vshift;
    int x0 = v->x + st.ox, y0 = v->y + st.oy;
    // clip once instead of testing every pixel
    int i0 = 0, i1 = w - 1, j0 = 0, j1 = h - 1;
    if (x0 + i0 < st.x0) i0 = st.x0 - x0;
    if (x0 + i1 > st.x1) i1 = st.x1 - x0;
    if (y0 + j0 < st.y0) j0 = st.y0 - y0;
    if (y0 + j1 > st.y1) j1 = st.y1 - y0;
    if (i0 > i1 || j0 > j1) {
        return;
    }
    PSLOT_PX(PSLOT_SPRITE, (i1 - i0 + 1) * (j1 - j0 + 1));
    tex_mark_dirty(x0 + i0, y0 + j0, x0 + i1, y0 + j1);
    for (int j = j0; j <= j1; j++) {
        u16* row = vram + (y0 + j) * VRAM_W;
        int tv = ((v->v + j) & t.vmask) | t.vor;
        int i = i0;
        if (t.bpp == 0) {
            // 4bpp: one halfword read serves four texels
            // Tilemap fast path: opaque, neutral modulation, u aligned to a
            // halfword. Four texels per source read, pixel pairs written as
            // one 32-bit store. Per-texel semantics are identical to the
            // general path (texel 0 stays transparent, neutral mod is a
            // passthrough), so output is bit-for-bit the same.
            if (!semi && MASK_FAST() && v->r == 0x80 && v->g == 0x80 && v->b == 0x80 &&
                ((v->u + i0) & 3) == 0 && ((i1 - i0) & 3) == 3) {
                u16* dst = &row[x0 + i0];
                const u16 mor = st.mask_or;
                const u32 mor2 = (u32)mor * 0x10001u;
                for (int n = i0; n <= i1; n += 4) {
                    u16 hw = TEX_HW(t.tbase, t.page, (((v->u + n) & t.umask) | t.uor) >> 2, tv);
                    u16 a = t.clut[hw & 0xF];
                    u16 b = t.clut[(hw >> 4) & 0xF];
                    u16 c = t.clut[(hw >> 8) & 0xF];
                    u16 d = t.clut[(hw >> 12) & 0xF];
                    if (a && b) {
                        *(u32*)dst = ((u32)a | ((u32)b << 16)) | mor2;
                    } else {
                        if (a) dst[0] = a | mor;
                        if (b) dst[1] = b | mor;
                    }
                    if (c && d) {
                        *(u32*)(dst + 2) = ((u32)c | ((u32)d << 16)) | mor2;
                    } else {
                        if (c) dst[2] = c | mor;
                        if (d) dst[3] = d | mor;
                    }
                    dst += 4;
                }
                continue;
            }
            while (i <= i1) {
                /* (a window is a multiple of 8 texels wide: the run of up to
                 * four texels in one halfword never crosses its edge) */
                int u = ((v->u + i) & t.umask) | t.uor;
                u16 hw = TEX_HW(t.tbase, t.page, u >> 2, tv);
                int nib = u & 3;
                do {
                    put_texel(&row[x0 + i], t.clut[(hw >> (nib * 4)) & 0xF],
                              v->r, v->g, v->b, semi, t.abr);
                    i++;
                    nib++;
                } while (nib < 4 && i <= i1);
            }
#ifndef SOFT_TILED_TEX
        } else if (t.bpp >= 2 && psyz_tex_rows && !st.mask_check) {
            /* (as long as the texels are neighbours: to the page's end, or
             * within the 8 texels a window's edge can come after) */
            const int window = t.umask != 0xFF || t.uor;
            while (i <= i1) {
                const int u = ((v->u + i) & t.umask) | t.uor;
                int n = window ? 8 - (u & 7) : 256 - u;
                if (n > i1 - i + 1) n = i1 - i + 1;
                sprite_direct(&row[x0 + i], &t.page[(tv << 10) + u], n, v, semi, t.abr);
                i += n;
            }
#endif
        } else {
            for (; i <= i1; i++) {
                put_texel(&row[x0 + i], tex_fetch(&t, v->u + i, tv), v->r,
                          v->g, v->b, semi, t.abr);
            }
        }
    }
}

/* A platform's block fill (the P4's PPA): the w x h block at (x, y) of
 * VRAM (rows stride pixels apart, VRAM_H of them) set to c; nonzero when it
 * filled it, zero to leave it to the CPU. Asked only for blocks big enough
 * to repay a transfer's setup, and only for the calling worker's own rows
 * (nothing else writes them while it waits). The CPU's fill misses the
 * cache on every line it writes (each is read from PSRAM before it is
 * overwritten): ~12 cycles a pixel, 2.8 ms for a full-screen clear. */
typedef int (*SoftFillFn)(u16* vram, int stride, int rows, int x, int y, int w, int h, u16 c);
SoftFillFn psyz_fill_hook;
#ifndef SOFT_FILL_MIN_PX
#define SOFT_FILL_MIN_PX 4096
#endif
static inline int soft_fill_hw(int x, int y, int w, int h, u16 c) {
    return psyz_fill_hook && w * h >= SOFT_FILL_MIN_PX && psyz_fill_hook(vram, VRAM_W, VRAM_H, x, y, w, h, c);
}

/* a row of a blended tile, f its colour twice */
static inline __attribute__((always_inline)) void tile_blend_row(u16* p, int n, u32 f, const int abr) {
    const u32 mor = (u32)st.mask_or * 0x10001u;
#define TILE2(b) (((abr == 0 ? blend2(b, f, 0) & 0x7FFF7FFF : blend2(b, f, abr))) | mor) /* (f has no top bits) */
    if ((uintptr_t)p & 2) {
        *p = (u16)TILE2(*p);
        p++;
        n--;
    }
    u32* q = (u32*)p;
    for (const u32* const e = q + (n >> 1); q < e; q++) *q = TILE2(*q);
    if (n & 1) *(u16*)q = (u16)TILE2(*(u16*)q);
#undef TILE2
}

// Flat rectangle (TILE family).
SOFT_RASTER_IRAM static void raster_tile(const SV* v, int w, int h, int semi, int abr) {
    int x0 = v->x + st.ox, y0 = v->y + st.oy;
    int xa = x0 < st.x0 ? st.x0 : x0;
    int xb = x0 + w - 1 > st.x1 ? st.x1 : x0 + w - 1;
    int ya = y0 < st.y0 ? st.y0 : y0;
    int yb = y0 + h - 1 > st.y1 ? st.y1 : y0 + h - 1;
    if (xa > xb || ya > yb) {
        return;
    }
    tex_mark_dirty(xa, ya, xb, yb);
    PSLOT_PX(PSLOT_TILE, (xb - xa + 1) * (yb - ya + 1));

    /* Opaque fill: nothing to read, nothing to interpolate, one colour for
     * every pixel -- so the general per-pixel path is all overhead. It matters
     * far more than a tile normally would, because MGS clears the frame with
     * ONE 320x224 tile: 71,680 pixels, more than half of everything the
     * rasterizer touches in a frame, each costing a branch and a single 16-bit
     * store into PSRAM. Writing pairs as one 32-bit store halves the store
     * count and lets the memory bus move a full word per transaction. Output
     * is bit-for-bit what put_flat produced. */
    if (!semi && MASK_FAST()) {
        u16 c = (u16)((v->r >> 3) | ((v->g >> 3) << 5) | ((v->b >> 3) << 10) | st.mask_or);
        if (soft_fill_hw(xa, ya, xb - xa + 1, yb - ya + 1, c)) {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            psyz_flat_px += (unsigned)((xb - xa + 1) * (yb - ya + 1));
#endif
            return;
        }
        u32 cc = (u32)c | ((u32)c << 16);
        for (int y = ya; y <= yb; y++) {
            u16* p = vram + y * VRAM_W + xa;
            int n = xb - xa + 1;
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            psyz_flat_px += (unsigned)(n > 0 ? n : 0);
#endif
            if ((xa & 1) && n > 0) {   /* odd start: one halfword to align */
                *p++ = c;
                n--;
            }
            {
                u32* q = (u32*)p;
                for (int k = n >> 1; k > 0; k--) {
                    *q++ = cc;
                }
                if (n & 1) {
                    *(u16*)q = c;
                }
            }
        }
        return;
    }

    if (semi && psyz_tex_rows && !st.mask_check) {
        const u32 f = (u32)(v->r >> 3 | v->g >> 3 << 5 | v->b >> 3 << 10) * 0x10001u;
        u16* p = vram + ya * VRAM_W + xa;
        for (int y = ya; y <= yb; y++, p += VRAM_W) {
            if (abr == 0) tile_blend_row(p, xb - xa + 1, f, 0);
            else if (abr == 1) tile_blend_row(p, xb - xa + 1, f, 1);
            else if (abr == 2) tile_blend_row(p, xb - xa + 1, f, 2);
            else tile_blend_row(p, xb - xa + 1, f >> 2 & 0x1CE71CE7, 1);
        }
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
        psyz_flat_px += (unsigned)((xb - xa + 1) * (yb - ya + 1));
#endif
        return;
    }
    for (int y = ya; y <= yb; y++) {
        u16* row = vram + y * VRAM_W;
        for (int x = xa; x <= xb; x++) {
            put_flat(&row[x], v->r, v->g, v->b, semi, abr);
        }
    }
}

// Triangle with gouraud + affine UV, integer edge functions, top-left rule.
// 2D game, orthographic: affine interpolation is exact.
// ---- specialised textured spans --------------------------------------------
//
// The generic per-pixel loop decided bpp, shading, blending and modulation
// anew for every texel, and on an in-order core those branches plus the
// reloads they force cost more than the texel itself. Here the decisions are
// template parameters of an always-inline body: each call site below with
// literal arguments becomes its own straight-line loop. Pixel semantics are
// those of put_texel (texel 0 never drawn, STP-gated blending, 0x80 neutral
// modulation), so output is bit-exact with the generic loop.
#ifndef TEX_VSHIFT
#define TEX_VSHIFT(t) ((t)->vshift)
#endif
/* Interpolated attributes (u, v, r, g, b) are 8.24 fixed point in a uint32_t
 * that wraps: the value is the top byte, (a >> 24), as the console's own
 * interpolators hold them (see the triangle setup below). */
typedef uint32_t attr_t;
#define ATTR_INT(a) ((int)((attr_t)(a) >> 24))
typedef struct {
    u16* dst;
    int n;
    attr_t ui, vi, udx, vdx;
    attr_t ri, gi, bi, rdx, gdx, bdx;
    int r8, g8, b8;
    const u16* lut; // flat modulation: [0..31] r, [32..63] g<<5, [64..95] b<<10
    u16 mor;        // plain: the mask bit set on every pixel written (0x8000 or 0)
} TexSpan;

/* plain: no texture window and no mask check, the mask bit set from the
 * span (the row loops; the dispatch handles all of it from the state) */
static inline __attribute__((always_inline)) void tex_span_body(
    const Tex* t, const TexSpan* sp, const int bpp, const int gouraud,
    const int semi, const int modulate, const int clamp, const int plain) {
    u16* __restrict dst = sp->dst;
    const u16* __restrict page = t->page;
    const int tbase = t->tbase;
    const int vshift = TEX_VSHIFT(t), umask = t->umask, vmask = t->vmask;
    const int uor = t->uor, vor = t->vor;
    (void)page;
    (void)tbase;
    (void)vshift;
    const u16* __restrict clut = t->clut;
    const int abr = t->abr;
    attr_t ui = sp->ui, vi = sp->vi;
    const attr_t udx = sp->udx, vdx = sp->vdx;
    attr_t ri = sp->ri, gi = sp->gi, bi = sp->bi;
    const attr_t rdx = sp->rdx, gdx = sp->gdx, bdx = sp->bdx;
    const u16* __restrict lut = sp->lut;
    const int mchk = plain ? 0 : st.mask_check;
    const u16 mor = plain ? sp->mor : st.mask_or;
    for (int n = sp->n; n > 0; n--, dst++, ui += udx, vi += vdx) {
        const int u = plain ? ATTR_INT(ui) : (ATTR_INT(ui) & umask) | uor;
        const int v = plain ? ATTR_INT(vi) : (ATTR_INT(vi) & vmask) | vor;
        u16 texel;
        if (bpp == 0) {
            const u16 hw = TEX_HW(tbase, page, u >> 2, v);
            texel = clut[(hw >> ((u & 3) << 2)) & 0xF];
        } else if (bpp == 1) {
            const u16 hw = TEX_HW(tbase, page, u >> 1, v);
            texel = clut[(hw >> ((u & 1) << 3)) & 0xFF];
        } else {
            texel = TEX_HW(tbase, page, u, v);
        }
        int r8 = 0, g8 = 0, b8 = 0;
        if (gouraud) {
            r8 = ATTR_INT(ri);
            g8 = ATTR_INT(gi);
            b8 = ATTR_INT(bi);
            ri += rdx; gi += gdx; bi += bdx;
        }
        if (texel == 0) {
            continue;
        }
        if (mchk && (*dst & 0x8000)) {
            continue;
        }
        if (!modulate && !gouraud) {
            if (semi && (texel & 0x8000)) {
                *dst = blend5551(*dst, texel & 0x1F, (texel >> 5) & 0x1F,
                                 (texel >> 10) & 0x1F, abr) | 0x8000 | mor;
            } else {
                *dst = texel | mor;
            }
            continue;
        }
        if (!gouraud) {
            /* flat modulation: the colour is the primitive's, so the three
             * channel products were tabled once per triangle */
            const u16 m = lut[texel & 0x1F] | lut[32 + ((texel >> 5) & 0x1F)] |
                          lut[64 + ((texel >> 10) & 0x1F)];
            if (semi && (texel & 0x8000)) {
                *dst = blend5551(*dst, m & 0x1F, (m >> 5) & 0x1F, (m >> 10) & 0x1F, abr) |
                       0x8000 | mor;
            } else {
                *dst = (u16)(m | (texel & 0x8000)) | mor;
            }
            continue;
        }
        /* gouraud: (tex5 * col8) >> 7, clamped to 31 only when some vertex
         * colour could take it past 31 (decided once per triangle) */
        int r = ((texel & 0x1F) * r8) >> 7;
        int g = (((texel >> 5) & 0x1F) * g8) >> 7;
        int b = (((texel >> 10) & 0x1F) * b8) >> 7;
        if (clamp) {
            if (r > 31) r = 31;
            if (g > 31) g = 31;
            if (b > 31) b = 31;
        }
        if (semi && (texel & 0x8000)) {
            *dst = blend5551(*dst, r, g, b, abr) | 0x8000 | mor;
        } else {
            *dst = (u16)(r | (g << 5) | (b << 10) | (texel & 0x8000)) | mor;
        }
    }
}

#define TEX_SPAN_CASE(bpp, g, s, m, c)                                         \
    case ((c) << 5) | ((bpp) << 3) | ((g) << 2) | ((s) << 1) | (m):            \
        tex_span_body(t, sp, bpp, g, s, m, c, 0);                              \
        break;
#define TEX_SPAN_CASES_BPP(bpp)                                                \
    TEX_SPAN_CASE(bpp, 0, 0, 0, 0) TEX_SPAN_CASE(bpp, 0, 0, 1, 0)              \
    TEX_SPAN_CASE(bpp, 0, 1, 0, 0) TEX_SPAN_CASE(bpp, 0, 1, 1, 0)              \
    TEX_SPAN_CASE(bpp, 1, 0, 1, 0) TEX_SPAN_CASE(bpp, 1, 1, 1, 0)              \
    TEX_SPAN_CASE(bpp, 1, 0, 1, 1) TEX_SPAN_CASE(bpp, 1, 1, 1, 1)

#ifndef SOFT_SPAN_IRAM
#define SOFT_SPAN_IRAM SOFT_RASTER_IRAM /* the span loops alone (a shell short of IRAM) */
#endif
/* benchmarks: 1 skips the span pixels, 2 everything after a triangle's
 * setup, 3 the triangles (what is left is the parsing around them), 4 draws
 * the span pixels into a row of internal RAM instead of VRAM */
int psyz_bench_skip;
u16* psyz_bench_page; /* mode 5's internal-RAM texture page */
#ifdef SOFT_RASTER_PROF_SPANS
/* modes 8 and 10 (timing only): a textured row's pixels go to a row of
 * internal RAM, per core, instead of VRAM */
static u16 bench_rows_c[2][1024 + 64];
static inline u16* bench_dst_row(int xl) { return &bench_rows_c[soft_core()][xl & 1023]; }
#endif
#ifndef SOFT_DISPATCH_IRAM
#define SOFT_DISPATCH_IRAM SOFT_SPAN_IRAM /* (the per-row dispatch: the reference path) */
#endif
SOFT_DISPATCH_IRAM static void tex_span_dispatch(const Tex* t, const TexSpan* sp,
                                               int gouraud, int semi, int modulate, int clamp) {
    if (psyz_bench_skip == 1) return;
    TexSpan scratch_sp;
    if (psyz_bench_skip == 4) {
        /* timing only: the pixels go to a row in internal RAM, not VRAM */
        static u16 scratch_row[1024] = {1};
        scratch_sp = *sp;
        scratch_sp.dst = scratch_row + 64;
        sp = &scratch_sp;
    }
    Tex scratch_t;
    if (psyz_bench_skip == 7 && psyz_bench_page) {
        /* timing only: texels from 4 rows of a page in internal RAM (the
         * bench allocates the 8 KB) */
        scratch_t = *t;
        scratch_t.page = psyz_bench_page;
        scratch_t.vmask = 3;
        scratch_t.vor &= 3;
        t = &scratch_t;
    }
    int bpp = t->bpp > 2 ? 2 : t->bpp;
    if (gouraud) {
        modulate = 1;
    } else {
        clamp = 0;
    }
    const int idx = (clamp << 5) | (bpp << 3) | ((gouraud ? 1 : 0) << 2) |
                    ((semi ? 1 : 0) << 1) | (modulate ? 1 : 0);
#ifdef SOFT_RASTER_PROF_SPANS
    const uint32_t c0 = esp_cpu_get_cycle_count();
#endif
    switch (idx) {
        TEX_SPAN_CASES_BPP(0)
        TEX_SPAN_CASES_BPP(1)
        TEX_SPAN_CASES_BPP(2)
    default:
        break;
    }
#ifdef SOFT_RASTER_PROF_SPANS
    PROFC.case_cy[idx] += esp_cpu_get_cycle_count() - c0;
    PROFC.case_px[idx] += (unsigned)sp->n;
    PROFC.case_rows[idx]++;
#endif
}

/* ---- triangle setup: the console's arithmetic ------------------------------
 *
 * The model the accuracy emulators (Mednafen, DuckStation) document for the
 * GPU, and the one used here for every triangle:
 *
 *  - The vertices are ordered by y. The edges are walked down the rows as
 *    32.32 fixed point: a vertex sits at x + 1 - 2^-21, and an edge moves by
 *    dx * 2^32 / dy per row, rounded away from zero. A row covers columns
 *    [left >> 32, right >> 32). The long edge (top to bottom vertex) is one
 *    side; the two short edges, joined at the middle vertex, are the other.
 *  - u, v, r, g, b are planes over (x, y): 8.24 fixed point in a wrapping
 *    32-bit value, the attribute the top byte. Each gradient is one 32-bit
 *    division truncated to 12 fractional bits. The planes start at the
 *    leftmost vertex with half a unit (12-bit) added, so a pixel's value is
 *    base + x * d/dx + y * d/dy, whatever order the rows are drawn in.
 *
 * The bounds the console imposes (at most 1023 wide and 511 tall) keep every
 * product here inside 32 bits. */
static inline int64_t tri_edge_x(int x) {
    /* (a multiply: x is negative left of the screen, where a shift is undefined) */
    return (int64_t)x * ((int64_t)1 << 32) + (((int64_t)1 << 32) - (1 << 11));
}
/* dx * 2^32 / dy rounded away from zero, dy > 0, |dx| < 2^11: three 32-bit
 * divides of 16 bits each instead of a 64-bit library division */
static inline int64_t tri_edge_step(int dx, int dy) {
    if (dx == 0) {
        return 0;
    }
    const uint32_t m = (uint32_t)(dx < 0 ? -dx : dx), d = (uint32_t)dy;
    const uint32_t q0 = m / d, r0 = m - q0 * d;
    const uint32_t t1 = (r0 << 16) / d, r1 = (r0 << 16) - t1 * d;
    const uint32_t t2 = ((r1 << 16) + d - 1) / d; /* the remainder rounds up */
    const uint64_t mag = ((uint64_t)q0 << 32) + ((uint64_t)t1 << 16) + t2;
    return dx < 0 ? -(int64_t)mag : (int64_t)mag;
}
/* an attribute's gradient: its cross product with the edge vectors over the
 * triangle's, truncated to 12 fractional bits, as 8.24 */
#define TRI_GRAD_Q(num, det) (((num) * 4096) / (det)) /* texels or levels a pixel, 12-bit fraction */
#define TRI_GRAD(num, det) ((attr_t)TRI_GRAD_Q(num, det) << 12)

/* A triangle's rows: the two sides at the first row, how they move, and at
 * which row the short side turns the corner at the middle vertex. */
typedef struct {
    int64_t x[2];     /* left [0] and right [1] at row y0, 32.32 */
    int64_t dx[2];
    int64_t turn_x;   /* the short side from row ty on */
    int64_t turn_dx;
    int y0, y1, ty;   /* rows y0..y1; ty: the turn (beyond y1: none) */
    int s;            /* which side is the short one */
    int cx0, cx1;     /* columns cx0 .. cx1 - 1 */
} TriEdges;
/* this row's columns [*xl, *xr) clipped, then both sides to the next row; 0
 * if the row is empty */
static inline int tri_row(TriEdges* e, int y, int* xl, int* xr) {
    if (y == e->ty) {
        e->x[e->s] = e->turn_x;
        e->dx[e->s] = e->turn_dx;
    }
    int l = (int)(e->x[0] >> 32), r = (int)(e->x[1] >> 32);
    e->x[0] += e->dx[0];
    e->x[1] += e->dx[1];
    if (l < e->cx0) l = e->cx0;
    if (r > e->cx1) r = e->cx1;
    *xl = l;
    *xr = r;
    return l < r;
}

#ifdef ESP_PLATFORM
/* Startup micro-benchmark of the textured span loop: the same 4bpp modulated
 * span over texture pages in PSRAM (one page, warm in the cache; 16 pages
 * cycling, 512 KB footprint, cold) and in internal RAM, walking the texture
 * along u (one cache line per 128 texels), along v (a new 2 KB row per
 * texel) and diagonally; destination rows in PSRAM, cold or warm. Separates
 * memory stalls from arithmetic without a cycle-accurate profiler. Reads
 * whatever VRAM holds (the CLUT has no zero entry so every texel is drawn);
 * writes rows 256.. of VRAM, so it runs once, before the game loads anything. */
static u16 bench_clut[16] __attribute__((aligned(64)));
static unsigned bench_run(const Tex* pages, int npages, u16* dst_base, int dst_cold,
                          attr_t udx, attr_t vdx, int vmask, int gouraud, int modulate) {
    TexSpan sp;
    const int n = 32, spans = 2048;
    static u16 bench_lut[96];
    for (int i = 0; i < 32; i++) {
        bench_lut[i] = (u16)mod5(i, 0x90);
        bench_lut[32 + i] = (u16)(mod5(i, 0x90) << 5);
        bench_lut[64 + i] = (u16)(mod5(i, 0x90) << 10);
    }
    memset(&sp, 0, sizeof sp);
    sp.lut = bench_lut;
    sp.udx = udx;
    sp.vdx = vdx;
    sp.n = n;
    sp.r8 = sp.g8 = sp.b8 = modulate ? 0x90 : 0x80;
    sp.ri = sp.gi = sp.bi = (attr_t)0x90 << 24;
    sp.rdx = sp.gdx = sp.bdx = (attr_t)-(1 << 20);
    const uint32_t t0 = esp_cpu_get_cycle_count();
    for (int s = 0; s < spans; s++) {
        sp.dst = dst_cold ? dst_base + (s & 255) * VRAM_W + ((s >> 8) & 7) * 64 : dst_base;
        sp.ui = (attr_t)((s * 37) & 0xFF) << 24;
        sp.vi = (attr_t)((s * 11) & vmask) << 24;
        tex_span_dispatch(&pages[s % npages], &sp, gouraud, 0, modulate, 1);
    }
    return (esp_cpu_get_cycle_count() - t0) / (unsigned)(n * spans);
}
/* DEV: the cost of a load walking down a column of rows (a texture's v, a
 * triangle's rows), at VRAM's pitch and padded ones: cycles per load, warm
 * (the column's 256 lines were just read) and the column's footprint */
static unsigned pitch_walk(const u16* base, int pitch, int rows, int write) {
    volatile u16 sink = 0;
    u16* b = (u16*)base;
    for (int v = 0; v < rows; v++) sink += b[v * pitch]; /* warm it */
    const uint32_t t0 = esp_cpu_get_cycle_count();
    for (int p = 0; p < 8; p++) {
        if (write) {
            for (int v = 0; v < rows; v++) b[v * pitch + p] = (u16)v;
        } else {
            unsigned acc = 0;
            for (int v = 0; v < rows; v++) acc += b[v * pitch + p];
            sink += (u16)acc;
        }
    }
    (void)sink;
    return (esp_cpu_get_cycle_count() - t0) / (unsigned)(8 * rows);
}
static void pitch_bench(void) {
    static const int pitches[4] = {1024, 1040, 1056, 1088};
    u16* buf = heap_caps_malloc((size_t)512 * 1088 * 2 + 64, MALLOC_CAP_SPIRAM);
    if (!buf) {
        printf("[bench] pitch: no memory\n");
        return;
    }
    for (int k = 0; k < 4; k++) {
        printf("[bench] pitch %d halfwords: cycles per load, rows walked down a column: 32 %u, 64 %u, 128 %u, "
               "256 %u, 512 %u | stores 256 %u\n",
               pitches[k], pitch_walk(buf, pitches[k], 32, 0), pitch_walk(buf, pitches[k], 64, 0),
               pitch_walk(buf, pitches[k], 128, 0), pitch_walk(buf, pitches[k], 256, 0),
               pitch_walk(buf, pitches[k], 512, 0), pitch_walk(buf, pitches[k], 256, 1));
    }
    free(buf);
}
void Draw_Benchmark(void) {
    static int done;
    if (done || !vram) {
        return;
    }
    done = 1;
    pitch_bench();
    for (int i = 0; i < 16; i++) {
        bench_clut[i] = (u16)(0x4210 + i * 0x421);
    }
    Tex pages[16];
    for (int i = 0; i < 16; i++) {
        pages[i].page = vram + (i & 15) * 64;
        pages[i].clut = bench_clut;
        pages[i].bpp = 0;
        pages[i].abr = 0;
        pages[i].tbase = ((i & 15) * 64 >> 3) << 6;
        pages[i].px = (i & 15) * 64;
        pages[i].py = 0;
        pages[i].vshift = 10;
        pages[i].umask = pages[i].vmask = 0xFF;
        pages[i].uor = pages[i].vor = 0;
    }
    u16* dst = vram + 256 * VRAM_W;
    const attr_t one = (attr_t)1 << 24;
    printf("[bench] 4bpp modulated span, cycles/px: psram page warm: u %u v %u diag %u\n",
           bench_run(pages, 1, dst, 0, one, 0, 0xFF, 0, 1),
           bench_run(pages, 1, dst, 0, 0, one, 0xFF, 0, 1),
           bench_run(pages, 1, dst, 0, one, one, 0xFF, 0, 1));
    printf("[bench] psram 16 pages cold, dst cold: u %u v %u diag %u | plain u %u gouraud u %u\n",
           bench_run(pages, 16, dst, 1, one, 0, 0xFF, 0, 1),
           bench_run(pages, 16, dst, 1, 0, one, 0xFF, 0, 1),
           bench_run(pages, 16, dst, 1, one, one, 0xFF, 0, 1),
           bench_run(pages, 16, dst, 1, one, 0, 0xFF, 0, 0),
           bench_run(pages, 16, dst, 1, one, 0, 0xFF, 1, 1));
    printf("[bench] psram 16 pages cold, dst warm: u %u v %u | 1 page warm, dst cold: u %u v %u\n",
           bench_run(pages, 16, dst, 0, one, 0, 0xFF, 0, 1),
           bench_run(pages, 16, dst, 0, 0, one, 0xFF, 0, 1),
           bench_run(pages, 1, dst, 1, one, 0, 0xFF, 0, 1),
           bench_run(pages, 1, dst, 1, 0, one, 0xFF, 0, 1));
}
#endif
#undef TEX_SPAN_CASE
#undef TEX_SPAN_CASES_BPP

/* A textured triangle's rows, one loop per (bpp, shading, blending,
 * modulation) chosen once per triangle: a row then costs its edge step and
 * its start values, not a span descriptor and a dispatch (TPM's triangles
 * average under eight pixels a row). Stepping and pixels are exactly those
 * of the per-row dispatch. */
typedef struct {
    TriEdges e;
    attr_t urow, vrow, rrow, grow, brow; /* the planes at (0, e.y0) */
    attr_t udx, udy, vdx, vdy, rdx, rdy, gdx, gdy, bdx, bdy;
    int r8, g8, b8;
    int clamp; /* gouraud: some vertex colour can modulate past 31 */
    const u16* lut;
    u16 mor; /* the mask bit set on every pixel (GP0 E6 bit 0) */
#ifdef SOFT_RASTER_PROF_SPANS
    unsigned* prof; /* rows, pixels */
#endif
} TriRows;

static inline __attribute__((always_inline)) void tex_rows_body(
    const Tex* t, const TriRows* q, const int bpp, const int gouraud,
    const int semi, const int modulate) {
    TriEdges e = q->e;
    attr_t rrow = q->rrow, grow = q->grow, brow = q->brow, urow = q->urow, vrow = q->vrow;
    const int clamp = gouraud && q->clamp;
    for (int y = e.y0; y <= e.y1; y++, rrow += q->rdy, grow += q->gdy, brow += q->bdy,
             urow += q->udy, vrow += q->vdy) {
        int xl, xr;
        if (!tri_row(&e, y, &xl, &xr)) {
            continue;
        }
        TexSpan sp;
        sp.dst = vram + y * VRAM_W + xl;
#ifdef SOFT_RASTER_PROF_SPANS
        if (psyz_bench_skip == 8 || psyz_bench_skip == 10) sp.dst = bench_dst_row(xl);
#endif
        sp.n = xr - xl;
#ifdef SOFT_RASTER_PROF_SPANS
        q->prof[0]++;
        q->prof[1] += (unsigned)sp.n;
#endif
        sp.ui = urow + (attr_t)xl * q->udx;
        sp.vi = vrow + (attr_t)xl * q->vdx;
        sp.udx = q->udx;
        sp.vdx = q->vdx;
        sp.r8 = q->r8;
        sp.g8 = q->g8;
        sp.b8 = q->b8;
        sp.lut = q->lut;
        sp.mor = q->mor;
        if (gouraud) {
            sp.ri = rrow + (attr_t)xl * q->rdx;
            sp.gi = grow + (attr_t)xl * q->gdx;
            sp.bi = brow + (attr_t)xl * q->bdx;
            sp.rdx = q->rdx;
            sp.gdx = q->gdx;
            sp.bdx = q->bdx;
            if (clamp) {
                tex_span_body(t, &sp, bpp, 1, semi, 1, 1, 1);
            } else {
                tex_span_body(t, &sp, bpp, 1, semi, 1, 0, 1);
            }
        } else {
            sp.ri = sp.gi = sp.bi = sp.rdx = sp.gdx = sp.bdx = 0;
            tex_span_body(t, &sp, bpp, 0, semi, modulate, 0, 1);
        }
    }
}
/* 4bpp, flat-modulated: the 16 palette entries modulated once per palette,
 * colour and mask bit (mclut), each entry the pixel to write (the texel's STP
 * bit and the mask bit in bit 15), the texel's STP bit again at bit 17 for
 * the blend, or 0x10000 for a transparent texel. One load per pixel instead
 * of the palette's and the three channel tables'. Exactly put_texel's
 * pixels. */
static inline __attribute__((always_inline)) void tex_span_pre4(
    const Tex* t, const TexSpan* sp, const uint32_t* __restrict mclut, const int semi, const int win) {
    u16* __restrict dst = sp->dst;
    const u16* __restrict page = t->page;
    const int tbase = t->tbase;
    const int vshift = TEX_VSHIFT(t);
    const int umask = t->umask, vmask = t->vmask, uor = t->uor, vor = t->vor;
    (void)page; (void)tbase; (void)vshift;
    const int abr = t->abr;
    attr_t ui = sp->ui, vi = sp->vi;
    const attr_t udx = sp->udx, vdx = sp->vdx;
    for (int n = sp->n; n > 0; n--, dst++, ui += udx, vi += vdx) {
        const int u = win ? (ATTR_INT(ui) & umask) | uor : ATTR_INT(ui);
        const int v = win ? (ATTR_INT(vi) & vmask) | vor : ATTR_INT(vi);
        const u16 hw = TEX_HW(tbase, page, u >> 2, v);
        const uint32_t e = mclut[(hw >> ((u & 3) << 2)) & 0xF];
        if (e & 0x10000) {
            continue;
        }
        if (semi && (e & 0x20000)) {
            *dst = blend5551(*dst, e & 0x1F, (e >> 5) & 0x1F, (e >> 10) & 0x1F, abr) | 0x8000;
        } else {
            *dst = (u16)e;
        }
    }
}
static inline __attribute__((always_inline)) void tex_rows_pre4(const Tex* t, const TriRows* q,
                                                                const int semi, const int win) {
    TriEdges e = q->e;
    attr_t urow = q->urow, vrow = q->vrow;
    const uint32_t* mclut = (const uint32_t*)q->lut;
    for (int y = e.y0; y <= e.y1; y++, urow += q->udy, vrow += q->vdy) {
        int xl, xr;
        if (!tri_row(&e, y, &xl, &xr)) {
            continue;
        }
        TexSpan sp;
        sp.dst = vram + y * VRAM_W + xl;
#ifdef SOFT_RASTER_PROF_SPANS
        if (psyz_bench_skip == 8 || psyz_bench_skip == 10) sp.dst = bench_dst_row(xl);
#endif
        sp.n = xr - xl;
#ifdef SOFT_RASTER_PROF_SPANS
        q->prof[0]++;
        q->prof[1] += (unsigned)sp.n;
#endif
        sp.ui = urow + (attr_t)xl * q->udx;
        sp.vi = vrow + (attr_t)xl * q->vdx;
        sp.udx = q->udx;
        sp.vdx = q->vdx;
        tex_span_pre4(t, &sp, mclut, semi, win);
    }
}
SOFT_SPAN_IRAM static void tex_rows_pre4_0(const Tex* t, const TriRows* q) { tex_rows_pre4(t, q, 0, 0); }
SOFT_SPAN_IRAM static void tex_rows_pre4_1(const Tex* t, const TriRows* q) { tex_rows_pre4(t, q, 1, 0); }
/* ...inside a texture window (TPM's tiled surfaces: 15% of its textured
 * triangles, all of them this case) */
SOFT_SPAN_IRAM static void tex_rows_pre4w_0(const Tex* t, const TriRows* q) { tex_rows_pre4(t, q, 0, 1); }
SOFT_SPAN_IRAM static void tex_rows_pre4w_1(const Tex* t, const TriRows* q) { tex_rows_pre4(t, q, 1, 1); }
/* the modulated palettes, per core; any VRAM write (uploads, moves, fills)
 * moves the generation and drops them all */
static soft_gen_t mclut_gen = 1;
static uint32_t mclut_c[2][16];
static unsigned mclut_key_c[2][3];

#define TEX_ROWS_FN(bpp, g, s, m)                                              \
    SOFT_SPAN_IRAM static void tex_rows_##bpp##g##s##m(const Tex* t, const TriRows* q) { \
        tex_rows_body(t, q, bpp, g, s, m);                                     \
    }
#define TEX_ROWS_FNS(bpp)                                                      \
    TEX_ROWS_FN(bpp, 0, 0, 0) TEX_ROWS_FN(bpp, 0, 0, 1) TEX_ROWS_FN(bpp, 0, 1, 0) \
    TEX_ROWS_FN(bpp, 0, 1, 1) TEX_ROWS_FN(bpp, 1, 0, 1) TEX_ROWS_FN(bpp, 1, 1, 1)
TEX_ROWS_FNS(0)
TEX_ROWS_FNS(1)
TEX_ROWS_FNS(2)
typedef void (*TexRowsFn)(const Tex*, const TriRows*);
/* [bpp][gouraud][semi][modulate]; gouraud always modulates */
static TexRowsFn const tex_rows_fns[3][2][2][2] = {
    {{{tex_rows_0000, tex_rows_0001}, {tex_rows_0010, tex_rows_0011}},
     {{tex_rows_0101, tex_rows_0101}, {tex_rows_0111, tex_rows_0111}}},
    {{{tex_rows_1000, tex_rows_1001}, {tex_rows_1010, tex_rows_1011}},
     {{tex_rows_1101, tex_rows_1101}, {tex_rows_1111, tex_rows_1111}}},
    {{{tex_rows_2000, tex_rows_2001}, {tex_rows_2010, tex_rows_2011}},
     {{tex_rows_2101, tex_rows_2101}, {tex_rows_2111, tex_rows_2111}}},
};
#ifndef PSYZ_TEX_ROWS_DEFAULT
#define PSYZ_TEX_ROWS_DEFAULT 1 /* (a desktop build can start on the reference) */
#endif
int psyz_tex_rows = PSYZ_TEX_ROWS_DEFAULT; /* 0: the per-row dispatch (reference) */

/* ---- gouraud modulation on the ESP32-P4's vector unit (PIE) ----------------
 *
 * A textured opaque gouraud triangle's rows in two steps: the texels of a row
 * fetched as before into a buffer laid out as the row's 16-byte blocks of
 * VRAM (0 outside the row), then each block shaded in 16-bit lanes and
 * merged into VRAM, the lanes whose texel is 0 keeping what was there. Per
 * lane, as the scalar loop:
 *   r = (t & 0x1F) * R >> 7, g = ((t >> 5) & 0x1F) * G >> 7, likewise b,
 *   each clamped to 31 where the triangle needs it, then r | g << 5 | b << 10
 *   | (t & 0x8000), and the mask bit where the GPU sets it (GP0 E6).
 * Each channel is the texel field in place times (colour << 7), shifted
 * right 14 (the unit's multiply keeps the 32-bit product), which for green
 * and blue lands the product already scaled to the field's place: masking
 * the bits below it is the shift's truncation. An unclamped channel can pass
 * 31 and spill into the next one, exactly as the scalar OR does.
 *
 * The colours' top bytes come from the planes as eight 32-bit sums,
 * base + j * d, whose upper halves an unzip gathers into one register. The
 * unit's 32-bit add saturates, and the planes wrap, so the sums are taken
 * halved: every plane value is a multiple of 4096 (12-bit gradients, see the
 * setup), so (base >> 1) + (j * d >> 1) never carries out, and its bits
 * 23..30 are the wrapped sum's top byte.
 *
 * The unit's semantics are undocumented: the kernel is used only after it
 * matched the scalar formula on random lanes once (pie_g_ready).
 * SOFT_PIE_CHECK (development) also compares every pixel it draws with the
 * scalar formula and reports the count in Draw_ProfReport.
 *
 * Inline asm: GCC itself emits no PIE instructions and never touches q0..q7;
 * their scalar operands must be x8..x15 (the "cr" constraint). The unit's
 * state is saved per task by FreeRTOS on first use. */
#if defined(ESP_PLATFORM) && defined(__riscv_xespv) && !defined(SOFT_RASTER_NO_PIE)
#define SOFT_PIE 1
typedef struct {
    attr_t off[3][2][4]; /* r, g, b: (j * d) >> 1 for the lanes 0..3, then 4..7 */
    attr_t base[4];      /* r, g, b at the block's first pixel, >> 1 */
} __attribute__((aligned(16))) PieG;
static PieG pie_g_c[2];
/* the constants in the order the kernel takes them: the colour byte in a
 * halved sum's upper half (bits 7..14); per channel the texel field, its
 * bound, and (g, b) the bits of its place; the texel's STP bit; the mask bit
 * set on every pixel (GP0 E6) */
static const u16 pie_g_k[2][2][12] __attribute__((aligned(16))) = {
    {{0x7F80, 0x001F, 0xFFFF, 0x03E0, 0xFFFF, 0x07E0, 0x7C00, 0xFFFF, 0xFC00, 0x8000, 0}, /* unclamped */
     {0x7F80, 0x001F, 0xFFFF, 0x03E0, 0xFFFF, 0x07E0, 0x7C00, 0xFFFF, 0xFC00, 0x8000, 0x8000}},
    {{0x7F80, 0x001F, 0x001F, 0x03E0, 0x03FF, 0x03E0, 0x7C00, 0x7FFF, 0x7C00, 0x8000, 0}, /* clamped */
     {0x7F80, 0x001F, 0x001F, 0x03E0, 0x03FF, 0x03E0, 0x7C00, 0x7FFF, 0x7C00, 0x8000, 0x8000}},
};
static inline __attribute__((always_inline)) void pie_set_sar(int s) {
    __asm__ volatile("esp.movx.w.sar %0" : : "cr"(s));
}
/* eight lanes: o[j] = the shaded t[j] where t[j] != 0 (t, o 16-byte aligned;
 * SAR = 14) */
static inline __attribute__((always_inline)) void pie_g_block(const u16* t, u16* o, const PieG* K,
                                                              const u16* kc) {
    const attr_t* pk = &K->off[0][0][0];
    const attr_t* pb = K->base;
    __asm__ volatile(
        "esp.vldbc.16.ip q7, %[pc], 2\n\t" /* 0x7F80 */
        "esp.vld.128.ip  q0, %[t], 0\n\t"  /* the texels */
        "esp.vldbc.32.ip q6, %[pb], 4\n\t" /* red: (base + j * d) >> 1 */
        "esp.vld.128.ip  q1, %[pk], 16\n\t"
        "esp.vld.128.ip  q2, %[pk], 16\n\t"
        "esp.vadd.u32    q1, q1, q6\n\t"
        "esp.vadd.u32    q2, q2, q6\n\t"
        "esp.vunzip.16   q1, q2\n\t"       /* q2: the sums' upper halves */
        "esp.andq        q3, q2, q7\n\t"   /* R << 7 */
        "esp.vldbc.32.ip q6, %[pb], 4\n\t" /* green */
        "esp.vld.128.ip  q1, %[pk], 16\n\t"
        "esp.vld.128.ip  q2, %[pk], 16\n\t"
        "esp.vadd.u32    q1, q1, q6\n\t"
        "esp.vadd.u32    q2, q2, q6\n\t"
        "esp.vunzip.16   q1, q2\n\t"
        "esp.andq        q4, q2, q7\n\t"   /* G << 7 */
        "esp.vldbc.32.ip q6, %[pb], 4\n\t" /* blue */
        "esp.vld.128.ip  q1, %[pk], 16\n\t"
        "esp.vld.128.ip  q2, %[pk], 16\n\t"
        "esp.vadd.u32    q1, q1, q6\n\t"
        "esp.vadd.u32    q2, q2, q6\n\t"
        "esp.vunzip.16   q1, q2\n\t"
        "esp.andq        q5, q2, q7\n\t"   /* B << 7 */
        "esp.vldbc.16.ip q7, %[pc], 2\n\t" /* r = min((t & 0x1F) * R >> 7, bound) */
        "esp.andq        q1, q0, q7\n\t"
        "esp.vmul.u16    q1, q1, q3\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t"
        "esp.vmin.u16    q6, q1, q7\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t" /* g: (t & 0x3E0) * G >> 7, to bits 5..10 */
        "esp.andq        q1, q0, q7\n\t"
        "esp.vmul.u16    q1, q1, q4\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t"
        "esp.vmin.u16    q1, q1, q7\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t"
        "esp.andq        q1, q1, q7\n\t"
        "esp.orq         q6, q6, q1\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t" /* b: (t & 0x7C00) * B >> 7, to bits 10..15 */
        "esp.andq        q1, q0, q7\n\t"
        "esp.vmul.u16    q1, q1, q5\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t"
        "esp.vmin.u16    q1, q1, q7\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t"
        "esp.andq        q1, q1, q7\n\t"
        "esp.orq         q6, q6, q1\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t" /* the texel's STP bit */
        "esp.andq        q1, q0, q7\n\t"
        "esp.orq         q6, q6, q1\n\t"
        "esp.vldbc.16.ip q7, %[pc], 2\n\t" /* the mask bit set */
        "esp.orq         q6, q6, q7\n\t"
        "esp.vld.128.ip  q1, %[o], 0\n\t"  /* merge: o ^ ((o ^ new) & ~(t == 0)) */
        "esp.zero.q      q2\n\t"
        "esp.vcmp.eq.u16 q2, q0, q2\n\t"
        "esp.xorq        q3, q6, q1\n\t"
        "esp.andq        q3, q3, q2\n\t"
        "esp.xorq        q6, q6, q3\n\t"
        "esp.vst.128.ip  q6, %[o], 0\n\t"
        : [t] "+cr"(t), [o] "+cr"(o), [pk] "+cr"(pk), [pb] "+cr"(pb), [pc] "+cr"(kc)
        :
        : "memory");
}
static inline void pie_g_offsets(PieG* K, attr_t rdx, attr_t gdx, attr_t bdx) {
    for (int j = 0; j < 4; j++) {
        K->off[0][0][j] = (rdx * (attr_t)j) >> 1;
        K->off[0][1][j] = (rdx * (attr_t)(j + 4)) >> 1;
        K->off[1][0][j] = (gdx * (attr_t)j) >> 1;
        K->off[1][1][j] = (gdx * (attr_t)(j + 4)) >> 1;
        K->off[2][0][j] = (bdx * (attr_t)j) >> 1;
        K->off[2][1][j] = (bdx * (attr_t)(j + 4)) >> 1;
    }
}
/* the scalar loop's pixel, for the check */
static u16 pie_g_ref(u16 t, attr_t r, attr_t g, attr_t b, int clamp) {
    int r5 = ((t & 0x1F) * ATTR_INT(r)) >> 7;
    int g5 = (((t >> 5) & 0x1F) * ATTR_INT(g)) >> 7;
    int b5 = (((t >> 10) & 0x1F) * ATTR_INT(b)) >> 7;
    if (clamp) {
        if (r5 > 31) r5 = 31;
        if (g5 > 31) g5 = 31;
        if (b5 > 31) b5 = 31;
    }
    return (u16)(r5 | (g5 << 5) | (b5 << 10) | (t & 0x8000));
}
static int pie_g_check(void) {
    PieG* K = &pie_g_c[soft_core()];
    u16 tb[8] __attribute__((aligned(16)));
    u16 ob[8] __attribute__((aligned(16)));
    u16 was[8];
    uint32_t s = 0x12345678u;
#define PIE_RND() (s ^= s << 13, s ^= s >> 17, s ^= s << 5, s)
    pie_set_sar(14);
    for (int it = 0; it < 50000; it++) {
        const int clamp = it & 1;
        attr_t d[3], b[3];
        for (int c = 0; c < 3; c++) {
            /* any even values (the planes' are multiples of 4096), wrapping */
            d[c] = PIE_RND() & ~1u;
            b[c] = PIE_RND() & ~1u;
            K->base[c] = b[c] >> 1;
        }
        pie_g_offsets(K, d[0], d[1], d[2]);
        for (int j = 0; j < 8; j++) {
            const uint32_t x = PIE_RND();
            tb[j] = (x & 0x30000) ? (u16)x : 0; /* a quarter transparent */
            ob[j] = was[j] = (u16)(x >> 18);
        }
        pie_g_block(tb, ob, K, pie_g_k[clamp][(it >> 1) & 1]);
        for (int j = 0; j < 8; j++) {
            const attr_t r = b[0] + d[0] * (attr_t)j, g = b[1] + d[1] * (attr_t)j, bl = b[2] + d[2] * (attr_t)j;
            const u16 want = tb[j] ? (u16)(pie_g_ref(tb[j], r, g, bl, clamp) | ((it & 2) ? 0x8000 : 0)) : was[j];
            if (ob[j] != want) {
                printf("[soft] PIE shading differs (lane %d, texel %04x, rgb %08x %08x %08x, clamp %d): %04x, "
                       "scalar %04x; scalar it is\n",
                       j, tb[j], (unsigned)r, (unsigned)g, (unsigned)bl, clamp, ob[j], want);
                return 0;
            }
        }
    }
#undef PIE_RND
    return 1;
}
static int pie_g_state = -1; /* -1 unchecked, 0 off, 1 on */
static inline int pie_g_ready(void) {
    if (pie_g_state < 0) {
        pie_g_state = pie_g_check(); /* (both cores may run it once) */
        if (pie_g_state) printf("[soft] PIE gouraud shading on\n");
    }
    return pie_g_state;
}
#ifdef SOFT_PIE_CHECK
unsigned psyz_pie_px, psyz_pie_bad; /* every shaded pixel against the scalar formula */
#endif

#define PIE_ROW 256 /* pixels a pass (a row's 16-byte blocks) */
/* A row costs the kernel a setup and its 16-byte blocks whole, however few of
 * their pixels it covers: shorter rows stay in the scalar loop. Measured on
 * the board: TPM's rows (8 px on average) are 9% slower all on the kernel and
 * even with this split; MGS's (18 px) are faster. */
#define PIE_MIN_ROW 12
static inline __attribute__((always_inline)) void tex_rows_pie(const Tex* t, const TriRows* q, const int bpp) {
    PieG* K = &pie_g_c[soft_core()];
    pie_g_offsets(K, q->rdx, q->gdx, q->bdx);
    const u16* kc = pie_g_k[q->clamp ? 1 : 0][q->mor ? 1 : 0];
    pie_set_sar(14);
    u16 tb[PIE_ROW] __attribute__((aligned(16)));
    const u16* __restrict page = t->page;
    const int tbase = t->tbase;
    const int vshift = TEX_VSHIFT(t);
    (void)page; (void)tbase; (void)vshift;
    const u16* __restrict clut = t->clut;
    const attr_t udx = q->udx, vdx = q->vdx, rdx = q->rdx, gdx = q->gdx, bdx = q->bdx;
    const attr_t r8 = rdx * 8, g8 = gdx * 8, b8 = bdx * 8;
    TriEdges e = q->e;
    attr_t rrow = q->rrow, grow = q->grow, brow = q->brow, urow = q->urow, vrow = q->vrow;
    for (int y = e.y0; y <= e.y1; y++, rrow += q->rdy, grow += q->gdy, brow += q->bdy,
             urow += q->udy, vrow += q->vdy) {
        int xl, xr;
        if (!tri_row(&e, y, &xl, &xr)) {
            continue;
        }
#ifdef SOFT_RASTER_PROF_SPANS
        q->prof[0]++;
        q->prof[1] += (unsigned)(xr - xl);
#endif
        u16* row = vram + y * VRAM_W;
        if (xr - xl < PIE_MIN_ROW) {
            TexSpan sp;
            sp.dst = row + xl;
            sp.n = xr - xl;
            sp.ui = urow + (attr_t)xl * udx;
            sp.vi = vrow + (attr_t)xl * vdx;
            sp.udx = udx;
            sp.vdx = vdx;
            sp.ri = rrow + (attr_t)xl * rdx;
            sp.gi = grow + (attr_t)xl * gdx;
            sp.bi = brow + (attr_t)xl * bdx;
            sp.rdx = rdx;
            sp.gdx = gdx;
            sp.bdx = bdx;
            sp.r8 = sp.g8 = sp.b8 = 0;
            sp.lut = q->lut;
            sp.mor = q->mor;
            if (q->clamp) {
                tex_span_body(t, &sp, bpp, 1, 0, 1, 1, 1);
            } else {
                tex_span_body(t, &sp, bpp, 1, 0, 1, 0, 1);
            }
            continue;
        }
        int x0 = xl & ~7; /* the pass's first block */
        do {
            const int xe = xr < x0 + PIE_ROW ? xr : x0 + PIE_ROW;
            const int nb = (xe - x0 + 7) >> 3;
            /* the lanes outside the row: 0, kept */
            ((uint64_t*)tb)[0] = ((uint64_t*)tb)[1] = 0;
            ((uint64_t*)tb)[2 * nb - 2] = ((uint64_t*)tb)[2 * nb - 1] = 0;
            attr_t ui = urow + (attr_t)xl * udx, vi = vrow + (attr_t)xl * vdx;
            for (u16 *p = tb + (xl - x0), *pe = tb + (xe - x0); p < pe; p++, ui += udx, vi += vdx) {
                const int u = ATTR_INT(ui), v = ATTR_INT(vi);
                if (bpp == 0) {
                    const u16 hw = TEX_HW(tbase, page, u >> 2, v);
                    *p = clut[(hw >> ((u & 3) << 2)) & 0xF];
                } else if (bpp == 1) {
                    const u16 hw = TEX_HW(tbase, page, u >> 1, v);
                    *p = clut[(hw >> ((u & 1) << 3)) & 0xFF];
                } else {
                    *p = TEX_HW(tbase, page, u, v);
                }
            }
            attr_t rb = rrow + (attr_t)x0 * rdx, gb = grow + (attr_t)x0 * gdx, bb = brow + (attr_t)x0 * bdx;
            for (int k = 0; k < nb; k++, rb += r8, gb += g8, bb += b8) {
                K->base[0] = rb >> 1;
                K->base[1] = gb >> 1;
                K->base[2] = bb >> 1;
                pie_g_block(tb + 8 * k, row + x0 + 8 * k, K, kc);
            }
#ifdef SOFT_PIE_CHECK
            for (int x = xl; x < xe; x++) {
                const u16 tx = tb[x - x0];
                if (tx) {
                    const u16 want = pie_g_ref(tx, rrow + (attr_t)x * rdx, grow + (attr_t)x * gdx,
                                               brow + (attr_t)x * bdx, q->clamp) | q->mor;
                    psyz_pie_px++;
                    if (row[x] != want && psyz_pie_bad++ < 8) {
                        printf("[soft] PIE pixel %d,%d: %04x, scalar %04x (texel %04x)\n", x, y, row[x], want, tx);
                    }
                }
            }
#endif
            x0 += PIE_ROW;
            xl = x0;
        } while (x0 < xr);
    }
}
SOFT_SPAN_IRAM static void tex_rows_pie_0(const Tex* t, const TriRows* q) { tex_rows_pie(t, q, 0); }
SOFT_SPAN_IRAM static void tex_rows_pie_1(const Tex* t, const TriRows* q) { tex_rows_pie(t, q, 1); }
SOFT_SPAN_IRAM static void tex_rows_pie_2(const Tex* t, const TriRows* q) { tex_rows_pie(t, q, 2); }
static TexRowsFn const tex_rows_pie_fns[3] = {tex_rows_pie_0, tex_rows_pie_1, tex_rows_pie_2};
#endif

// Fast path for the dominant WRP case: opaque untextured spans (the big
// gouraud background quads). The inner loop steps only RGB and writes pixel
// pairs with 32-bit stores; pixels are those of the generic loop.
__attribute__((noinline)) SOFT_RASTER_IRAM static void tri_flat_rows(const TriRows* q, int gouraud) {
    TriEdges e = q->e;
    attr_t rrow = q->rrow, grow = q->grow, brow = q->brow;
    const attr_t rdx = q->rdx, gdx = q->gdx, bdx = q->bdx;
    const attr_t fr = gouraud ? 0 : (attr_t)q->r8 << 24, fg = gouraud ? 0 : (attr_t)q->g8 << 24,
                 fb = gouraud ? 0 : (attr_t)q->b8 << 24;
    const u16 mor = q->mor;
    for (int y = e.y0; y <= e.y1; y++, rrow += q->rdy, grow += q->gdy, brow += q->bdy) {
        int xl, xr;
        if (!tri_row(&e, y, &xl, &xr)) {
            continue;
        }
        attr_t ri = gouraud ? rrow + (attr_t)xl * rdx : fr;
        attr_t gi = gouraud ? grow + (attr_t)xl * gdx : fg;
        attr_t bi = gouraud ? brow + (attr_t)xl * bdx : fb;
        u16* p = vram + y * VRAM_W + xl;
        int n = xr - xl;
#ifdef SOFT_RASTER_PROF_SPANS
        q->prof[1] += (unsigned)n;
#endif
#define SPAN_PIX() (u16)((ri >> 27) | ((gi >> 27) << 5) | ((bi >> 27) << 10) | mor)
        if (((uintptr_t)p & 2) && n) {
            *p++ = SPAN_PIX();
            ri += rdx; gi += gdx; bi += bdx;
            n--;
        }
        u32* p2 = (u32*)p;
        while (n >= 2) {
            u16 lo = SPAN_PIX();
            ri += rdx; gi += gdx; bi += bdx;
            u16 hi = SPAN_PIX();
            ri += rdx; gi += gdx; bi += bdx;
            *p2++ = (u32)lo | ((u32)hi << 16);
            n -= 2;
        }
        if (n) {
            *(u16*)p2 = SPAN_PIX();
        }
#undef SPAN_PIX
    }
}
/* a run of one colour over what is there, f that colour twice */
static inline __attribute__((always_inline)) void blend_run(u16* p, int n, u32 f, int abr) {
    if (abr == 0) tile_blend_row(p, n, f, 0);
    else if (abr == 1) tile_blend_row(p, n, f, 1);
    else if (abr == 2) tile_blend_row(p, n, f, 2);
    else tile_blend_row(p, n, f >> 2 & 0x1CE71CE7, 1);
}
/* Untextured, over what is there. MGS darkens the edges of the picture with
 * these: gradients that go down it, so that a row has one colour. */
__attribute__((noinline)) static void tri_blend_rows(const TriRows* q, int gouraud, int abr) {
    TriEdges e = q->e;
    attr_t rrow = q->rrow, grow = q->grow, brow = q->brow;
    const attr_t rdx = q->rdx, gdx = q->gdx, bdx = q->bdx;
    const u32 flat = (u32)(q->r8 >> 3 | q->g8 >> 3 << 5 | q->b8 >> 3 << 10);
#define BLEND_LIGHT(r, g, b) ((r) >> 27 | ((g) >> 27) << 5 | ((b) >> 27) << 10)
    for (int y = e.y0; y <= e.y1; y++, rrow += q->rdy, grow += q->gdy, brow += q->bdy) {
        int xl, xr;
        if (!tri_row(&e, y, &xl, &xr)) {
            continue;
        }
#ifdef SOFT_RASTER_PROF_SPANS
        q->prof[1] += (unsigned)(xr - xl);
#endif
        u16* p = vram + y * VRAM_W + xl;
        int n = xr - xl;
        if (!gouraud || !(rdx | gdx | bdx)) {
            blend_run(p, n, (gouraud ? BLEND_LIGHT(rrow, grow, brow) : flat) * 0x10001u, abr);
            continue;
        }
        attr_t ri = rrow + (attr_t)xl * rdx, gi = grow + (attr_t)xl * gdx, bi = brow + (attr_t)xl * bdx;
        for (; n > 0; n--, p++, ri += rdx, gi += gdx, bi += bdx) {
            blend_run(p, 1, BLEND_LIGHT(ri, gi, bi) * 0x10001u, abr);
        }
    }
#undef BLEND_LIGHT
}

// Generic loop: the reference the specialised paths match.
__attribute__((noinline)) static void tri_generic_rows(const Tex* t, const TriRows* q, int textured,
                                                       int gouraud, int semi, int tex_mode) {
    TriEdges e = q->e;
    attr_t rrow = q->rrow, grow = q->grow, brow = q->brow, urow = q->urow, vrow = q->vrow;
    const attr_t rdx = q->rdx, gdx = q->gdx, bdx = q->bdx, udx = q->udx, vdx = q->vdx;
    for (int y = e.y0; y <= e.y1; y++, rrow += q->rdy, grow += q->gdy, brow += q->bdy,
             urow += q->udy, vrow += q->vdy) {
        int xl, xr;
        if (!tri_row(&e, y, &xl, &xr)) {
            continue;
        }
#ifdef SOFT_RASTER_PROF_SPANS
        q->prof[1] += (unsigned)(xr - xl);
#endif
        attr_t ri = rrow + (attr_t)xl * rdx;
        attr_t gi = grow + (attr_t)xl * gdx;
        attr_t bi = brow + (attr_t)xl * bdx;
        attr_t ui = urow + (attr_t)xl * udx;
        attr_t vi = vrow + (attr_t)xl * vdx;
        u16* row = vram + y * VRAM_W;
        if (textured) {
            TexSpan sp = {row + xl, xr - xl, ui, vi, udx, vdx,
                          ri, gi, bi, rdx, gdx, bdx, q->r8, q->g8, q->b8, q->lut};
#ifdef SOFT_RASTER_PROF_SPANS
            const uint32_t sp0 = esp_cpu_get_cycle_count();
            tex_span_dispatch(t, &sp, gouraud, semi, tex_mode, q->clamp);
            psyz_prof_span_cy += esp_cpu_get_cycle_count() - sp0;
            psyz_prof_rows++;
            psyz_prof_px += (unsigned)sp.n;
#else
            tex_span_dispatch(t, &sp, gouraud, semi, tex_mode, q->clamp);
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            psyz_prof_rows++;
            psyz_prof_px += (unsigned)sp.n;
#endif
#endif
            continue;
        }
        for (int x = xl; x < xr; x++, ri += rdx, gi += gdx, bi += bdx) {
            int r8 = q->r8, g8 = q->g8, b8 = q->b8;
            if (gouraud) {
                r8 = ATTR_INT(ri);
                g8 = ATTR_INT(gi);
                b8 = ATTR_INT(bi);
            }
            put_flat(&row[x], r8, g8, b8, semi, (cur_tpage >> 5) & 3);
        }
    }
}

SOFT_RASTER_IRAM static void raster_tri(const SV* a, const SV* b, const SV* c, int textured,
                       u16 tpage, u16 clut, int semi, int gouraud) {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
    const uint32_t prof_setup_t0 = esp_cpu_get_cycle_count();
#endif
    PSLOT_T0(pt_t0);
#if defined(ESP_PLATFORM) && defined(SOFT_RASTER_PROF_SPANS)
    uint32_t pt_c = pt_t0, pt_ci = pt_t0_i;
#endif
    /* the core's drawing state, reached once (see soft_core) */
    const int cid = soft_core();
    const SoftState* const S = &st_c[cid];
    const SV* const sv[3] = {a, b, c};
    const int px[3] = {a->x + S->ox, b->x + S->ox, c->x + S->ox};
    const int py[3] = {a->y + S->oy, b->y + S->oy, c->y + S->oy};

    if (psyz_bench_skip == 3) return;
    /* the planes start at the leftmost vertex; among equals the console takes
     * b over a, c over b, and c over a only when strictly left of it */
    const int core = px[1] <= px[0] ? (px[2] <= px[1] ? 2 : 1) : (px[2] < px[0] ? 2 : 0);
    /* top to bottom; vertices on one row keep their order */
    int o0 = 0, o1 = 1, o2 = 2, ot;
    if (py[o2] < py[o1]) { ot = o1; o1 = o2; o2 = ot; }
    if (py[o1] < py[o0]) { ot = o0; o0 = o1; o1 = ot; }
    if (py[o2] < py[o1]) { ot = o1; o1 = o2; o2 = ot; }
    const int x0 = px[o0], y0 = py[o0], x1 = px[o1], y1 = py[o1], x2 = px[o2], y2 = py[o2];
    if (y0 == y2) {
        return;
    }
    const int minx = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2);
    const int maxx = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
    {
        /* one-shot: where is the rasterizer writing, and what is it clipping
         * to? Compare against the framebuffer the scanout reads. */
        extern unsigned short *g_RawVram;
        static int shown = 3;
        if (shown > 0) {
            shown--;
            printf("[rast] vram %p g_RawVram %p ofs %d,%d clip %d,%d..%d,%d "
                   "tri %d,%d %d,%d %d,%d\n",
                   (void*)vram, (void*)g_RawVram, S->ox, S->oy,
                   S->x0, S->y0, S->x1, S->y1, px[0], py[0], px[1], py[1], px[2], py[2]);
        }
        /* classify: is the world missing because it lands outside the screen,
         * or because it projects to sub-pixel size? */
        if (maxx < S->x0 || minx > S->x1 || y2 < S->y0 || y0 > S->y1) {
            psyz_tri_off++;
        } else if ((maxx - minx) < 2 && (y2 - y0) < 2) {
            psyz_tri_tiny++;
        } else {
            psyz_tri_ok++;
        }
    }
#endif
    /* The PSX GPU refuses any polygon wider than 1023 or taller than 511, and
     * that refusal is load-bearing rather than a curiosity. When a polygon
     * crosses behind the camera its projection is meaningless and the GTE pins
     * the offending vertices at its +/-1024 clamp, producing a quad that
     * stretches from one clamp corner across the whole screen. The console
     * simply drops those. Without the rule a software rasterizer draws them at
     * full size: on this board a searchlight cone came out as a moving white
     * sheet over the dock, with the HUD and the credit text still legible on
     * top of it because they are drawn afterwards -- three full screens of
     * texels per frame and 142 ms to raster.
     *
     * Measured on the RAW extents, before clipping to the drawing area: the
     * clip would shrink every one of them to screen size and hide exactly the
     * property being tested. (The bound also keeps the setup's products below
     * in 32 bits.) */
    if ((maxx - minx) > 1023 || (y2 - y0) > 511) {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
        psyz_tri_huge++;
#endif
        return;
    }
    const int det = (x1 - x0) * (y2 - y1) - (x2 - x1) * (y1 - y0);
    if (det == 0) {
        return;
    }
    /* rows y0 .. y2 - 1 and columns minx .. maxx - 1 at most, clipped to the
     * draw area and this worker's band */
    const int ylo = y0 > S->y0 ? y0 : S->y0;
    const int yhi = y2 - 1 < S->y1 ? y2 - 1 : S->y1;
    const int cx0 = minx > S->x0 ? minx : S->x0;
    const int cx1 = maxx - 1 < S->x1 ? maxx - 1 : S->x1;
    if (ylo > yhi || cx0 > cx1) {
        return;
    }
    tex_mark_dirty(cx0, ylo, cx1, yhi);
    PSUB(PSLOT_SU_CLIP);

    Tex t;
    int tex_mode = 0;
    if (textured) {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
        const uint32_t tf0 = esp_cpu_get_cycle_count();
#endif
        t = tex_from(tpage, clut);
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
        psyz_prof_texfrom_cy += esp_cpu_get_cycle_count() - tf0;
#endif
        tex_mode = (!gouraud && a->r == 0x80 && a->g == 0x80 && a->b == 0x80) ? 0 : 1;
    }
    PSUB(PSLOT_SU_TEX);

    /* The edges. The long one runs from the top vertex; each short one starts
     * from the vertex the console starts it from, which depends on where the
     * planes start (it draws those parts bottom-up). */
    TriEdges e;
    {
        const int64_t sl = tri_edge_step(x2 - x0, y2 - y0);
        const int64_t su = y1 > y0 ? tri_edge_step(x1 - x0, y1 - y0) : 0;
        const int64_t sw = y2 > y1 ? tri_edge_step(x2 - x1, y2 - y1) : 0;
        const int kc = core == o0 ? 0 : core == o1 ? 1 : 2;
        const int ux = kc == 0 ? x0 : x1, uy = kc == 0 ? y0 : y1; /* upper short side's start */
        const int wx = kc == 2 ? x2 : x1, wy = kc == 2 ? y2 : y1; /* lower short side's start */
        e.s = y1 == y0 ? x1 > x0 : su > sl; /* 1: the short sides are on the right */
        e.x[e.s ^ 1] = tri_edge_x(x0) + (int64_t)(ylo - y0) * sl;
        e.dx[e.s ^ 1] = sl;
        if (ylo < y1) {
            e.x[e.s] = tri_edge_x(ux) + (int64_t)(ylo - uy) * su;
            e.dx[e.s] = su;
            e.turn_x = tri_edge_x(wx) + (int64_t)(y1 - wy) * sw;
            e.turn_dx = sw;
            e.ty = y1;
        } else {
            e.x[e.s] = tri_edge_x(wx) + (int64_t)(ylo - wy) * sw;
            e.dx[e.s] = sw;
            e.turn_x = 0;
            e.turn_dx = 0;
            e.ty = yhi + 1;
        }
        e.y0 = ylo;
        e.y1 = yhi;
        e.cx0 = cx0;
        e.cx1 = cx1 + 1;
    }
    PSUB(PSLOT_SU_EDGE);
    /* flat modulation's table: kept per core, rebuilt only when the colour
     * changes (a 96-entry rebuild cost more than drawing a small triangle) */
    static u16 mod_lut_c[2][96];
    static int mod_key_c[2] = {-1, -1};
    u16* const mod_lut = mod_lut_c[cid];
    if (textured && tex_mode && !gouraud) {
        const int key = a->r | (a->g << 8) | (a->b << 16);
        if (key != mod_key_c[cid]) {
            mod_key_c[cid] = key;
            for (int i = 0; i < 32; i++) {
                mod_lut[i] = (u16)mod5(i, a->r);
                mod_lut[32 + i] = (u16)(mod5(i, a->g) << 5);
                mod_lut[64 + i] = (u16)(mod5(i, a->b) << 10);
            }
            PSLOT_PX(PSLOT_SU_MOD, 1); /* (rebuilds) */
        }
    }
    PSUB(PSLOT_SU_MOD);

    /* The planes: one division per gradient (ten for a gouraud textured
     * triangle), then each plane moved from the leftmost vertex, where it
     * holds the vertex's value plus half a unit, to (0, ylo). */
    const SV* const s0 = sv[o0];
    const SV* const s1 = sv[o1];
    const SV* const s2 = sv[o2];
    const SV* const sc = sv[core];
    const int xc = px[core], yc = py[core];
#define GRAD_QX(f) TRI_GRAD_Q((s1->f - s0->f) * (y2 - y1) - (s2->f - s1->f) * (y1 - y0), det)
#define GRAD_QY(f) TRI_GRAD_Q((x1 - x0) * (s2->f - s1->f) - (x2 - x1) * (s1->f - s0->f), det)
#define GRAD_X(f) ((attr_t)GRAD_QX(f) << 12)
#define GRAD_Y(f) ((attr_t)GRAD_QY(f) << 12)
#define PLANE_ROW(f, dx, dy)                                                   \
    (((((attr_t)sc->f << 12) + 2048) << 12) - (attr_t)xc * (dx) + (attr_t)(ylo - yc) * (dy))
    attr_t rdx = 0, rdy = 0, gdx = 0, gdy = 0, bdx = 0, bdy = 0;
    attr_t udx = 0, udy = 0, vdx = 0, vdy = 0;
    attr_t rrow = 0, grow = 0, brow = 0, urow = 0, vrow = 0;
    int clamp = 0;
#if defined(ESP_PLATFORM) && defined(SOFT_RASTER_PROF_SPANS)
    if (gouraud && a->r == b->r && b->r == c->r && a->g == b->g && b->g == c->g && a->b == b->b && b->b == c->b) {
        PSLOT_PX(PSLOT_SU_GRAD, 1); /* (equal colours) */
        if (a->r == 0x80 && a->g == 0x80 && a->b == 0x80) PSLOT_PX(PSLOT_SU_CLIP, 1); /* (all neutral) */
    }
#endif
    if (gouraud) {
        rdx = GRAD_X(r); rdy = GRAD_Y(r);
        gdx = GRAD_X(g); gdy = GRAD_Y(g);
        bdx = GRAD_X(b); bdy = GRAD_Y(b);
        rrow = PLANE_ROW(r, rdx, rdy);
        grow = PLANE_ROW(g, gdx, gdy);
        brow = PLANE_ROW(b, bdx, bdy);
        /* An interpolated colour never exceeds the largest vertex colour: the
         * pixels drawn lie inside the triangle, and the truncated gradients
         * err by under 1534/4096 of a unit over the largest triangle, less
         * than the half unit the planes start with leaves. (t5 * c) >> 7
         * passes 31 only from c = 0x85. */
        int cmax = a->r;
        if (a->g > cmax) cmax = a->g;
        if (a->b > cmax) cmax = a->b;
        if (b->r > cmax) cmax = b->r;
        if (b->g > cmax) cmax = b->g;
        if (b->b > cmax) cmax = b->b;
        if (c->r > cmax) cmax = c->r;
        if (c->g > cmax) cmax = c->g;
        if (c->b > cmax) cmax = c->b;
        clamp = cmax > 0x84;
    }
    if (textured) {
        const int qux = GRAD_QX(u), quy = GRAD_QY(u), qvx = GRAD_QX(v), qvy = GRAD_QY(v);
        udx = (attr_t)qux << 12; udy = (attr_t)quy << 12;
        vdx = (attr_t)qvx << 12; vdy = (attr_t)qvy << 12;
        (void)qux; (void)quy; (void)qvx; (void)qvy;
        urow = PLANE_ROW(u, udx, udy);
        vrow = PLANE_ROW(v, vdx, vdy);
#ifdef SOFT_MIP_TEX
        {
            /* texels per pixel along x and y, from the larger axis step:
             * the divisions' own results (12-bit fraction), not the packed
             * 8.24 steps, which wrap past 128 texels a pixel */
#define GRAD_MAG(q) ((q) < 0 ? 0u - (uint32_t)(q) : (uint32_t)(q))
            uint32_t s = GRAD_MAG(qux), s2 = GRAD_MAG(qvx);
            if (s2 > s) s = s2;
            s2 = GRAD_MAG(quy);
            if (s2 > s) s = s2;
            s2 = GRAD_MAG(qvy);
            if (s2 > s) s = s2;
#undef GRAD_MAG
            const int level = s >= (8u << 12) ? 3 : s >= (4u << 12) ? 2 : s >= (2u << 12) ? 1 : 0;
#ifdef ESP_PLATFORM
            PROFC.mip_tris[level]++;
#endif
            if (level && t.bpp <= 1 && psyz_mip_enable) {
                /* palette textures only: a 15-bit page is a frame-buffer
                 * effect or a movie frame, sampled live */
                tex_mip(&t, level);
                if (t.vshift != 10) { /* the level is available (approximate) */
                    udx = (attr_t)((int32_t)udx >> level); udy = (attr_t)((int32_t)udy >> level);
                    vdx = (attr_t)((int32_t)vdx >> level); vdy = (attr_t)((int32_t)vdy >> level);
                    urow >>= level; vrow >>= level;
                }
            }
        }
#endif
    }
#undef GRAD_X
#undef GRAD_Y
#undef GRAD_QX
#undef GRAD_QY
#undef PLANE_ROW
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
    /* slot 5: the per-triangle setup, from entry to here */
    psyz_prof_cy[5] += esp_cpu_get_cycle_count() - prof_setup_t0;
    psyz_prof_n[5]++;
#endif

#if defined(ESP_PLATFORM) && defined(SOFT_RASTER_PROF_SPANS)
    PSUB(PSLOT_SU_GRAD);
    PSLOT_ADD(PSLOT_SETUP, pt_t0, 0);
    unsigned prof_acc[2] = {0, 0}; /* rows, pixels */
#endif
    PSLOT_T0(pl_t0);
    if (psyz_bench_skip == 2) return;
#ifdef SOFT_RASTER_PROF_SPANS
    if (textured && (psyz_bench_skip == 9 || psyz_bench_skip == 10) && psyz_bench_page) {
        t.page = psyz_bench_page; /* (timing only: 4 rows of texels in internal RAM) */
        t.vmask = 3;
        t.vor &= 3;
    }
#endif
    /* the row loops draw without the mask bit, and only the pre-modulated
     * palette's handles a texture window; the rest take the per-row dispatch */
    TriRows q;
    q.e = e;
    q.urow = urow; q.vrow = vrow; q.rrow = rrow; q.grow = grow; q.brow = brow;
    q.udx = udx; q.udy = udy; q.vdx = vdx; q.vdy = vdy;
    q.rdx = rdx; q.rdy = rdy; q.gdx = gdx; q.gdy = gdy; q.bdx = bdx; q.bdy = bdy;
    q.r8 = a->r; q.g8 = a->g; q.b8 = a->b;
    q.clamp = clamp;
    q.lut = mod_lut;
    q.mor = S->mask_or;
#ifdef SOFT_RASTER_PROF_SPANS
    q.prof = prof_acc;
#endif
    const int win = textured && (t.umask != 0xFF || t.vmask != 0xFF || (t.uor | t.vor));
    const int pre4 = textured && t.bpp == 0 && tex_mode && !gouraud && psyz_tex_rows == 1;
    if (textured && psyz_tex_rows && psyz_bench_skip != 1 && psyz_bench_skip != 4 && !S->mask_check &&
        (!win || pre4)) {
        const int bpp = t.bpp > 2 ? 2 : t.bpp;
        if (pre4) {
            uint32_t* mc = mclut_c[cid];
            unsigned* key = mclut_key_c[cid];
            const unsigned ck = (unsigned)a->r | ((unsigned)a->g << 8) | ((unsigned)a->b << 16) |
                                ((unsigned)S->mask_or << 9);
            const unsigned mgen = GEN_LOAD(mclut_gen);
            if (key[0] != mgen || key[1] != clut || key[2] != ck) {
                key[0] = mgen;
                key[1] = clut;
                key[2] = ck;
                for (int i = 0; i < 16; i++) {
                    const u16 texel = t.clut[i];
                    mc[i] = texel == 0 ? 0x10000u
                                       : (uint32_t)(mod_lut[texel & 0x1F] | mod_lut[32 + ((texel >> 5) & 0x1F)] |
                                                    mod_lut[64 + ((texel >> 10) & 0x1F)] | (texel & 0x8000) |
                                                    S->mask_or) |
                                             ((uint32_t)(texel & 0x8000) << 2);
                }
            }
            q.lut = (const u16*)mc;
            (win ? (semi ? tex_rows_pre4w_1 : tex_rows_pre4w_0) : (semi ? tex_rows_pre4_1 : tex_rows_pre4_0))(&t, &q);
            PCASE_ADD(32 | (semi ? 2 : 0) | 1);
            return;
        }
#ifdef SOFT_PIE
        if (gouraud && !semi && psyz_tex_rows == 1 && !((uintptr_t)vram & 15) && pie_g_ready()) {
            tex_rows_pie_fns[bpp](&t, &q);
            PCASE_ADD((bpp << 3) | 4 | 1);
            return;
        }
#endif
        tex_rows_fns[bpp][gouraud ? 1 : 0][semi ? 1 : 0][tex_mode ? 1 : 0](&t, &q);
        PCASE_ADD((bpp << 3) | (gouraud ? 4 : 0) | (semi ? 2 : 0) | (gouraud || tex_mode ? 1 : 0));
        return;
    }
    /* the rest out of line, so this function's code is the hot path */
    if (!textured && !semi && !S->mask_check && (!S->mask_or || psyz_tex_rows)) {
        tri_flat_rows(&q, gouraud);
        PSLOT_ADD(PSLOT_FLAT, pl_t0, prof_acc[1]);
        return;
    }
    if (!textured && semi && !S->mask_check && psyz_tex_rows) {
        tri_blend_rows(&q, gouraud, (cur_tpage >> 5) & 3);
        PSLOT_ADD(PSLOT_FLAT_GEN, pl_t0, prof_acc[1]);
        return;
    }
    tri_generic_rows(&t, &q, textured, gouraud, semi, tex_mode);
    PSLOT_ADD(textured ? PSLOT_TEX_GEN : PSLOT_FLAT_GEN, pl_t0, prof_acc[1]);
}

// Gouraud line, Bresenham over the major axis.
SOFT_RASTER_IRAM static void raster_line(const SV* a, const SV* b, int semi) {
    int x0 = a->x + st.ox, y0 = a->y + st.oy;
    int x1 = b->x + st.ox, y1 = b->y + st.oy;
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int steps = (dx > -dy ? dx : -dy);
    if (steps == 0) {
        steps = 1;
    }
    int abr = (cur_tpage >> 5) & 3;
    tex_mark_dirty(x0 < x1 ? x0 : x1, y0 < y1 ? y0 : y1, x0 > x1 ? x0 : x1, y0 > y1 ? y0 : y1);
    for (int i = 0;; i++) {
        if (x0 >= st.x0 && x0 <= st.x1 && y0 >= st.y0 && y0 <= st.y1) {
            int r = a->r + (b->r - a->r) * i / steps;
            int g = a->g + (b->g - a->g) * i / steps;
            int bl = a->b + (b->b - a->b) * i / steps;
            put_flat(&vram[y0 * VRAM_W + x0], r, g, bl, semi, abr);
        }
        if (x0 == x1 && y0 == y1) {
            break;
        }
        int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

// ---- VRAM block operations -------------------------------------------------

// A corrupt packet must degrade to a bounded no-op, not a multi-second (or
// unbounded) VRAM stomp - clamp every block op to physical VRAM limits.
static inline int vram_clamp_w(const PS1_RECT* rect, const char* op) {
    int w = rect->w;
    if (w < 0 || w > VRAM_W) {
        WARNF("%s rect suspicious: %d,%d %dx%d", op, rect->x, rect->y,
              rect->w, rect->h);
        w = w < 0 ? 0 : VRAM_W;
    }
    return w;
}
static inline int vram_clamp_h(const PS1_RECT* rect) {
    int h = rect->h;
    return h < 0 ? 0 : (h > VRAM_H ? VRAM_H : h);
}

// A rect over VRAM's right side goes on in the row below; the last row has none.
static inline int vram_row_w(const PS1_RECT* rect, int y) {
    const int last = ((rect->y + y) & (VRAM_H - 1)) == VRAM_H - 1;
    return last && rect->x + rect->w > VRAM_W ? VRAM_W - rect->x : rect->w;
}

static void soft_clear_image(const PS1_RECT* rect, u8 r, u8 g, u8 b) {
    GEN_BUMP(mclut_gen); /* modulated palettes may be stale */
    clut_cache_flush();
    u16 c = (u16)((r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10));
    int w = vram_clamp_w(rect, "clear"), h = vram_clamp_h(rect);
    tex_mark_dirty(rect->x, rect->y, rect->x + w - 1, rect->y + h - 1);
    if (psyz_fill_hook && w > 0 && h > 0 && rect->x >= 0 && rect->x + w <= VRAM_W) {
        /* the platform's block fill, for this worker's rows: the rect's rows
         * run from y to the bottom of VRAM, then wrap to the top */
        const int y0 = rect->y & (VRAM_H - 1);
        const int n0 = h < VRAM_H - y0 ? h : VRAM_H - y0;
        const int runs[2][2] = {{y0, y0 + n0 - 1}, {0, h - n0 - 1}};
        int left = 0; /* rows the hook declined */
        for (int k = 0; k < 2; k++) {
            const int ya = runs[k][0] > st.band_y0 ? runs[k][0] : st.band_y0;
            const int yb = runs[k][1] < st.band_y1 ? runs[k][1] : st.band_y1;
            if (ya > yb) {
                continue;
            }
            if (soft_fill_hw(rect->x, ya, w, yb - ya + 1, c)) {
                PSLOT_PX(PSLOT_FILL, w * (yb - ya + 1));
            } else {
                left = 1;
            }
        }
        if (!left) {
            return;
        }
    }
    for (int y = 0; y < h; y++) {
        int yy = (rect->y + y) & (VRAM_H - 1);
        if (yy < st.band_y0 || yy > st.band_y1) {
            continue; /* the other worker's rows */
        }
        PSLOT_PX(PSLOT_FILL, w);
        u16* row = vram + yy * VRAM_W;
        if (rect->x + w <= VRAM_W) {
            /* no wrap (the usual frame clear): words, not masked halfwords */
            u16* p = row + rect->x;
            int n = w;
            if (((uintptr_t)p & 2) && n) {
                *p++ = c;
                n--;
            }
            u32* q = (u32*)p;
            const u32 cc = (u32)c | ((u32)c << 16);
            for (; n >= 8; n -= 8, q += 4) {
                q[0] = cc; q[1] = cc; q[2] = cc; q[3] = cc;
            }
            for (; n >= 2; n -= 2) *q++ = cc;
            if (n) *(u16*)q = c;
            continue;
        }
        for (int x = 0; x < w; x++) {
            row[(rect->x + x) & (VRAM_W - 1)] = c;
        }
    }
}

static void soft_load_image(const PS1_RECT* rect, const u16* src) {
    GEN_BUMP(mclut_gen); /* modulated palettes may be stale */
    if (!src) {
        // The PSX's DMA read open bus at address 0 and uploaded garbage
        // without complaint -- MGS's menu does exactly this on purpose
        // (menu_restore_nouse runs before menu_init_nouse fills the panel
        // in). A host dereference of NULL is fatal, so skip the upload; the
        // panel is overwritten with real pixels moments later either way.
        WARNF("load image from NULL (%d,%d %dx%d) skipped", rect->x, rect->y,
              rect->w, rect->h);
        return;
    }
    clut_cache_flush();
    int w = vram_clamp_w(rect, "load"), h = vram_clamp_h(rect);
    tex_mark_dirty(rect->x, rect->y, rect->x + w - 1, rect->y + h - 1);
    for (int y = 0; y < h; y++) {
        u16* dst = vram + ((rect->y + y) & (VRAM_H - 1)) * VRAM_W + rect->x;
        memcpy(dst, src, (size_t)vram_row_w(rect, y) * 2);
        src += rect->w;
    }
}

static void soft_store_image(const PS1_RECT* rect, u16* dst) {
    int w = vram_clamp_w(rect, "store"), h = vram_clamp_h(rect);
    (void)w;
    { static int store_log = 8; if (store_log > 0) { store_log--;
    WARNF("store %d,%d %dx%d -> %p", rect->x, rect->y, rect->w, rect->h,
          (void*)dst); } }
    for (int y = 0; y < h; y++) {
        const u16* src =
            vram + ((rect->y + y) & (VRAM_H - 1)) * VRAM_W + rect->x;
        memcpy(dst, src, (size_t)vram_row_w(rect, y) * 2);
        dst += rect->w;
    }
}

static void soft_move_image(const PS1_RECT* rect, int dx, int dy) {
    GEN_BUMP(mclut_gen); /* modulated palettes may be stale */
    clut_cache_flush();
    int w = vram_clamp_w(rect, "move"), h = vram_clamp_h(rect);
    // clip so both source and destination stay inside VRAM
    int maxx = rect->x > dx ? rect->x : dx;
    int maxy = rect->y > dy ? rect->y : dy;
    if (w > VRAM_W - maxx) w = VRAM_W - maxx;
    if (h > VRAM_H - maxy) h = VRAM_H - maxy;
    if (w <= 0 || h <= 0 || rect->x < 0 || rect->y < 0 || dx < 0 || dy < 0) {
        return;
    }
    tex_mark_dirty(dx, dy, dx + w - 1, dy + h - 1);
    // memmove per row, walking in the safe direction for overlap
    if (dy <= rect->y) {
        for (int y = 0; y < h; y++) {
            memmove(vram + (dy + y) * VRAM_W + dx,
                    vram + (rect->y + y) * VRAM_W + rect->x, (size_t)w * 2);
        }
    } else {
        for (int y = h - 1; y >= 0; y--) {
            memmove(vram + (dy + y) * VRAM_W + dx,
                    vram + (rect->y + y) * VRAM_W + rect->x, (size_t)w * 2);
        }
    }
}



// ---- packet parsing into core calls ---------------------------------------
// Mirrors sdl3_gl.c's Draw_PushPrim contract exactly: same s11 decoding, same
// word accounting, same quad split (0,1,2)+(1,3,2).

typedef struct { int x, y; } SoftPos;
static SoftPos display_area_px = {0, 0};
static SoftPos display_size_px = {256, 240};
static int display_enabled = 1;

#ifdef ESP_PLATFORM
/* A primitive that samples the frame buffer must see every earlier
 * primitive drawn by BOTH workers: the two rendezvous before it. Decided
 * from the packet's texpage, identically on both workers, before any
 * per-band clipping can make them diverge. */
void Psyz_GpuBarrier(void);
static inline void Psyz_GpuFeedbackCheck(u16 tpage) {
    if (((tpage >> 7) & 3) >= 2 && ((tpage >> 4) & 1) == 0 && (tpage & 0xF) < 10) {
        Psyz_GpuBarrier();
    }
}
#endif
int Draw_PushPrim(u_long* packets, int max_len) {
    int len = max_len;
    int code = (int)(*packets >> 24) & 0xFF;
    bool isPoly = !(code & 0x40);
    bool isLine = (code & 0x40) && !(code & 0x20);
    bool isTile = (code & 0x40) && (code & 0x20);
    bool isTextured = (code & TEXTURED) != 0;
    bool isGouraud = (code & GOURAUD) != 0;
    bool isShadeTex = !((code & 1) && isTextured && !isLine);
    bool isSemi = (code & SEMITRANSP) != 0;
    u16 tpage = 0, clut = 0;
    SV v[4];

    int r0 = 0x80, g0 = 0x80, b0 = 0x80;
    if (isShadeTex) {
        r0 = (u8)(*packets >> 0);
        g0 = (u8)(*packets >> 8);
        b0 = (u8)(*packets >> 16);
    }
    packets++;
    len--;

    if (isPoly) {
        if (!(code & TRIANGLE)) {
            WARNF("code %02X not supported", code);
            return max_len - len;
        }
        int n = (code & EXTRA_VERTEX) ? 4 : 3;
        for (int i = 0; i < n; i++) {
            if (i == 0 || !isGouraud) {
                v[i].r = r0;
                v[i].g = g0;
                v[i].b = b0;
            }
            if (i > 0 && isGouraud && len > 0) {
                v[i].r = ((u8*)packets)[0];
                v[i].g = ((u8*)packets)[1];
                v[i].b = ((u8*)packets)[2];
                packets++;
                len--;
            }
            if (len <= 0) {
                return max_len - len;
            }
            v[i].x = s11(((short*)packets)[0]);
            v[i].y = s11(((short*)packets)[1]);
            packets++;
            len--;
            if (isTextured && len > 0) {
                v[i].u = ((u8*)packets)[0];
                v[i].v = ((u8*)packets)[1];
                if (i == 0) {
                    clut = ((u16*)packets)[1];
                } else if (i == 1) {
                    tpage = ((u16*)packets)[1];
                }
                packets++;
                len--;
            } else {
                v[i].u = v[i].v = 0;
            }
        }
        if (!isTextured) {
            tpage = cur_tpage;
        }
        if (!isShadeTex) {
            // raw-texture polys: neutral modulation
            for (int i = 0; i < n; i++) {
                v[i].r = v[i].g = v[i].b = 0x80;
            }
        }
        {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            PROF_BEGIN();
            if (isTextured) {
                Psyz_GpuFeedbackCheck(tpage);
            }
#endif
            raster_tri(&v[0], &v[1], &v[2], isTextured, tpage, clut, isSemi,
                       isGouraud);
            if (n == 4) {
                raster_tri(&v[1], &v[2], &v[3], isTextured, tpage, clut, isSemi,
                           isGouraud);
            }
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            PROF_END(isTextured ? 0 : (isSemi ? 1 : 2));
#endif
        }
    } else if (isLine) {
        bool padding = true;
        int nPoints = ((code >> 2) & 3) + 1;
        if (nPoints == 1) {
            padding = false;
            nPoints++;
        }
        SV pts[4];
        int parsed = 0;
        pts[0].r = r0;
        pts[0].g = g0;
        pts[0].b = b0;
        for (int i = 0; len > 0 && i < nPoints; i++) {
            pts[i].x = s11(((short*)packets)[0]);
            pts[i].y = s11(((short*)packets)[1]);
            packets++;
            len--;
            parsed = i + 1;
            if (len > 0 && i + 1 < nPoints && isGouraud) {
                pts[i + 1].r = ((u8*)packets)[0];
                pts[i + 1].g = ((u8*)packets)[1];
                pts[i + 1].b = ((u8*)packets)[2];
                packets++;
                len--;
            }
        }
        if (!isGouraud) {
            for (int i = 1; i < parsed; i++) {
                pts[i].r = pts[0].r;
                pts[i].g = pts[0].g;
                pts[i].b = pts[0].b;
            }
        }
        {
            PSLOT_T0(pln_t0);
            for (int i = 0; i + 1 < parsed; i++) {
                raster_line(&pts[i], &pts[i + 1], isSemi);
            }
            PSLOT_ADD(PSLOT_LINE, pln_t0, 0);
        }
        if (padding && len > 0) {
            packets++;
            len--;
        }
    } else if (isTile) {
        int w = 0, h = 0;
        v[0].r = r0;
        v[0].g = g0;
        v[0].b = b0;
        v[0].x = s11(((short*)packets)[0]);
        v[0].y = s11(((short*)packets)[1]);
        packets++;
        len--;
        if (isTextured) {
            v[0].u = ((u8*)packets)[0];
            v[0].v = ((u8*)packets)[1];
            clut = ((u16*)packets)[1];
            tpage = cur_tpage;
            packets++;
            len--;
        }
        switch (code & ~3) {
        case 0x60: // TILE
        case 0x64: // SPRT
            w = ((s16*)packets)[0];
            h = ((s16*)packets)[1];
            packets++;
            len--;
            break;
        case 0x68:
        case 0x6C:
            w = h = 1;
            break;
        case 0x70:
        case 0x74:
            w = h = 8;
            break;
        case 0x78:
        case 0x7C:
            w = h = 16;
            break;
        default:
            break;
        }
        {
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            PROF_BEGIN();
#endif
            PSLOT_T0(prc_t0);
            if (isTextured) {
#ifdef ESP_PLATFORM
                Psyz_GpuFeedbackCheck(tpage);
#endif
                raster_sprite(&v[0], w, h, tpage, clut, isSemi);
                PSLOT_ADD(PSLOT_SPRITE, prc_t0, 0);
            } else {
                raster_tile(&v[0], w, h, isSemi, (cur_tpage >> 5) & 3);
                PSLOT_ADD(PSLOT_TILE, prc_t0, 0);
            }
#if defined(ESP_PLATFORM) && !defined(SOFT_RASTER_NO_STATS)
            PROF_END(isTextured ? 3 : 4);
#endif
        }
    }
    return max_len - len;
}

// ---- Draw_* state ----------------------------------------------------------

static inline void soft_clip_update(void) {
    st.y0 = st.area_y0 > st.band_y0 ? st.area_y0 : st.band_y0;
    st.y1 = st.area_y1 < st.band_y1 ? st.area_y1 : st.band_y1;
}
void Draw_SetAreaStart(int x, int y) {
    st.x0 = x;
    st.area_y0 = y;
    soft_clip_update();
}
void Draw_SetAreaEnd(int x, int y) {
    st.x1 = x;
    st.area_y1 = y;
    soft_clip_update();
}
/* the rows this core's worker owns for the command stream it is executing */
void Draw_SetBand(int y0, int y1) {
    st.band_y0 = y0;
    st.band_y1 = y1;
    soft_clip_update();
}
void Draw_SetOffset(int x, int y) {
    x = x % VRAM_W;
    y = y % VRAM_H;
    if (x < 0) {
        x += VRAM_W;
    }
    if (y < 0) {
        y += VRAM_H;
    }
    st.ox = x;
    st.oy = y;
}

void Draw_ClearImage(PS1_RECT* rect, u_char r, u_char g, u_char b) {
    if (rect->w == 0 || rect->h == 0) {
        return;
    }
    PSLOT_T0(pim_t0);
    soft_clear_image(rect, r, g, b);
    PSLOT_ADD(PSLOT_FILL, pim_t0, 0);
}
void Draw_LoadImage(PS1_RECT* rect, u_long* p) {
    if (rect->w == 0 || rect->h == 0) {
        return;
    }
    PSLOT_T0(pim_t0);
    soft_load_image(rect, (const u16*)p);
    PSLOT_ADD(PSLOT_LOAD, pim_t0, rect->w * rect->h);
}
void Draw_StoreImage(PS1_RECT* rect, u_long* p) {
    if (rect->w == 0 || rect->h == 0) {
        return;
    }
    PSLOT_T0(pim_t0);
    soft_store_image(rect, (u16*)p);
    PSLOT_ADD(PSLOT_STORE, pim_t0, rect->w * rect->h);
}
void Draw_MoveImage(PS1_RECT* rect, unsigned int x, unsigned int y) {
    if (rect->w == 0 || rect->h == 0) {
        return;
    }
    PSLOT_T0(pim_t0);
    soft_move_image(rect, (int)x, (int)y);
    PSLOT_ADD(PSLOT_MOVE, pim_t0, rect->w * rect->h);
}

void Draw_DisplayEnable(unsigned int on) { display_enabled = (int)on; }
void Draw_DisplayArea(unsigned int x, unsigned int y) {
    display_area_px.x = (int)x;
    display_area_px.y = (int)y;
}
void Draw_DisplayHorizontalRange(unsigned int s, unsigned int e) {
    (void)s;
    (void)e;
}
void Draw_DisplayVerticalRange(unsigned int s, unsigned int e) {
    (void)s;
    (void)e;
}
void Draw_SetDisplayMode(DisplayMode* mode) {
    static const int hres[4] = {256, 320, 512, 640};
    display_size_px.x = mode->horizontal_resolution_368
                            ? 368
                            : hres[mode->horizontal_resolution];
    display_size_px.y = mode->vertical_resolution ? 480 : 240;
}
void Draw_PutDispEnv(DISPENV* disp) {
    display_area_px.x = disp->disp.x;
    display_area_px.y = disp->disp.y;
    if (disp->disp.w > 0) {
        display_size_px.x = disp->disp.w;
    }
    if (disp->disp.h > 0) {
        display_size_px.y = disp->disp.h;
    }
}

void Draw_ResetBuffer(void) {}
void Draw_FlushBuffer(void) {}
int Draw_ExequeSync() { return 0; }


#if defined(ESP_PLATFORM) && defined(SOFT_RASTER_PROF_SPANS)
/* The drawing loops' profile since the last report or reset, from both cores'
 * counters. They only grow (modulo 2^32): Draw_ProfCollect, called often
 * enough that none wraps twice in between, folds them into 64-bit totals.
 * One thread calls these. */
#define PROF_NF (4 * 64 + 3 * 16 + 16 + 64 + 3 * 16 + 3 * 64)
static unsigned prof_last[2][PROF_NF], prof_cur[PROF_NF];
static unsigned long long prof_tot[PROF_NF], prof_core_cy[2];
void Draw_ProfCollect(void) {
    for (int c = 0; c < 2; c++) {
        const PsyzProf* p = &psyz_prof_c[c];
        memcpy(prof_cur, p->case_cy, sizeof p->case_cy);
        memcpy(prof_cur + 64, p->case_px, sizeof p->case_px);
        memcpy(prof_cur + 128, p->case_rows, sizeof p->case_rows);
        memcpy(prof_cur + 192, p->case_n, sizeof p->case_n);
        memcpy(prof_cur + 256, p->slot_cy, sizeof p->slot_cy);
        memcpy(prof_cur + 272, p->slot_px, sizeof p->slot_px);
        memcpy(prof_cur + 288, p->slot_n, sizeof p->slot_n);
        memcpy(prof_cur + 304, p->slot_in, sizeof p->slot_in);
        memcpy(prof_cur + 320, p->case_in, sizeof p->case_in);
        memcpy(prof_cur + 384, p->slot_im, sizeof p->slot_im);
        memcpy(prof_cur + 400, p->slot_dm, sizeof p->slot_dm);
        memcpy(prof_cur + 416, p->slot_i2, sizeof p->slot_i2);
        memcpy(prof_cur + 432, p->case_im, sizeof p->case_im);
        memcpy(prof_cur + 496, p->case_dm, sizeof p->case_dm);
        memcpy(prof_cur + 560, p->case_i2, sizeof p->case_i2);
        for (int i = 0; i < PROF_NF; i++) {
            const unsigned d = prof_cur[i] - prof_last[c][i];
            prof_last[c][i] = prof_cur[i];
            prof_tot[i] += d;
            if (i < 64 || (i >= 256 && i < 256 + PSLOT_N)) prof_core_cy[c] += d;
        }
    }
}
void Draw_ProfReset(void) {
    prof_miss_on();
    Draw_ProfCollect();
    memset(prof_tot, 0, sizeof prof_tot);
    prof_core_cy[0] = prof_core_cy[1] = 0;
}
void Draw_ProfReport(const char* tag, unsigned cy_per_ms) {
    static const char* const slot_name[PSLOT_ALL] = {"tri setup", "sprite", "tile", "flat tri", "flat tri*",
                                                     "tex tri*", "line", "fill", "upload", "move", "readback",
                                                     "  setup: area/clip", "  setup: tex_from", "  setup: edges",
                                                     "  setup: mod table", "  setup: gradients"};
    Draw_ProfCollect();
#ifdef SOFT_PIE_CHECK
    printf("[rprof] PIE check: %u pixels, %u differ from the scalar formula\n", psyz_pie_px, psyz_pie_bad);
#endif
    const unsigned long long* cy = prof_tot;
    const unsigned long long* px = prof_tot + 64;
    const unsigned long long* rows = prof_tot + 128;
    const unsigned long long* n = prof_tot + 192;
    const unsigned long long* scy = prof_tot + 256;
    const unsigned long long* spx = prof_tot + 272;
    const unsigned long long* sn = prof_tot + 288;
    const unsigned long long* sin = prof_tot + 304;
    const unsigned long long* cin = prof_tot + 320;
    const unsigned long long* sim = prof_tot + 384;
    const unsigned long long* sdm = prof_tot + 400;
    const unsigned long long* si2 = prof_tot + 416;
    const unsigned long long* cim = prof_tot + 432;
    const unsigned long long* cdm = prof_tot + 496;
    const unsigned long long* ci2 = prof_tot + 560;
    const unsigned long long all = prof_core_cy[0] + prof_core_cy[1];
    printf("[rprof] %s: drawing %u ms (core 1 %u, core 0 %u)\n", tag, (unsigned)(all / cy_per_ms),
           (unsigned)(prof_core_cy[1] / cy_per_ms), (unsigned)(prof_core_cy[0] / cy_per_ms));
    for (int k = 0; k < PSLOT_ALL; k++) {
        if (!sn[k]) continue;
        printf("[rprof]   %-28s %6u ms %3u.%u%%  calls %8u  kpx %7u  cy/call %6u  cy/px %4u  ins/call %5u  ipc %u.%02u\n",
               slot_name[k], (unsigned)(scy[k] / cy_per_ms), (unsigned)(all ? scy[k] * 100 / all : 0),
               (unsigned)(all ? scy[k] * 1000 / all % 10 : 0), (unsigned)sn[k], (unsigned)(spx[k] / 1000),
               (unsigned)(scy[k] / sn[k]), (unsigned)(spx[k] ? scy[k] / spx[k] : 0), (unsigned)(sin[k] / sn[k]),
               (unsigned)(scy[k] ? sin[k] * 100 / scy[k] / 100 : 0), (unsigned)(scy[k] ? sin[k] * 100 / scy[k] % 100 : 0));
#ifdef SOFT_RASTER_PROF_MISS
        if (sim[k] | sdm[k])
            printf("[rprof]   %-28s misses per call: L1 instr %u.%02u  L1 data %u.%02u  L2 instr %u.%02u\n", slot_name[k],
                   (unsigned)(sim[k] / sn[k]), (unsigned)(sim[k] * 100 / sn[k] % 100), (unsigned)(sdm[k] / sn[k]),
                   (unsigned)(sdm[k] * 100 / sn[k] % 100), (unsigned)(si2[k] / sn[k]), (unsigned)(si2[k] * 100 / sn[k] % 100));
#endif
    }
    for (int k = 0; k < 64; k++) {
        if (!n[k]) continue;
        char name[40];
        const int bpp = (k >> 3) & 3;
        snprintf(name, sizeof name, "tex %2dbpp %s %s %s%s", bpp == 0 ? 4 : bpp == 1 ? 8 : 15,
                 (k & 4) ? "gouraud" : "flat", (k & 2) ? "semi" : "opaque", (k & 1) ? "mod" : "raw",
                 (k & 32) ? " pal" : "");
        printf("[rprof]   %-28s %6u ms %3u.%u%%  tris %9u  kpx %7u  cy/px %4u  px/row %3u  px/tri %4u  rows-cy/tri %5u  ins/px %3u  ipc %u.%02u\n",
               name, (unsigned)(cy[k] / cy_per_ms), (unsigned)(all ? cy[k] * 100 / all : 0),
               (unsigned)(all ? cy[k] * 1000 / all % 10 : 0), (unsigned)n[k], (unsigned)(px[k] / 1000),
               (unsigned)(px[k] ? cy[k] / px[k] : 0), (unsigned)(rows[k] ? px[k] / rows[k] : 0),
               (unsigned)(px[k] / n[k]), (unsigned)(cy[k] / n[k]), (unsigned)(px[k] ? cin[k] / px[k] : 0),
               (unsigned)(cy[k] ? cin[k] * 100 / cy[k] / 100 : 0), (unsigned)(cy[k] ? cin[k] * 100 / cy[k] % 100 : 0));
#ifdef SOFT_RASTER_PROF_MISS
        printf("[rprof]   %-28s misses per triangle: L1 instr %u.%02u  L1 data %u.%02u  L2 instr %u.%02u\n", name,
               (unsigned)(cim[k] / n[k]), (unsigned)(cim[k] * 100 / n[k] % 100), (unsigned)(cdm[k] / n[k]),
               (unsigned)(cdm[k] * 100 / n[k] % 100), (unsigned)(ci2[k] / n[k]), (unsigned)(ci2[k] * 100 / n[k] % 100));
#endif
    }
    memset(prof_tot, 0, sizeof prof_tot);
    prof_core_cy[0] = prof_core_cy[1] = 0;
}
#endif
