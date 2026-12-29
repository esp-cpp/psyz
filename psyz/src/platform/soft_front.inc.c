// PSY-Z software rasterizer - a whole list of primitives, front to back.
//
// Included after soft_raster.inc.c, whose state and pixels these are, by a
// shell that has complete lists before it draws them.
//
// The console draws a list back to front, each primitive over the ones before
// it, and most of what it draws is covered again. With the list at hand it goes
// the other way: from the last primitive to the first, each opaque one only
// where nothing nearer has been drawn, a bit a pixel saying where that is. What
// is hidden costs a look at these bits.
//   A blended primitive needs what is behind it. Going backwards it only gets
// its rows cut to what is not covered yet; when all opaque ones are there, the
// blended ones are drawn in the list's order. A pixel gets the nearest opaque
// primitive and then the blended ones in front of that one, in their order: the
// same as back to front.
//   That needs a list that does not read what it draws, one draw area, and the
// mask bit not tested; if it is set, that is so for all of the list. The shell takes care of the first two
// (rt_gpu.c).
//
// Rows are independent: two cores can draw different rows of a list at the same
// time (Draw_FrontRows), each with an arena of its own; of VRAM and of the bits
// they write only their own rows. All else they share is only read by then, but
// for flags that both can only set (psyz_fb_texture_seen, front_far); with SOFT_CLUT_CACHE
// a core also takes that cache's memory at its first use.
// To save each a look at what is not in its rows, a primitive can come with the
// bands (of FRONT_BAND rows) that it is in.
//
// Coordinates here count from the draw area's corner.

#include <stddef.h>
#include "soft_front.h"

/* a run of pixels: where (row << 10 | column) and how many (<< 18) */
#define RUN(at, n) ((u32)(at) + ((u32)(n) << 18))
#define RUN_AT(r) ((r) & 0x3FFFF)
#define RUN_N(r) ((int)((r) >> 18))

/* A palette with the light of a flat primitive in it, or as it is (0x808080), or
 * as it is with its bits turned (for light from the corners: FRONT_LIT_LIGHT).
 * They stay from list to list; in each the first use looks whether VRAM still
 * has the same one. */
typedef struct {
    u16 pixel[16];
    u16 far1; // pixel[0] once more, at byte 32, 64 and 96: a texel 0 that knows how
              // far the next other one is (front_far_make) looks for its colour there
    u8 zero; // it has an entry that is not drawn
    u8 stp;  // its entries blend: 0 none, 1 all, 2 some
    u32 was[7]; // what was in VRAM ...
    u16 far2;
    u8 r, g, b; // as it is: the most of each colour
    u8 pad;
    u16 none; // what stands for an entry that is not drawn: 0, or if one that is drawn is black, a value no other has
    u32 was7; // ... and the last of it
    u32 clut, light; // light: with bit 24 set (0: nothing here yet)
    u32 list;        // the last list it was looked at in
    u32 pad2[2];
    u16 far3;
#ifdef FRONT_PACKED
    /* for light from the corners: red from bit 0 on, green from 13, blue from 26,
     * the top bit in bit 25; 0: not drawn (front_s3) */
    u32 wide[16];
#endif
} FrontPal;
_Static_assert(offsetof(FrontPal, far1) == 32 && offsetof(FrontPal, far2) == 64 && offsetof(FrontPal, far3) == 96, "FrontPal");
#ifndef FRONT_PALS
#ifdef FRONT_PACKED
#define FRONT_PALS 128
#else
#define FRONT_PALS 256
#endif
#endif
/* what the colours of a palette are like (as in FrontPal) */
typedef struct {
    u8 zero, stp, r, g, b;
    u16 none;
} FrontLook;
/* The same for 256 colours: a few for each core, as there are few textures of
 * 8 bits. They are in no arena, which would have to be larger for them. */
typedef struct {
    u32 pixel[256]; // 0: not drawn; black, if it is drawn, has bit 16; bit 17: it blends
    u32 was[128];
    u32 clut, light, list;
    FrontLook look;
#ifdef FRONT_PACKED
    u32 wide[256]; /* (as FrontPal's) */
#endif
} FrontPal8;
#define FRONT_PALS8 12
static FrontPal8 front_pal8_c[2][FRONT_PALS8];
static u8 front_pal8_next[2];
/* what an arena starts with, and keeps */
typedef struct {
    u32 lists; // counts them (in the arena Draw_FrontBegin gets)
    FrontPal pal[FRONT_PALS];
} FrontKept;

struct Front;
struct FrontTri;
typedef void (*FrontFn)(const struct Front* F, const struct FrontTri* T, const u32* r, const u32* end);

/* What the loops need of a primitive. The planes are functions of a pixel's
 * place in a run and its row, base + at * dx + row * dy (dy: less the
 * 1024 * dx that a row adds to `at`). */
typedef struct FrontTri {
    attr_t u, ux, uy, v, vx, vy;
    attr_t r, rx, ry, g, gx, gy, b, bx, by;
    const u8* page;
    const u16* pal;
    u32 light, state;
    u16 clut, tpage;
    u16 top; // light from the corners: the top bit of what is drawn
    u8 textured, semi;
    u8 solid; // every pixel of its runs will be drawn
    u8 two;   // the light's green is its red: there is no plane for it
    u8 strips; // its loop has a page of 4 bits, in strips (FRONT_TEXEL): v, vx and vy are an eighth
    u16 none; // the palette's, for flat light
    FrontFn fn;
    int n; // blended: so many runs are before this in the arena
} FrontTri;

typedef struct Front {
    u32* left; // the bits: 1 where nothing opaque is yet
    u16* dst;  // the area's corner in VRAM
    int w, y0, y1; // columns; the rows to draw
    int ox, oy;
    u16 mask;      // 0x8000: every pixel drawn gets the top bit (GP0 E6) ...
    u32 masked;    // ... and so palettes have it (FRONT_MASKED)
    u32 number;    // the list's
    FrontKept* kept;
    u32 *top, *end; // the arena: blended primitives, the last one of the list first
    u32* safe;      // up to here there is room for any one's runs
} Front;
static Front front_c[2];
static u32* front_left; /* for both cores */
#ifndef FRONT_FAST
#define FRONT_FAST
#endif

// ---- runs ------------------------------------------------------------------

/* the number of the only bit set */
static inline __attribute__((always_inline)) int front_bit(u32 one) {
#ifdef __riscv_flen
    /* (RV32IMAF has no instruction for it, but a float's exponent) */
    union { float f; u32 u; } x = {(float)one};
    return (int)(x.u >> 23) - 127;
#else
    return __builtin_ctz(one);
#endif
}

/* the runs of a word's bits, from `at` on */
static inline __attribute__((always_inline)) u32* front_bits(u32* rp, u32 bits, u32 at) {
    do {
        const u32 lo = bits & -bits, up = bits + lo; /* (carries through the run) */
        const u32 hi = up & ~bits;
        const int s = front_bit(lo), e = hi ? front_bit(hi & -hi) : 32;
        *rp++ = RUN(at + s, e - s);
        bits &= up;
    } while (bits);
    return rp;
}

/* the two sides of a triangle, 13.19; the short one turns at row ty */
typedef struct {
    int x[2], dx[2]; /* left, right */
    int turn_x, turn_dx;
    int y0, y1, ty; /* rows y0 .. y1 - 1 */
    int s;          /* which side is the short one */
} FrontEdges;
#define FRONT_X(x) (((x) + 1) * (1 << 19) - 512)

/* What a primitive's runs are for. All of its pixels will be drawn: they are
 * taken from the bits. It has holes: none is taken yet, and no run goes over a
 * word's end, as each run's bits are put together then. It is blended: neither. */
enum { WALK_SOLID, WALK_HOLES, WALK_BLEND };

/* a row that goes over more than one word of the bits (from q on) */
static __attribute__((noinline)) u32* front_wide(u32* q, u32 row, u32 l, u32 r, u32* rp, const int kind) {
    u32 words = (r - 1) / 32 - l / 32;
    u32 bits = ~0u << (l & 31), from = row + l;
    u32 at = ~0u; /* all is open from here to where the loop is (~0: nothing is) */
    for (;;) {
        const u32 was = *q, open = bits & was;
        if (open == bits) {
            if (kind == WALK_SOLID) *q = was ^ open;
            if (at == ~0u) at = from;
        } else {
            if (at != ~0u) *rp++ = RUN(at, from - at);
            at = ~0u;
            if (open) {
                if (kind == WALK_SOLID) *q = was ^ open;
                rp = front_bits(rp, open, from & ~31);
            }
        }
        if (!words) break;
        from = (from | 31) + 1;
        if (kind == WALK_HOLES && at != ~0u) {
            *rp++ = RUN(at, from - at);
            at = ~0u;
        }
        q++;
        bits = --words ? ~0u : ~0u >> (-r & 31);
    }
    if (at != ~0u) *rp++ = RUN(at, row + r - at);
    return rp;
}

/* The runs that are left of a triangle's rows. clip: there are columns outside
 * the area. */
static inline __attribute__((always_inline)) u32* front_walk_body(const Front* F, const FrontEdges* e, u32* rp, const int clip,
                                                                  const int kind) {
    int y = e->y0, xl = e->x[0], xr = e->x[1], dl = e->dx[0], dr = e->dx[1];
    int stop = e->ty < e->y1 ? e->ty : e->y1;
    u32* m = F->left + y * FRONT_STRIDE;
    u32 row = (u32)y << 10;
    for (;;) {
        const u32 last = (u32)stop << 10;
        do {
            int l = xl >> 19, r = xr >> 19;
            xl += dl;
            xr += dr;
            if (clip) {
                l = l < 0 ? 0 : l;
                r = r > F->w ? F->w : r;
            }
            const int n = r - l;
            if (n > 0) {
                u32* const q = (u32*)((u8*)m + (l >> 3 & ~3));
                const u32 was = *q;
                if ((l & 31) + n <= 32) {
                    const u32 bits = ~0u >> (-n & 31) << (l & 31);
                    if (!(bits & ~was)) {
                        if (kind == WALK_SOLID) *q = was ^ bits;
                        *rp++ = RUN(row + l, n);
                    } else {
                        const u32 open = bits & was;
                        if (kind == WALK_SOLID) *q = was ^ open;
                        if (open) rp = front_bits(rp, open, row + (l & ~31));
                    }
                } else {
                    const u32 from = ~0u << (l & 31), to = ~0u >> (-r & 31);
                    if (n <= 32 && !(from & ~was) && !(to & ~q[1])) { /* (mostly) */
                        if (kind == WALK_SOLID) {
                            *q = was ^ from;
                            q[1] ^= to;
                        }
                        if (kind == WALK_HOLES) {
                            const int first = 32 - (l & 31);
                            *rp++ = RUN(row + l, first);
                            *rp++ = RUN(row + l + first, n - first);
                        } else {
                            *rp++ = RUN(row + l, n);
                        }
                    } else {
                        rp = front_wide(q, row, (u32)l, (u32)r, rp, kind);
                    }
                }
            }
            m += FRONT_STRIDE;
            row += 1024;
        } while (row < last);
        if (stop >= e->y1) return rp;
        stop = e->y1; /* the corner in the middle */
        if (e->s) xr = e->turn_x, dr = e->turn_dx;
        else xl = e->turn_x, dl = e->turn_dx;
    }
}
static __attribute__((noinline)) u32* front_walk_solid(const Front* F, const FrontEdges* e, u32* rp, const int clip) {
    return front_walk_body(F, e, rp, clip, WALK_SOLID);
}
static __attribute__((noinline)) u32* front_walk_holes(const Front* F, const FrontEdges* e, u32* rp, const int clip) {
    return front_walk_body(F, e, rp, clip, WALK_HOLES);
}
static __attribute__((noinline)) u32* front_walk_blend(const Front* F, const FrontEdges* e, u32* rp, const int clip) {
    return front_walk_body(F, e, rp, clip, WALK_BLEND);
}
/* whether anything is left of a box: rows y0 .. y1 - 1, columns l .. r - 1 */
static inline __attribute__((always_inline)) int front_open(const Front* F, int l, int r, int y0, int y1) {
    const int k0 = l >> 5, k1 = (r - 1) >> 5;
    const u32 first = ~0u << (l & 31), rest = ~0u >> (-r & 31);
    const u32* m = F->left + y0 * FRONT_STRIDE + k0;
    const u32* const e = m + (y1 - y0) * FRONT_STRIDE;
    if (k0 == k1) {
        const u32 bits = first & rest;
        do {
            if (*m & bits) return 1;
        } while ((m += FRONT_STRIDE) < e);
        return 0;
    }
    do {
        if ((m[0] & first) | (m[k1 - k0] & rest)) return 1;
        for (int k = 1; k < k1 - k0; k++)
            if (m[k]) return 1;
    } while ((m += FRONT_STRIDE) < e);
    return 0;
}

// ---- textures --------------------------------------------------------------
//
// The 4-bit texture pages in use, a byte a texel (its number * 2: where the
// colour is in a palette). A pixel is some five instructions shorter than from
// VRAM. A page is eight strips of 32 texels' width, one after the other, so that
// a line of the ESP32-P4's L2 cache (128 bytes) has 4 rows of 32: a polygon's
// piece of a texture, up to 32x32 texels, is less than half of the lines it would
// be in rows of 256 (a larger one some 60 %),
// and PSRAM is what drawing waits for. The shell has the pages made as it
// collects a list (Draw_FrontPage), so that drawing only reads them, and says
// what else writes to VRAM (Draw_FrontWritten).

#ifdef FRONT_PACKED
#define FRONT_NO_FAR 1 /* (the copies have no distances over holes) */
#else
#define FRONT_NO_FAR 0
#endif
static u8* front_at[32]; /* the memory for pages, by slot */
static int front_slots;
static const u8* front_page[32]; /* by texture page: where it is, or NULL */
static u8 front_valid[32];       /* its 8 blocks of 32 rows that are what VRAM has */
static u8 front_slot[32];        /* by slot: whose page is there (+ 1) */
static u8 front_home[32];        /* by texture page: its slot */
static u32 front_used[32];       /* ... and the last list that wanted it */
/* Most of what a texture with holes covers is holes. A texel 0 has two bits
 * more in its byte (5 and 6): 1, 2 or 3 if there are only texels 0 around it as
 * far as 1, 3 or 7 texels, so that a row can jump over them. */
enum { FAR_NO, FAR_ASKED, FAR_MADE };
static u8 front_far[32];         /* by texture page: whether its texels have them */
static u32 front_calm[32];       /* not before then: it was just written to */

static void front_forget_pal8(void);
/* memory for the pages, and nothing in them (NULL, 0: none any more) */
void Draw_FrontTexels(void* memory, int pages) {
    front_slots = 0;
    memset(front_page, 0, sizeof front_page);
    memset(front_valid, 0, sizeof front_valid);
    memset(front_slot, 0, sizeof front_slot);
    memset(front_far, 0, sizeof front_far);
    front_forget_pal8();
    Draw_FrontMoreTexels(memory, pages);
}
/* ... and more of it, elsewhere */
void Draw_FrontMoreTexels(void* memory, int pages) {
    for (int i = 0; i < pages && front_slots < 32; i++) front_at[front_slots++] = (u8*)memory + i * FRONT_PAGE;
}
/* whether a palette of so many colours has something in there (one that goes
 * over VRAM's right side goes on at the left, a row below) */
static inline int front_over(unsigned clut, int colours, int x, int y, int w, int h) {
    const int px = (int)(clut & 0x3F) * 16, py = (int)(clut >> 6 & 0x1FF);
    if ((unsigned)(py - y) < (unsigned)h && px < x + w && px + colours > x) return 1;
    return px + colours > VRAM_W && (unsigned)(py + 1 - y) < (unsigned)h && x < px + colours - VRAM_W;
}
/* (a restored state can have the number of a list that is still to come) */
static void front_forget_pal8(void) {
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < FRONT_PALS8; i++) front_pal8_c[c][i].list = 0;
}
/* the palettes soft_raster.inc.c keeps */
static void front_forget_palettes(void) {
    GEN_BUMP(mclut_gen);
    clut_cache_flush();
}
/* all of VRAM may have changed */
void Draw_FrontForget(void) {
    memset(front_valid, 0, sizeof front_valid);
    front_forget_pal8();
    front_forget_palettes();
}
/* Something was drawn or written there: soft_raster.inc.c keeps palettes, and
 * does not see by itself that one was drawn over. To be called after it: a
 * primitive over its own palette has kept that by then. */
void Draw_PalettesWritten(int x, int y, int w, int h) {
    const unsigned gen = GEN_LOAD(mclut_gen);
    int kept = 0;
    for (int c = 0; c < 2; c++) {
        if (mclut_key_c[c][0] == gen) kept |= front_over(mclut_key_c[c][1], 16, x, y, w, h);
#ifdef SOFT_CLUT_CACHE
        for (int i = 0; i < 8; i++)
            if (clut_cache_key_c[c][i]) kept |= front_over(clut_cache_key_c[c][i] & 0xFFFF, clut_cache_key_c[c][i] >> 16, x, y, w, h);
#endif
    }
    if (kept) front_forget_palettes();
}
/* ... and what is made of VRAM's textures follows it, too */
void Draw_FrontWritten(int x, int y, int w, int h) {
    if (w <= 0 || h <= 0) return;
    Draw_PalettesWritten(x, y, w, h);
    if (x + w > VRAM_W || y + h > VRAM_H) { /* (it goes on at the other side) */
        tex_mark_dirty(0, 0, VRAM_W - 1, VRAM_H - 1);
        Draw_FrontForget();
        return;
    }
    tex_mark_dirty(x, y, x + w - 1, y + h - 1); /* (soft_raster.inc.c's copies, with SOFT_MIP_TEX or SOFT_TILED_TEX) */
    const u32 blocks = (2u << ((y + h - 1) >> 5)) - (1u << (y >> 5)); /* (16 of them down VRAM) */
    for (int c = x >> 6; c <= (x + w - 1) >> 6; c++) {
        front_valid[c] &= (u8)~blocks;
        front_valid[c + 16] &= (u8)~(blocks >> 8);
    }
}
#define FRONT_STRIP 32 /* texels */
#ifdef FRONT_PACKED
static __attribute__((noinline)) void front_unpack(int page, int block, u8* to) {
    const u32* from = (const u32*)(vram + ((page >> 4) * 256 + block * 32) * VRAM_W + (page & 15) * 64);
    to += block * 32 * 8;
    for (int y = 0; y < 32; y++, from += VRAM_W / 2, to += 8)
        for (int k = 0; k < 16; k++) {
            u32* const q = (u32*)(to + k * 2048);
            q[0] = from[2 * k];
            q[1] = from[2 * k + 1];
        }
}
#else
static __attribute__((noinline)) void front_unpack(int page, int block, u8* to) {
    const u32* from = (const u32*)(vram + ((page >> 4) * 256 + block * 32) * VRAM_W + (page & 15) * 64);
    to += block * 32 * FRONT_STRIP;
    for (int y = 0; y < 32; y++, from += VRAM_W / 2, to += FRONT_STRIP) {
        for (int k = 0; k < 32; k++) {
            const u32 t = from[k];
            u32 a = t & 0xFFFF, b = t >> 16;
            a = (a | a << 8) & 0xFF00FF;
            b = (b | b << 8) & 0xFF00FF;
            u32* const q = (u32*)(to + (k >> 2) * 256 * FRONT_STRIP) + (k & 3) * 2;
            q[0] = ((a | a << 4) & 0xF0F0F0F) << 1;
            q[1] = ((b | b << 4) & 0xF0F0F0F) << 1;
        }
    }
}
#endif
/* the texels' distances in a page. A square of 2 * r + 1 texels is empty around
 * another one that is d away in each direction and here: then one of
 * 2 * (r + d) + 1 is (d at most 2 * r + 1). The page goes on at its other side. */
static __attribute__((noinline)) void front_far_make(u8* page) {
    static u32 bits[2][256][8]; /* one a texel */
    u32(*from)[8] = bits[0], (*to)[8] = bits[1];
    u32* t = (u32*)page;
    for (int x = 0; x < 8; x++) /* (a strip) */
        for (int y = 0; y < 256; y++) {
            u32 m = 0;
            for (int k = 0; k < 32; k += 4) {
                const u32 none = (0x20202020 - *t++) & 0x20202020; /* (a byte is at most 30) */
                if (none) m |= (none * 0x00204081 >> 26 & 15) << k;
            }
            from[y][x] = m;
        }
    for (int d = 1; d <= 4; d *= 2) { /* 1, 3 and 7 far */
        for (int y = 0; y < 256; y++) {
            u32* const row = from[y];
            u32 before = row[7];
            const u32 first = row[0];
            for (int k = 0; k < 8; k++) {
                const u32 a = row[k], after = k < 7 ? row[k + 1] : first;
                row[k] = a & (a << d | before >> (32 - d)) & (a >> d | after << (32 - d));
                before = a;
            }
        }
        u32 any = 0;
        t = (u32*)page;
        for (int k = 0; k < 8; k++)
            for (int y = 0; y < 256; y++, t += 8) {
                const u32 m = to[y][k] = from[y][k] & from[(y - d) & 255][k] & from[(y + d) & 255][k];
                any |= m;
                for (int i = 0; m >> i; i += 4) {
                    t[i / 4] += ((m >> i & 15) * 0x00204081 & 0x01010101) << 5;
                    if (i == 28) break;
                }
            }
        if (!any) return; /* (nor any further) */
        u32(*const q)[8] = from;
        from = to;
        to = q;
    }
}
/* A primitive of list number `list` has this texture page. 0: all pages are
 * this list's already: draw what there is of it first. `frame` counts what the
 * game sends for a picture, which can be many lists: distances take a while to
 * make (a few hundred thousand instructions), and are for one page a frame. */
unsigned psyz_front_unpacks, psyz_front_evicts; /* blocks of pages copied; pages that made room */
int Draw_FrontPage(int tpage, u32 list, u32 frame) {
    const int page = tpage & 31;
    if (tpage >> 7 & 3) return 1; /* (read from VRAM) */
    if (!front_page[page]) {
        int s = 0;
        for (int i = 1; i < front_slots; i++)
            if (!front_slot[s] ? 0 : !front_slot[i] || (s32)(front_used[i] - front_used[s]) < 0) s = i;
        if (front_slot[s]) {
            if (front_used[s] == list) return 0;
            front_page[front_slot[s] - 1] = NULL;
            psyz_front_evicts++;
        }
        front_slot[s] = (u8)(page + 1);
        front_page[page] = front_at[s];
        front_home[page] = (u8)s;
        front_valid[page] = 0;
    }
    u8* const to = front_at[front_home[page]];
    front_used[front_home[page]] = list;
    if (front_valid[page] == 0xFF) {
        static u32 made; /* the last frame one was for */
        if (!FRONT_NO_FAR && front_far[page] == FAR_ASKED && (s32)(frame - front_calm[page]) >= 0 && frame != made) {
            front_far_make(to);
            front_far[page] = FAR_MADE;
            made = frame;
        }
        return 1;
    }
    if (front_far[page] == FAR_MADE) /* the distances reach over what is new */
        for (u32 *t = (u32*)to, *e = t + FRONT_PAGE / 4; t < e; t++) *t &= 0x1E1E1E1E;
    front_far[page] = FAR_NO;
    front_calm[page] = front_valid[page] ? frame + 16 : frame; /* (a part of it is new: it may be so again soon) */
    for (int b = 0; b < 8; b++)
        if (!(front_valid[page] >> b & 1)) psyz_front_unpacks++, front_unpack(page, b, to);
    front_valid[page] = 0xFF;
    return 1;
}

// ---- pixels ----------------------------------------------------------------
//
// The loops for what lists are made of: 4-bit textures with flat light (in the
// palette already) or with light from the corners, and of 8-bit ones what Metal
// Gear Solid has. The rest goes a pixel at a time (front_slow). The ESP32-P4's
// vector unit, which soft_raster.inc.c lights long rows with, does not pay here:
// given the runs from 8, 12, 16 or 24 pixels on, MGS's scenes were between 1 %
// quicker and 8 % slower.

/* No instruction: the compiler shall not know what x is from here on. At the end
 * of a loop, that is how often it runs: it would work out what is left after it
 * by multiplying, to save an addition a round, and most loops here have few. */
#define FRONT_HIDE(x) __asm__("" : "+r"(x))
/* Where a texel is in a page of strips: its u's upper 3 bits, v, u's lower 5.
 * The loops have u with these two parts in their places (from bit 16 on) and a
 * gap for v between them, and v >> 3 (front_put sees to it), where its 8 bits
 * fit in the gap. A step has ones in the gap, so that a carry gets across, and
 * they are taken out again: no more instructions a pixel than rows would take.
 * With `eight`, for a texture of 8 bits, u and v are as they are: its bytes are
 * in VRAM. */
#ifdef FRONT_PACKED
/* For a board with little memory: a page's copy is as large as in VRAM, 4 bits a
 * texel, in strips of 16 texels (8 bytes), and u and v are as they are. No
 * distances over holes then. */
#define FRONT_GAP 0u
#define FRONT_WINDOW_V 27
static inline __attribute__((always_inline)) attr_t front_u(attr_t u) { return u; }
/* (the texel is its colour's number) */
static inline __attribute__((always_inline)) u32 front_nibble(u32 byte, u32 ui) {
    const u32 high = byte >> 4, low = byte & 15;
    return ui >> 24 & 1 ? high : low;
}
#define FRONT_TEXEL(ui, vi) (eight ? page[((vi) >> 24 << 11) + ((ui) >> 24)] : \
    front_nibble(page[FRONT_BYTE(ui, vi)], ui))
/* where a texel's byte is: strip, row, column */
#define FRONT_BYTE(ui, vi) (((ui) >> 28 << 11) + ((vi) >> 24 << 3) + ((ui) >> 25 & 7))
#else
#define FRONT_GAP 0x1FE00000u
#define FRONT_WINDOW_V 24
static inline __attribute__((always_inline)) attr_t front_u(attr_t u) { return (u & 0xE0000000) | u << 3 >> 11; }
#define FRONT_TEXEL(ui, vi) page[eight ? ((vi) >> 24 << 11) + ((ui) >> 24) : ((ui) + ((vi) & FRONT_GAP)) >> 16]
#endif
#define FRONT_STEPS                                                            \
    const attr_t ux = eight ? T->ux : front_u(T->ux) | FRONT_GAP, vx = T->vx;
#define FRONT_STEP                                                             \
    ui = eight ? ui + ux : (ui + ux) & ~FRONT_GAP;                             \
    vi += vx;
/* over a hole (front_jump's) */
#define FRONT_SKIP(j)                                                          \
    ui = eight ? ui + ux : (ui + (j)->u) & ~FRONT_GAP;                         \
    vi += eight ? vx : (j)->v;
/* a texel's colour in a palette (of 256: by its number) */
#ifdef FRONT_PACKED
#define FRONT_COLOUR(pal, texel) (eight ? ((const u32*)(pal))[texel] : (pal)[texel])
#else
#define FRONT_COLOUR(pal, texel) (eight ? ((const u32*)(pal))[texel] : *(const u16*)((const u8*)(pal) + (texel)))
#endif

#define FRONT_RUN                                                              \
    const u32 run = *r++, at = RUN_AT(run), y = at >> 10;                      \
    int n = RUN_N(run);                                                        \
    u16* d = dst + at;                                                         \
    attr_t ui = T->u + at * (eight ? ux : T->ux) + y * T->uy, vi = T->v + at * vx + y * T->vy; \
    if (!eight) ui = front_u(ui);
#define FRONT_RUN_RGB                                                          \
    attr_t ri = T->r + at * rx + y * T->ry, gi = T->g + at * gx + y * T->gy,   \
           bi = T->b + at * bx + y * T->by;
/* ... with `two`, for a light whose red and green are the same everywhere (most
 * lights are such): the green's plane is not there */
#define FRONT_RUN_LIGHT(at)                                                    \
    attr_t ri = T->r + (at) * rx + y * T->ry, gi = two ? ri : T->g + (at) * gx + y * T->gy, \
           bi = T->b + (at) * bx + y * T->by;
#define FRONT_NEXT                                                             \
    FRONT_STEP                                                                 \
    ri += rx;                                                                  \
    gi = two ? ri : gi + gx;                                                   \
    bi += bx;

/* the bits of a run without holes: drawn */
static inline __attribute__((always_inline)) void front_take(const Front* F, u32 run, u32 holes) {
    const u32 at = RUN_AT(run);
    const u32 bits = (~0u >> (32 - RUN_N(run))) << (at & 31);
    F->left[(at >> 10) * FRONT_STRIDE + ((at & 1023) >> 5)] ^= bits & ~holes;
}

/* flat light, all of the palette is drawn: two pixels a round, their loads
 * apart from what waits for them */
static inline __attribute__((always_inline)) void front_flat_body(const Front* F, const FrontTri* T, const u32* r,
                                                                  const u32* end, const int eight) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    do {
        FRONT_RUN
        if (n & 1) {
            *d++ = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));
            FRONT_STEP
            if (!--n) continue;
        }
        u16* const de = d + n;
        do {
            const u32 i0 = FRONT_TEXEL(ui, vi);
            FRONT_STEP
            const u32 i1 = FRONT_TEXEL(ui, vi);
            FRONT_STEP
            const u16 p0 = FRONT_COLOUR(pal, i0), p1 = FRONT_COLOUR(pal, i1);
            d[0] = p0;
            d[1] = p1;
        } while ((d += 2) < de);
    } while (r < end);
}
static void front_flat(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_body(F, T, r, end, 0); }
static void front_flat8(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_body(F, T, r, end, 1); }

/* How many pixels of a row can be jumped at a hole, by the texel's byte (its
 * bits 5 and 6): so many that the texture has not moved further than the
 * distance, and the next. */
typedef struct {
    u32 n;       // pixels
    attr_t u, v; // what they add
    u32 pad[5];
} FrontJump;
typedef struct { FrontJump by[4]; } FrontFar;
_Static_assert(sizeof(FrontJump) == 0x20, "FrontJump"); /* (the bits are its place) */
static inline __attribute__((always_inline)) void front_jumps(FrontFar* far, const FrontTri* T) {
    const u32 ux = T->ux, vx = T->vx, v8 = vx << 3;
    const u32 u = (s32)ux < 0 ? 0u - ux : ux, v = (s32)v8 < 0 ? 0u - v8 : v8, most = u > v ? u : v;
    const u32 of8 = most ? (8u << 24) / most : 8u << 24;
    for (int k = 0; k < 4; k++) {
        const u32 n = (of8 * ((1u << k) - 1) >> 3) + 1; /* 0, 1, 3 or 7 texels */
        far->by[k].n = n;
        far->by[k].u = front_u(n * ux) | FRONT_GAP;
        far->by[k].v = n * vx;
    }
}
static inline __attribute__((always_inline)) const FrontJump* front_jump(const FrontFar* far, u32 texel) {
    FRONT_HIDE(texel); /* (or it is worked out for the pixels that are drawn, too) */
    return (const FrontJump*)((const u8*)far->by + (texel & 0x60));
}
/* What a run with holes has drawn, a bit a pixel: a stretch without a hole at a
 * time. (A run does not go over a word of the bits.) */
static inline __attribute__((always_inline)) u32 front_stretch(u32 at, const u16* start, const u16* from, const u16* to) {
    return (~0u >> (32 - (to - from))) << ((at & 31) + (from - start));
}
static inline __attribute__((always_inline)) void front_drew(const Front* F, u32 at, u32 drew) {
    F->left[(at >> 10) * FRONT_STRIDE + ((at & 1023) >> 5)] ^= drew;
}

/* flat light with holes, and with a texture window (win) */
static inline __attribute__((always_inline)) void front_holes_body(const Front* F, const FrontTri* T, const u32* r,
                                                                   const u32* end, const int eight) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    const u32 none = eight ? 0 : T->none;
    FrontFar far;
    if (!eight) front_jumps(&far, T);
    do {
        FRONT_RUN
        const u16 *const start = d, *const de = d + n;
        u32 drew = 0, t = FRONT_TEXEL(ui, vi), p = FRONT_COLOUR(pal, t);
        for (;;) {
            if (p != none) {
                const u16* const from = d;
                do {
                    *d++ = (u16)p;
                    if (d >= de) break;
                    FRONT_STEP
                    t = FRONT_TEXEL(ui, vi);
                    p = FRONT_COLOUR(pal, t);
                } while (p != none);
                drew |= front_stretch(at, start, from, d);
                if (d >= de) break;
            }
            const FrontJump* const j = front_jump(&far, t);
            d += eight ? 1 : j->n;
            if (d >= de) break;
            FRONT_SKIP(j)
            t = FRONT_TEXEL(ui, vi);
            p = FRONT_COLOUR(pal, t);
        }
        if (drew) front_drew(F, at, drew);
    } while (r < end);
}
static void front_flat_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_holes_body(F, T, r, end, 0); }
static void front_flat8_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_holes_body(F, T, r, end, 1); }
static inline __attribute__((always_inline)) void front_window_body(const Front* F, const FrontTri* T, const u32* r,
                                                                    const u32* end, const int zero) {
    const int eight = 0;
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    const u32 none = T->none;
    /* the window on the texel's bits, where the planes have them */
    const u32 e2 = T->state, mu = front_u((e2 & 31) << 27), mv = (e2 >> 5 & 31) << FRONT_WINDOW_V;
    const u32 ou = front_u((e2 >> 10 & 31) << 27) & mu, ov = (e2 >> 15 & 31) << FRONT_WINDOW_V & mv;
    do {
        FRONT_RUN
        const u16* const de = d + n;
        u32 drew = 0, bit = 1u << (at & 31);
        do {
            const u32 un = (ui & ~mu) | ou, vn = (vi & ~mv) | ov;
            const u32 p = FRONT_COLOUR(pal, FRONT_TEXEL(un, vn));
            FRONT_STEP
            if (!zero) {
                *d = (u16)p;
            } else if (p != none) {
                *d = (u16)p;
                drew |= bit;
            }
            bit <<= 1;
        } while (++d < de);
        if (drew) front_drew(F, at, drew);
    } while (r < end);
}
static void front_flat_window(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_window_body(F, T, r, end, 0); }
static void front_flat_window_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_window_body(F, T, r, end, 1); }

/* A texel lit: its three colours times the light's (8 bits), >> 7. The palettes
 * for this have their colours one bit further left (the top bit is at the
 * right end), so that each product's upper half is a colour in its place, with
 * the bits that are cut off below it. clamp: they can be more than 31. */
#define FRONT_LIT_LIGHT 0x2808080u /* what such a palette is kept by */
#define FRONT_MASKED 0x4000000u    /* ... and one with the top bit in all that is drawn */
#define FRONT_BLENDS 0x20000u      /* (FrontPal8) */
#define FRONT_LIT_TOP(t) ((t) << 15 & 0x8000)
static inline __attribute__((always_inline)) u32 front_high(u32 a, u32 b) { return (u32)((uint64_t)a * b >> 32); }
static inline __attribute__((always_inline)) u32 front_lit(u32 t, attr_t ri, attr_t gi, attr_t bi, const int clamp) {
    u32 r = front_high(ri & 0xFF000000, t & 0x3E), g = front_high(gi & 0xFF000000, t & 0x7C0),
        b = front_high(bi & 0xFF000000, t & ~0x7FFu);
    if (clamp) {
        if (r > 0x1F) r = 0x1F;
        if (g > 0x3FF) g = 0x3E0;
        if (b > 0x7FFF) b = 0x7C00;
    }
    return r | (g & 0x3E0) | (b & 0x7C00);
}

/* Two pixels blended, all three colours at a time, in the low 15 bits (the top
 * bits the two have end up in or over the top bit).
 * Half of their sum: what both have, and half of what one of them has. */
static inline __attribute__((always_inline)) u32 front_half(u32 a, u32 b) { return (a & b) + (((a ^ b) & 0x7BDE) >> 1); }
/* The sum, at most 31: twice the half and the odd one. Where the half is 16 or
 * more it is over 31, and that one bit makes the five of a full colour. */
static inline __attribute__((always_inline)) u32 front_sum(u32 a, u32 b) {
    const u32 half = front_half(a, b), over = half & 0x4210;
    return (half ^ over) << 1 | ((a ^ b) & 0x0421) | ((over << 1) - (over >> 4));
}
/* half of each (0), the sum (1), the difference, at least 0 (2): what the
 * first colour lacks to 31, more by the second, at most 31, and back */
static inline __attribute__((always_inline)) u32 front_blend(u32 back, u32 p, const int abr) {
    if (abr == 0) return front_half(back, p) | 0x8000;
    if (abr == 1) return front_sum(back, p) | 0x8000;
    return front_sum(back ^ 0x7FFF, p) ^ 0xFFFF;
}

/* half of each, for two pixels in a word */
static inline __attribute__((always_inline)) u32 front_half2(u32 back, u32 p) {
    return ((back & p) + (((back ^ p) & 0x7BDE7BDE) >> 1)) | 0x80008000;
}

/* ... and front_blend for them */
static inline __attribute__((always_inline)) u32 front_sum2(u32 a, u32 b) {
    const u32 x = a ^ b, half = ((a & b) + ((x & 0x7BDE7BDE) >> 1)) & 0x7FFF7FFF, over = half & 0x42104210;
    return (half ^ over) << 1 | (x & 0x04210421) | ((over << 1) - (over >> 4));
}
static inline __attribute__((always_inline)) u32 front_blend2(u32 back, u32 p, const int abr) {
    if (abr == 0) return front_half2(back, p);
    if (abr == 1) return front_sum2(back, p) | 0x80008000;
    return ~front_sum2(back ^ 0x7FFF7FFF, p) | 0x80008000;
}

static inline __attribute__((always_inline)) void front_flat_blend(const Front* F, const FrontTri* T, const u32* r,
                                                                   const u32* end, const int abr) {
    const int eight = 0;
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    const u32 none = T->none;
    FrontFar far;
    front_jumps(&far, T);
    do {
        FRONT_RUN
        const u16* const de = d + n;
        do {
            const u32 t = FRONT_TEXEL(ui, vi), p = FRONT_COLOUR(pal, t);
            if (p != none) {
                *d = (u16)front_blend(*d, p, abr);
                d++;
                FRONT_STEP
            } else {
                const FrontJump* const j = front_jump(&far, t);
                d += j->n;
                FRONT_SKIP(j)
            }
        } while (d < de);
    } while (r < end);
}
/* the same if all of the palette is drawn: two pixels a round */
static inline __attribute__((always_inline)) void front_flat_pairs(const Front* F, const FrontTri* T, const u32* r,
                                                                   const u32* end, const int abr) {
    const int eight = 0;
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    do {
        FRONT_RUN
        const u16* pairs = d + n - 1; /* from here on there is no pair left */
        if ((uintptr_t)d & 2) {
            *d = (u16)front_blend(*d, FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi)), abr);
            d++;
            FRONT_STEP
        }
        while (d < pairs) {
            FRONT_HIDE(pairs);
            const u32 i0 = FRONT_TEXEL(ui, vi);
            FRONT_STEP
            const u32 i1 = FRONT_TEXEL(ui, vi);
            FRONT_STEP
            const u32 p0 = FRONT_COLOUR(pal, i0), p1 = FRONT_COLOUR(pal, i1);
            *(u32*)d = front_blend2(*(const u32*)d, p0 | p1 << 16, abr);
            d += 2;
        }
        if (d == pairs) *d = (u16)front_blend(*d, FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi)), abr);
    } while (r < end);
}
static void front_flat_half(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_pairs(F, T, r, end, 0); }
static void front_flat_sum(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_pairs(F, T, r, end, 1); }
static void front_flat_diff(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_pairs(F, T, r, end, 2); }
/* 8 bits: some of the colours blend, the others are drawn as they are. Two
 * pixels a round where both blend, as MGS's light cones mostly do. */
static inline __attribute__((always_inline)) void front_flat8_blend(const Front* F, const FrontTri* T, const u32* r,
                                                                    const u32* end, const int abr) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const int eight = 1;
    FRONT_STEPS
#define FRONT_ONE(d, p) if (p) *(d) = (u16)((p) & FRONT_BLENDS ? front_blend(*(d), p, abr) : (p));
#define FRONT_FETCH(p)                                                         \
    const u32 p = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));                \
    FRONT_STEP
    do {
        FRONT_RUN
        const u16* pairs = d + n - 1; /* from here on there is no pair left */
        if ((uintptr_t)d & 2) {
            FRONT_FETCH(p)
            FRONT_ONE(d, p)
            d++;
        }
        while (d < pairs) {
            FRONT_HIDE(pairs);
            FRONT_FETCH(p0)
            FRONT_FETCH(p1)
            if (p0 & p1 & FRONT_BLENDS) {
                *(u32*)d = front_blend2(*(const u32*)d, (p0 & 0xFFFF) | p1 << 16, abr);
            } else {
                FRONT_ONE(d, p0)
                FRONT_ONE(d + 1, p1)
            }
            d += 2;
        }
        if (d == pairs) {
            FRONT_FETCH(p)
            FRONT_ONE(d, p)
        }
    } while (r < end);
#undef FRONT_FETCH
#undef FRONT_ONE
}
static void front_flat8_blend0(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat8_blend(F, T, r, end, 0); }
static void front_flat8_blend1(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat8_blend(F, T, r, end, 1); }
static void front_flat8_blend2(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat8_blend(F, T, r, end, 2); }
static void front_flat_blend0(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_blend(F, T, r, end, 0); }
static void front_flat_blend1(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_blend(F, T, r, end, 1); }
static void front_flat_blend2(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_blend(F, T, r, end, 2); }

/* light from the corners, all of the palette is drawn: over what is there, or
 * blended with it, a pixel a round */
static inline __attribute__((always_inline)) void front_rgb_solid(const Front* F, const FrontTri* T, const u32* r,
                                                                  const u32* end, const int two, const int some, const int clamp, const int eight) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    const u32 top = T->top;
    do {
        FRONT_RUN
        FRONT_RUN_LIGHT(at)
        const u16* const de = d + n;
        do {
            const u32 t = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));
            *d = (u16)(front_lit(t, ri, gi, bi, clamp) | (some ? FRONT_LIT_TOP(t) : top));
            FRONT_NEXT
        } while (++d < de);
    } while (r < end);
}
static inline __attribute__((always_inline)) void front_rgb_pairs(const Front* F, const FrontTri* T, const u32* r,
                                                                  const u32* end, const int two, const int abr, const int clamp) {
    const int eight = 0;
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    do {
        FRONT_RUN
        FRONT_RUN_LIGHT(at)
        const u16* const de = d + n;
        const u16* pairs = de - 1; /* from here on there is no pair left */
        if ((uintptr_t)d & 2) {
            *d = (u16)front_blend(*d, front_lit(FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi)), ri, gi, bi, clamp), abr);
            d++;
            FRONT_NEXT
        }
        while (d < pairs) {
            FRONT_HIDE(pairs);
            const u32 p0 = front_lit(FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi)), ri, gi, bi, clamp);
            FRONT_NEXT
            const u32 p1 = front_lit(FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi)), ri, gi, bi, clamp);
            FRONT_NEXT
            *(u32*)d = front_blend2(*(const u32*)d, p0 | p1 << 16, abr);
            d += 2;
        }
        if (d == pairs) *d = (u16)front_blend(*d, front_lit(FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi)), ri, gi, bi, clamp), abr);
    } while (r < end);
}

/* light from the corners, with holes: over what is there, or blended with it
 * (blend: 1 + the mode). clamp: it makes a colour more than 31 somewhere; some:
 * the palette has the top bit in some of its colours. The light is only worked
 * out where a pixel is drawn. */
static inline __attribute__((always_inline)) void front_rgb_body(const Front* F, const FrontTri* T, const u32* r,
                                                                 const u32* end, const int two, const int blend, const int some, const int clamp,
                                                                 const int eight) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    FRONT_STEPS
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    const u32 top = T->top;
    FrontFar far;
    if (!eight) front_jumps(&far, T);
    do {
        FRONT_RUN
        const u16 *const start = d, *const de = d + n;
        u32 drew = 0, t = FRONT_TEXEL(ui, vi), p = FRONT_COLOUR(pal, t);
        for (;;) {
            if (p) {
                const u16* const from = d;
                FRONT_RUN_LIGHT((u32)(d - dst))
                do {
                    const u32 q = front_lit(p, ri, gi, bi, clamp);
                    *d = (u16)(blend ? front_blend(*d, q, blend - 1) : some ? q | FRONT_LIT_TOP(p) : q | top);
                    if (++d >= de) break;
                    FRONT_NEXT
                    t = FRONT_TEXEL(ui, vi);
                    p = FRONT_COLOUR(pal, t);
                } while (p);
                if (!blend) drew |= front_stretch(at, start, from, d);
                if (d >= de) break;
            }
            const FrontJump* const j = front_jump(&far, t);
            d += eight ? 1 : j->n;
            if (d >= de) break;
            FRONT_SKIP(j)
            t = FRONT_TEXEL(ui, vi);
            p = FRONT_COLOUR(pal, t);
        }
        if (drew) front_drew(F, at, drew);
    } while (r < end);
}
#if defined(FRONT_PACKED) && defined(__XTENSA__)
/* The loops for the ESP32-S3, which has 14 registers for one and waits 85 cycles
 * for each line of PSRAM that is not in its cache.
 *
 * u and v are in one register (8.8 each), and the light's colours in another (8.3,
 * 8.3, 8.2). A step is the exact one cut off toward 0, and a value that falls begins
 * a last place higher: so none leaves the range of its ends, nor runs into its
 * neighbour. What a step lacks adds up: after S3_PIECE pixels they are worked out
 * anew. By then a texel's place is off by an eighth at most, and the light by 4 of
 * 128, blue's by 8: up to two of 31 levels, and here and there the texel beside.
 *
 * A colour times its light needs 13 bits, and a palette's colours are 13 apart
 * (FrontPal.wide). So the palette's word as a whole times red's light has red in
 * bits 7 to 11, times green's green in 20 to 24, and in the upper half of it times
 * blue's is blue, from bit 1 on. (The top bit is where it can make blue one of 31
 * brighter, no more.) */
static inline __attribute__((always_inline)) s32 front_cut(attr_t step, int bits) { return (s32)step < 0 ? -(s32)((0u - step) >> bits) : (s32)(step >> bits); }
#define FRONT_S3_UV(u, v) (((u) & 0xFFFF0000) | (v) >> 16)
#define FRONT_S3_LIGHT(r, g, b) (((r) >> 21 << 21) | ((g) >> 21 << 10) | (b) >> 22)
#define FRONT_S3_BYTE                                                          \
    "extui %[t0], %[uv], 28, 4\n extui %[t1], %[uv], 8, 8\n"                   \
    "slli %[t0], %[t0], 11\n extui %[t2], %[uv], 25, 3\n add.n %[t0], %[t0], %[page]\n" \
    "addx8 %[t0], %[t1], %[t0]\n add.n %[t0], %[t0], %[t2]\n l8ui %[t0], %[t0], 0\n"
#define FRONT_S3_TEXEL FRONT_S3_BYTE                                           \
    "extui %[t1], %[uv], 24, 1\n add %[uv], %[uv], %[duv]\n"                   \
    "extui %[t2], %[t0], 0, 4\n srli %[t0], %[t0], 4\n moveqz %[t0], %[t2], %[t1]\n"
#define FRONT_S3_WIDE "addx4 %[t0], %[t0], %[pal]\n l32i.n %[t0], %[t0], 0\n"
#define FRONT_S3_LIT                                                           \
    "extui %[t1], %[li], 24, 8\n extui %[t2], %[li], 13, 8\n extui %[t3], %[li], 2, 8\n" \
    "mull %[t1], %[t0], %[t1]\n mull %[t2], %[t0], %[t2]\n muluh %[t3], %[t0], %[t3]\n"
#define FRONT_S3_PUT                                                           \
    "extui %[t1], %[t1], 7, 5\n extui %[t2], %[t2], 20, 5\n extui %[t3], %[t3], 1, 5\n" \
    "slli %[t2], %[t2], 5\n slli %[t3], %[t3], 10\n or %[t1], %[t1], %[t2]\n or %[t1], %[t1], %[t3]\n"
/* where some have a top bit: blue without it */
#define FRONT_S3_LIT_SOME                                                      \
    "extui %[t1], %[li], 24, 8\n extui %[t2], %[li], 13, 8\n extui %[t3], %[li], 2, 8\n" \
    "mull %[t1], %[t0], %[t1]\n mull %[t2], %[t0], %[t2]\n extui %[t1], %[t1], 7, 5\n extui %[t2], %[t2], 20, 5\n" \
    "slli %[t2], %[t2], 5\n or %[t1], %[t1], %[t2]\n extui %[t2], %[t0], 26, 5\n mull %[t3], %[t2], %[t3]\n"
#define FRONT_S3_PUT_SOME "extui %[t3], %[t3], 7, 5\n slli %[t3], %[t3], 10\n or %[t1], %[t1], %[t3]\n"
#define FRONT_S3_TOP "or %[t1], %[t1], %[top]\n"
#define FRONT_S3_SOME "extui %[t0], %[t0], 25, 1\n slli %[t0], %[t0], 15\n or %[t1], %[t1], %[t0]\n"
#define FRONT_S3_SOLID(lit, put, top_bit)                                           \
    __asm__ volatile("loopnez %[t3], 1f\n" FRONT_S3_TEXEL FRONT_S3_WIDE lit "add.n %[li], %[li], %[dli]\n" put top_bit \
                     "s16i %[t1], %[d], 0\n addi.n %[d], %[d], 2\n 1:\n"        \
                     : [d] "+&r"(d), [uv] "+&r"(uv), [li] "+&r"(li), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "+&r"(t3) \
                     : [page] "r"(page), [pal] "r"(wide), [duv] "r"(duv), [dli] "r"(dli), [top] "r"(top) : "memory")
/* From the last pixel to the first: the bits of those drawn come in their order */
#define FRONT_S3_HOLES(lit, put, top_bit)                                           \
    __asm__ volatile("loopnez %[t3], 1f\n slli %[drew], %[drew], 1\n" FRONT_S3_TEXEL FRONT_S3_WIDE "beqz.n %[t0], 2f\n" lit put top_bit \
                     "addi.n %[drew], %[drew], 1\n s16i %[t1], %[d], 0\n 2:\n add.n %[li], %[li], %[dli]\n addi.n %[d], %[d], -2\n 1:\n" \
                     : [d] "+&r"(d), [uv] "+&r"(uv), [li] "+&r"(li), [drew] "+&r"(drew), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "+&r"(t3) \
                     : [page] "r"(page), [pal] "r"(wide), [duv] "r"(duv), [dli] "r"(dli), [top] "r"(top) : "memory")
/* a texel of 8 bits: from VRAM */
#define FRONT_S3_TEXEL8                                                        \
    "extui %[t0], %[uv], 8, 8\n extui %[t1], %[uv], 24, 8\n slli %[t0], %[t0], 11\n add.n %[t1], %[t1], %[page]\n" \
    "add.n %[t0], %[t0], %[t1]\n l8ui %[t0], %[t0], 0\n add.n %[uv], %[uv], %[duv]\n"
/* too bright ones with a top bit: green without it */
#define FRONT_S3_LIT_CLAMP                                                     \
    "extui %[t1], %[li], 24, 8\n extui %[t2], %[li], 13, 8\n extui %[t3], %[li], 2, 8\n" \
    "mull %[t1], %[t0], %[t1]\n muluh %[t3], %[t0], %[t3]\n extui %[t0], %[t0], 13, 5\n mull %[t2], %[t0], %[t2]\n"
#define FRONT_S3_PUT_BRIGHT                                                    \
    "extui %[t1], %[t1], 7, 6\n extui %[t2], %[t2], 7, 6\n extui %[t3], %[t3], 1, 6\n movi.n %[t0], 31\n" \
    "minu %[t1], %[t1], %[t0]\n minu %[t2], %[t2], %[t0]\n minu %[t3], %[t3], %[t0]\n" \
    "slli %[t2], %[t2], 5\n slli %[t3], %[t3], 10\n or %[t1], %[t1], %[t2]\n or %[t1], %[t1], %[t3]\n"
/* half of what is there and half of it, with the top bit (front_half; top: that
 * bit << 16 and 0x7BDE) */
#define S3_HALF_TOP 0x80007BDEu
#define FRONT_S3_HALF                                                          \
    "l16ui %[t2], %[d], 0\n and %[t3], %[t1], %[t2]\n xor %[t1], %[t1], %[t2]\n and %[t1], %[t1], %[top]\n" \
    "srli %[t1], %[t1], 1\n srli %[t2], %[top], 16\n add.n %[t1], %[t1], %[t3]\n or %[t1], %[t1], %[t2]\n"
#define FRONT_S3_ALL(texel, lit, put, top_bit) /* forward; a pixel without a colour is passed over */ \
    __asm__ volatile("loopnez %[t3], 1f\n" texel FRONT_S3_WIDE "beqz.n %[t0], 2f\n" lit put top_bit \
                     "s16i %[t1], %[d], 0\n 2:\n add.n %[li], %[li], %[dli]\n addi.n %[d], %[d], 2\n 1:\n" \
                     : [d] "+&r"(d), [uv] "+&r"(uv), [li] "+&r"(li), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "+&r"(t3) \
                     : [page] "r"(page), [pal] "r"(wide), [duv] "r"(duv), [dli] "r"(dli), [top] "r"(top) : "memory")
#define FRONT_S3_BACK(texel, lit, put, top_bit) /* and which are drawn (FRONT_S3_HOLES) */ \
    __asm__ volatile("loopnez %[t3], 1f\n slli %[drew], %[drew], 1\n" texel FRONT_S3_WIDE "beqz.n %[t0], 2f\n" lit put top_bit \
                     "addi.n %[drew], %[drew], 1\n s16i %[t1], %[d], 0\n 2:\n add.n %[li], %[li], %[dli]\n addi.n %[d], %[d], -2\n 1:\n" \
                     : [d] "+&r"(d), [uv] "+&r"(uv), [li] "+&r"(li), [drew] "+&r"(drew), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "+&r"(t3) \
                     : [page] "r"(page), [pal] "r"(wide), [duv] "r"(duv), [dli] "r"(dli), [top] "r"(top) : "memory")
enum { S3_TOP, S3_SOME, S3_CLAMP };
#define S3_PIECE 32 /* (runs with holes are in one of the words of `left` anyway) */
/* of the run, which has n pixels, the next piece, and `run` what comes then: the rest of it, the next or 0 */
#define FRONT_S3_NEXT(n)                                                       \
    if (n > S3_PIECE) n = S3_PIECE, run += RUN(S3_PIECE, -S3_PIECE);           \
    else run = r < end ? *r++ : 0;
static inline __attribute__((always_inline)) void front_s3(const Front* F, const FrontTri* T, const u32* r, const u32* end, const int holes, const int what) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u32* const wide = ((const FrontPal*)T->pal)->wide; /* (pixel is its first) */
    const u32 top = T->top;
    const attr_t ux = T->ux, vx = T->vx, rx = T->rx, gx = T->gx, bx = T->bx;
    const u32 more = ((s32)ux < 0 ? 1u << 16 : 0) + ((s32)vx < 0 ? 1 : 0);
    const u32 lmore = ((s32)rx < 0 ? 1u << 21 : 0) + ((s32)gx < 0 ? 1u << 10 : 0) + ((s32)bx < 0 ? 1 : 0);
    u32 duv = ((u32)front_cut(ux, 16) << 16) + (u32)front_cut(vx, 16);
    u32 dli = ((u32)front_cut(rx, 21) << 21) + ((u32)front_cut(gx, 21) << 10) + (u32)front_cut(bx, 22);
    if (holes) duv = 0u - duv, dli = 0u - dli;
    u32 run = *r++;
    do {
        const u32 at = RUN_AT(run), y = at >> 10;
        const attr_t u = T->u + at * ux + y * T->uy, v = T->v + at * vx + y * T->vy;
        const attr_t ri = T->r + at * rx + y * T->ry, gi = T->g + at * gx + y * T->gy, bi = T->b + at * bx + y * T->by;
        u32 uv = FRONT_S3_UV(u, v) + more, li = FRONT_S3_LIGHT(ri, gi, bi) + lmore, t0, t1, t2, t3 = (u32)RUN_N(run);
        u16* d = dst + at;
        FRONT_S3_NEXT(t3)
        if (!holes) {
            if (what == S3_CLAMP) FRONT_S3_SOLID(FRONT_S3_LIT_CLAMP, FRONT_S3_PUT_BRIGHT, FRONT_S3_TOP);
            else if (what == S3_SOME) FRONT_S3_SOLID(FRONT_S3_LIT_SOME, FRONT_S3_PUT_SOME, FRONT_S3_SOME);
            else FRONT_S3_SOLID(FRONT_S3_LIT, FRONT_S3_PUT, FRONT_S3_TOP);
            continue;
        }
        u32 drew = 0;
        d += t3 - 1;
        uv -= (t3 - 1) * duv;
        li -= (t3 - 1) * dli;
        if (what == S3_SOME) FRONT_S3_HOLES(FRONT_S3_LIT_SOME, FRONT_S3_PUT_SOME, FRONT_S3_SOME);
        else FRONT_S3_HOLES(FRONT_S3_LIT, FRONT_S3_PUT, FRONT_S3_TOP);
        if (drew) front_drew(F, at, drew << (at & 31));
    } while (run);
}
static FRONT_FAST __attribute__((noinline)) void front_s3_solid(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3(F, T, r, end, 0, S3_TOP); }
static FRONT_FAST __attribute__((noinline)) void front_s3_some(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3(F, T, r, end, 0, S3_SOME); }
static FRONT_FAST __attribute__((noinline)) void front_s3_clamp(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3(F, T, r, end, 0, S3_CLAMP); }
static FRONT_FAST __attribute__((noinline)) void front_s3_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3(F, T, r, end, 1, S3_TOP); }
static FRONT_FAST __attribute__((noinline)) void front_s3_some_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3(F, T, r, end, 1, S3_SOME); }
/* 8 bits, and what is blended half and half (4 bits, too) */
static inline __attribute__((always_inline)) void front_s3_more(const Front* F, const FrontTri* T, const u32* r, const u32* end,
                                                                const int eight, const int marks, const int half, const int what) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u32* const wide = eight ? ((const FrontPal8*)T->pal)->wide : ((const FrontPal*)T->pal)->wide;
    const u32 top = half ? S3_HALF_TOP : T->top;
    const attr_t ux = T->ux, vx = T->vx, rx = T->rx, gx = T->gx, bx = T->bx;
    const u32 more = ((s32)ux < 0 ? 1u << 16 : 0) + ((s32)vx < 0 ? 1 : 0);
    const u32 lmore = ((s32)rx < 0 ? 1u << 21 : 0) + ((s32)gx < 0 ? 1u << 10 : 0) + ((s32)bx < 0 ? 1 : 0);
    u32 duv = ((u32)front_cut(ux, 16) << 16) + (u32)front_cut(vx, 16);
    u32 dli = ((u32)front_cut(rx, 21) << 21) + ((u32)front_cut(gx, 21) << 10) + (u32)front_cut(bx, 22);
    if (marks) duv = 0u - duv, dli = 0u - dli;
    u32 run = *r++;
    do {
        const u32 at = RUN_AT(run), y = at >> 10;
        const attr_t u = T->u + at * ux + y * T->uy, v = T->v + at * vx + y * T->vy;
        const attr_t ri = T->r + at * rx + y * T->ry, gi = T->g + at * gx + y * T->gy, bi = T->b + at * bx + y * T->by;
        u32 uv = FRONT_S3_UV(u, v) + more, li = FRONT_S3_LIGHT(ri, gi, bi) + lmore, t0, t1, t2, t3 = (u32)RUN_N(run);
        u16* d = dst + at;
        FRONT_S3_NEXT(t3)
        if (!marks) {
            if (half) {
                if (eight) {
                    if (what == S3_CLAMP) FRONT_S3_ALL(FRONT_S3_TEXEL8, FRONT_S3_LIT_CLAMP, FRONT_S3_PUT_BRIGHT, FRONT_S3_HALF);
                    else FRONT_S3_ALL(FRONT_S3_TEXEL8, FRONT_S3_LIT, FRONT_S3_PUT, FRONT_S3_HALF);
                } else {
                    if (what == S3_CLAMP) FRONT_S3_ALL(FRONT_S3_TEXEL, FRONT_S3_LIT_CLAMP, FRONT_S3_PUT_BRIGHT, FRONT_S3_HALF);
                    else FRONT_S3_ALL(FRONT_S3_TEXEL, FRONT_S3_LIT, FRONT_S3_PUT, FRONT_S3_HALF);
                }
            } else if (what == S3_CLAMP) FRONT_S3_ALL(FRONT_S3_TEXEL8, FRONT_S3_LIT_CLAMP, FRONT_S3_PUT_BRIGHT, FRONT_S3_TOP);
            else if (what == S3_SOME) FRONT_S3_ALL(FRONT_S3_TEXEL8, FRONT_S3_LIT_SOME, FRONT_S3_PUT_SOME, FRONT_S3_SOME);
            else FRONT_S3_ALL(FRONT_S3_TEXEL8, FRONT_S3_LIT, FRONT_S3_PUT, FRONT_S3_TOP);
            continue;
        }
        u32 drew = 0;
        d += t3 - 1;
        uv -= (t3 - 1) * duv;
        li -= (t3 - 1) * dli;
        if (!eight) FRONT_S3_BACK(FRONT_S3_TEXEL, FRONT_S3_LIT_CLAMP, FRONT_S3_PUT_BRIGHT, FRONT_S3_TOP);
        else if (what == S3_CLAMP) FRONT_S3_BACK(FRONT_S3_TEXEL8, FRONT_S3_LIT_CLAMP, FRONT_S3_PUT_BRIGHT, FRONT_S3_TOP);
        else if (what == S3_SOME) FRONT_S3_BACK(FRONT_S3_TEXEL8, FRONT_S3_LIT_SOME, FRONT_S3_PUT_SOME, FRONT_S3_SOME);
        else FRONT_S3_BACK(FRONT_S3_TEXEL8, FRONT_S3_LIT, FRONT_S3_PUT, FRONT_S3_TOP);
        if (drew) front_drew(F, at, drew << (at & 31));
    } while (run);
}
#define FRONT_S3_FN(name, ...) static FRONT_FAST __attribute__((noinline)) void name(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3_more(F, T, r, end, __VA_ARGS__); }
FRONT_S3_FN(front_s3_8, 1, 0, 0, S3_TOP)
FRONT_S3_FN(front_s3_8_some, 1, 0, 0, S3_SOME)
FRONT_S3_FN(front_s3_8_clamp, 1, 0, 0, S3_CLAMP)
FRONT_S3_FN(front_s3_8_holes, 1, 1, 0, S3_TOP)
FRONT_S3_FN(front_s3_8_some_holes, 1, 1, 0, S3_SOME)
FRONT_S3_FN(front_s3_8_clamp_holes, 1, 1, 0, S3_CLAMP)
FRONT_S3_FN(front_s3_8_half, 1, 0, 1, S3_TOP)
FRONT_S3_FN(front_s3_8_half_clamp, 1, 0, 1, S3_CLAMP)
FRONT_S3_FN(front_s3_half, 0, 0, 1, S3_TOP)
FRONT_S3_FN(front_s3_half_clamp, 0, 0, 1, S3_CLAMP)
FRONT_S3_FN(front_s3_clamp_holes, 0, 1, 0, S3_CLAMP)
/* flat light, with holes (front_flat_holes) and without */
static inline __attribute__((always_inline)) void front_s3_plain(const Front* F, const FrontTri* T, const u32* r, const u32* end, const int holes) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const u32 none = T->none;
    const attr_t ux = T->ux, vx = T->vx;
    const u32 more = ((s32)ux < 0 ? 1u << 16 : 0) + ((s32)vx < 0 ? 1 : 0);
    u32 duv = ((u32)front_cut(ux, 16) << 16) + (u32)front_cut(vx, 16);
    if (holes) duv = 0u - duv;
    u32 run = *r++;
    do {
        const u32 at = RUN_AT(run), y = at >> 10;
        const attr_t u = T->u + at * ux + y * T->uy, v = T->v + at * vx + y * T->vy;
        u32 uv = FRONT_S3_UV(u, v) + more, t0, t1, t2 = (u32)RUN_N(run);
        u16* d = dst + at;
        FRONT_S3_NEXT(t2)
        if (!holes) {
            __asm__ volatile("loopnez %[t2], 1f\n" FRONT_S3_TEXEL "addx2 %[t0], %[t0], %[pal]\n l16ui %[t0], %[t0], 0\n"
                             "s16i %[t0], %[d], 0\n addi.n %[d], %[d], 2\n 1:\n"
                             : [d] "+&r"(d), [uv] "+&r"(uv), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "+&r"(t2)
                             : [page] "r"(page), [pal] "r"(pal), [duv] "r"(duv) : "memory");
            continue;
        }
        u32 drew = 0;
        d += t2 - 1;
        uv -= (t2 - 1) * duv;
        __asm__ volatile("loopnez %[t2], 1f\n slli %[drew], %[drew], 1\n" FRONT_S3_TEXEL "addx2 %[t0], %[t0], %[pal]\n l16ui %[t0], %[t0], 0\n"
                         "beq %[t0], %[none], 2f\n s16i %[t0], %[d], 0\n addi.n %[drew], %[drew], 1\n 2:\n addi.n %[d], %[d], -2\n 1:\n"
                         : [d] "+&r"(d), [uv] "+&r"(uv), [drew] "+&r"(drew), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "+&r"(t2)
                         : [page] "r"(page), [pal] "r"(pal), [duv] "r"(duv), [none] "r"(none) : "memory");
        if (drew) front_drew(F, at, drew << (at & 31));
    } while (run);
}
static FRONT_FAST __attribute__((noinline)) void front_s3_flat(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3_plain(F, T, r, end, 0); }
static FRONT_FAST __attribute__((noinline)) void front_s3_flat_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_s3_plain(F, T, r, end, 1); }
#endif
/* by what it is (half and half after the opaque ones, in the same order), and
 * whether red and green are the same. Those that clamp look for the top bit, too;
 * the sum (4 bits only) always clamps. */
enum { LIT_SOLID, LIT_HOLES, LIT_SOME, LIT_SOME_HOLES, LIT_CLAMP, LIT_CLAMP_HOLES, LIT_HALF, LIT_HALF_HOLES, LIT_HALF_CLAMP, LIT_HALF_CLAMP_HOLES, LIT_SUM, LIT_SUM_HOLES };
#define FRONT_LIT_FN(name, body, ...)                                          \
    static void name##_3(const Front* F, const FrontTri* T, const u32* r, const u32* end) { body(F, T, r, end, 0, ##__VA_ARGS__); } \
    static void name##_2(const Front* F, const FrontTri* T, const u32* r, const u32* end) { body(F, T, r, end, 1, ##__VA_ARGS__); }
#define FRONT_LIT_FNS(name, eight)                                             \
    FRONT_LIT_FN(name, front_rgb_solid, 0, 0, eight)                           \
    FRONT_LIT_FN(name##_holes, front_rgb_body, 0, 0, 0, eight)                 \
    FRONT_LIT_FN(name##_some, front_rgb_solid, 1, 0, eight)                    \
    FRONT_LIT_FN(name##_some_holes, front_rgb_body, 0, 1, 0, eight)            \
    FRONT_LIT_FN(name##_clamp, front_rgb_solid, 1, 1, eight)                   \
    FRONT_LIT_FN(name##_clamp_holes, front_rgb_body, 0, 1, 1, eight)           \
    FRONT_LIT_FN(name##_half_holes, front_rgb_body, 1, 0, 0, eight)            \
    FRONT_LIT_FN(name##_half_clamp_holes, front_rgb_body, 1, 0, 1, eight)
FRONT_LIT_FNS(front_rgb, 0)
FRONT_LIT_FNS(front_rgb8, 1)
FRONT_LIT_FN(front_rgb_half, front_rgb_pairs, 0, 0)
FRONT_LIT_FN(front_rgb_half_clamp, front_rgb_pairs, 0, 1)
FRONT_LIT_FN(front_rgb_sum, front_rgb_pairs, 1, 1)
FRONT_LIT_FN(front_rgb_sum_holes, front_rgb_body, 2, 0, 1, 0)
#undef FRONT_LIT_FNS
#undef FRONT_LIT_FN
#define FRONT_LIT_FN(name) {name##_3, name##_2}
static const FrontFn front_lit_fns[][2] = {
    FRONT_LIT_FN(front_rgb),       FRONT_LIT_FN(front_rgb_holes),
    FRONT_LIT_FN(front_rgb_some),  FRONT_LIT_FN(front_rgb_some_holes),
    FRONT_LIT_FN(front_rgb_clamp), FRONT_LIT_FN(front_rgb_clamp_holes),
    FRONT_LIT_FN(front_rgb_half),  FRONT_LIT_FN(front_rgb_half_holes),
    FRONT_LIT_FN(front_rgb_half_clamp), FRONT_LIT_FN(front_rgb_half_clamp_holes),
    FRONT_LIT_FN(front_rgb_sum),   FRONT_LIT_FN(front_rgb_sum_holes),
};
static const FrontFn front_lit8_fns[][2] = { /* (half and half without holes: as with them) */
    FRONT_LIT_FN(front_rgb8),       FRONT_LIT_FN(front_rgb8_holes),
    FRONT_LIT_FN(front_rgb8_some),  FRONT_LIT_FN(front_rgb8_some_holes),
    FRONT_LIT_FN(front_rgb8_clamp), FRONT_LIT_FN(front_rgb8_clamp_holes),
    FRONT_LIT_FN(front_rgb8_half_holes), FRONT_LIT_FN(front_rgb8_half_holes),
    FRONT_LIT_FN(front_rgb8_half_clamp_holes), FRONT_LIT_FN(front_rgb8_half_clamp_holes),
};
#undef FRONT_LIT_FN

/* no texture: the light's colour, over what is there or blended with it. Most
 * have one colour, or one a row. */
#define FRONT_LIGHT (ri >> 27 | (gi >> 27) << 5 | (bi >> 27) << 10)
static void front_plain(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    u16* const dst = F->dst;
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    const u32 mask = F->mask;
    do {
        const u32 run = *r++, at = RUN_AT(run), y = at >> 10;
        u16* d = dst + at;
        int n = RUN_N(run);
        FRONT_RUN_RGB
        if (!(rx | gx | bx)) {
            const u32 two = (FRONT_LIGHT | mask) * 0x10001u;
            if ((uintptr_t)d & 2) *d++ = (u16)two, n--;
            for (; n >= 2; n -= 2, d += 2) *(u32*)d = two;
            if (n) *d = (u16)two;
            continue;
        }
        const u16* const de = d + n;
        do {
            *d = (u16)(FRONT_LIGHT | mask);
            ri += rx;
            gi += gx;
            bi += bx;
        } while (++d < de);
    } while (r < end);
}
static void front_plain_blend(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    u16* const dst = F->dst;
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    const int abr = T->tpage >> 5 & 3;
    do {
        const u32 run = *r++, at = RUN_AT(run), y = at >> 10;
        u16* d = dst + at;
        int n = RUN_N(run);
        FRONT_RUN_RGB
        if (!(rx | gx | bx)) {
            blend_run(d, n, FRONT_LIGHT * 0x10001u, abr);
            continue;
        }
        for (; n > 0; n--, d++, ri += rx, gi += gx, bi += bx) blend_run(d, 1, FRONT_LIGHT * 0x10001u, abr);
    } while (r < end);
}
#undef FRONT_LIGHT

/* everything else: any texture or none, any blending, the pixels put_texel's
 * and put_flat's */
static void front_slow(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    const int eight = 1; /* (u and v as they are) */
    Tex t;
    if (T->textured) {
        Draw_SetTextureWindowE2(T->state & 0xFFFFF);
        t = tex_from(T->tpage, T->clut);
    }
    u16* const dst = F->dst;
    const int semi = T->semi, abr = (T->tpage >> 5) & 3;
    FRONT_STEPS
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    do {
        FRONT_RUN
        FRONT_RUN_RGB
        u32 holes = 0;
        for (; n > 0; n--, d++, ui += ux, vi += vx, ri += rx, gi += gx, bi += bx) {
            if (!T->textured) {
                put_flat(d, ATTR_INT(ri), ATTR_INT(gi), ATTR_INT(bi), semi, abr);
                continue;
            }
            const u16 texel = tex_fetch(&t, ATTR_INT(ui), ATTR_INT(vi));
            put_texel(d, texel, ATTR_INT(ri), ATTR_INT(gi), ATTR_INT(bi), semi, abr);
            if (!texel) holes |= 1u << ((d - dst) & 31);
        }
        if (T->textured && !semi) front_take(F, run, holes);
    } while (r < end);
}

/* 15 bits a texel in one light, half and half: the picture before over this one
 * (a fade, a blur, the view under water), as large as the screen */
static __attribute__((noinline)) void front_flat15_half(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    const int eight = 1; /* (u and v as they are) */
    u16* const dst = F->dst;
    const u16* const page = vram + (T->tpage >> 4 & 1) * 256 * VRAM_W + (T->tpage & 15) * 64;
    const u32 mask = F->mask;
    const int lit = (T->light & 0xFFFFFF) != 0x808080;
    u16 lr[32], lg[32], lb[32];
    if (lit)
        for (int i = 0; i < 32; i++) {
            lr[i] = (u16)mod5(i, T->light & 0xFF);
            lg[i] = (u16)(mod5(i, T->light >> 8 & 0xFF) << 5);
            lb[i] = (u16)(mod5(i, T->light >> 16 & 0xFF) << 10);
        }
    FRONT_STEPS
    do {
        FRONT_RUN
        for (; n > 0; n--, d++, ui += ux, vi += vx) {
            u32 t = page[(ATTR_INT(vi) & 0xFF) * VRAM_W + (ATTR_INT(ui) & 0xFF)];
            if (!t) continue;
            if (lit) t = lr[t & 31] | lg[t >> 5 & 31] | lb[t >> 10 & 31] | (t & 0x8000);
            *d = (u16)((t & 0x8000 ? front_half(*d, t) | 0x8000 : t) | mask);
        }
    } while (r < end);
}

/* a line's points: where they are (row << 9 | column) and their colour << 17 */
static void front_points(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    const int abr = (T->tpage >> 5) & 3;
    do {
        const u32 q = *r++;
        u16* const d = F->dst + (q >> 9 & 0xFF) * VRAM_W + (q & 0x1FF);
        *d = blend5551(*d, q >> 17 & 0x1F, q >> 22 & 0x1F, q >> 27, abr) | F->mask;
    } while (r < end);
}

// ---- primitives ------------------------------------------------------------

/* n of VRAM's colours in a light; wide: as FrontPal8 has them */
static inline __attribute__((always_inline)) FrontLook front_colours(void* to, const u16* c, int n, u32 light, const int wide) {
    const int r = light & 0xFF, g = light >> 8 & 0xFF, b = light >> 16 & 0xFF, mask = light & FRONT_MASKED ? 0x8000 : 0;
    int zero = 0, black = 0, mr = 0, mg = 0, mb = 0;
    u32 any = 0, all = ~0u; /* the top bits of those that are drawn */
#define FRONT_PUT(q)                                                           \
    if (wide) ((u32*)to)[i] = (q);                                             \
    else ((u16*)to)[i] = (u16)(q);
    if ((light & 0xFFFFFF) == 0x808080) { /* (only for these is the most of each asked) */
        const int turn = light >> 25 & 1; /* (FRONT_LIT_LIGHT) */
        for (int i = 0; i < n; i++) {
            const u32 t = c[i];
            u32 q = t | mask;
            if (!t) {
                zero = 1;
                FRONT_PUT(0)
                continue;
            }
            any |= t;
            all &= t;
            if (turn) q = (q << 1 & 0xFFFF) | q >> 15;
            else if (wide) q |= (t & 0x8000) << 2; /* (FRONT_BLENDS) */
            FRONT_PUT(q)
            if ((int)(t & 0x1F) > mr) mr = t & 0x1F;
            if ((int)(t >> 5 & 0x1F) > mg) mg = t >> 5 & 0x1F;
            if ((int)(t >> 10 & 0x1F) > mb) mb = t >> 10 & 0x1F;
        }
    } else {
        for (int i = 0; i < n; i++) {
            const int t = c[i];
            if (!t) {
                zero = 1;
                FRONT_PUT(0)
                continue;
            }
            any |= t;
            all &= t;
            u32 q = (u32)(mod5(t & 0x1F, r) | mod5(t >> 5 & 0x1F, g) << 5 | mod5(t >> 10 & 0x1F, b) << 10 | (t & 0x8000) | mask);
            if (!q) black = 1, q = 1u << 16;
            if (wide) q |= (t & 0x8000) << 2;
            FRONT_PUT(q)
        }
    }
#undef FRONT_PUT
    u16 none = 0;
    if (!wide && black && zero) {
        u16* const q = (u16*)to;
        for (int i = 0; i < n; i++)
            if (c[i] && q[i] == none) none++, i = -1; /* (once more: with n colours, at most n times) */
        for (int i = 0; i < n; i++)
            if (!c[i]) q[i] = none;
    }
    return (FrontLook){(u8)zero, (u8)(!(any & 0x8000) ? 0 : all & 0x8000 ? 1 : 2), (u8)mr, (u8)mg, (u8)mb, none};
}
#ifdef FRONT_PACKED
/* A palette's colour for one multiplication per plane: red from bit 0, green
 * from 13, blue from 26 (the high half). Its top bit, at 25, is in blue's way
 * (and in green's, when too bright): there only if some of the palette's have
 * one and some do not (FRONT_S3_LIT_SOME), or for a black that is drawn. */
static inline u32 front_wide_of(u32 t, int some) {
    const u32 rgb = (t >> 1 & 31) | (t >> 6 & 31) << 13 | (t >> 11 & 31) << 26;
    return rgb && !some ? rgb : rgb | (t & 1) << 25;
}
#endif
static __attribute__((noinline)) void front_pal_make(FrontPal* p, const u32* from, u32 clut, u32 light) {
    p->clut = clut;
    p->light = light | 1u << 24;
    for (int i = 0; i < 7; i++) p->was[i] = from[i];
    p->was7 = from[7];
    const FrontLook k = front_colours(p->pixel, (const u16*)from, 16, light, 0);
    p->far1 = p->far2 = p->far3 = p->pixel[0];
    p->zero = k.zero;
    p->stp = k.stp;
    p->none = k.none;
#ifdef FRONT_PACKED
    if (light >> 25 & 1)
        for (int i = 0; i < 16; i++) {
            const u32 t = p->pixel[i];
            p->wide[i] = front_wide_of(t, k.stp == 2);
        }
#endif
    p->r = k.r;
    p->g = k.g;
    p->b = k.b;
}
static __attribute__((noinline)) const FrontPal* front_pal_look(Front* F, FrontPal* p, u32 clut, u32 light) {
    const u32* const from = (const u32*)(vram + (clut >> 6 & 0x1FF) * VRAM_W + (clut & 0x3F) * 16);
    int same = p->clut == clut && p->light == (light | 1u << 24) && p->was7 == from[7];
    for (int i = 0; same && i < 7; i++) same = p->was[i] == from[i];
    if (!same) front_pal_make(p, from, clut, light);
    p->list = F->number;
    return p;
}
static inline __attribute__((always_inline)) const FrontPal* front_pal(Front* F, u32 clut, u32 light) {
    const u32 h = clut ^ clut >> 6 ^ (light >> 2) ^ (light >> 9) ^ (light >> 16);
    FrontPal* const p = &F->kept->pal[h % FRONT_PALS];
    if (p->list == F->number && p->clut == clut && p->light == (light | 1u << 24)) return p;
    return front_pal_look(F, p, clut, light);
}

static __attribute__((noinline)) const FrontPal8* front_pal8(const Front* F, u32 clut, u32 light) {
    const int core = soft_core();
    FrontPal8* p = front_pal8_c[core];
    const FrontPal8* const e = p + FRONT_PALS8;
    while (p < e && (p->clut != clut || p->light != (light | 1u << 24))) p++;
    if (p < e && p->list == F->number) return p;
    const u32* const from = (const u32*)(vram + (clut >> 6 & 0x1FF) * VRAM_W + (clut & 0x3F) * 16);
    if (p == e || memcmp(p->was, from, sizeof p->was)) {
        if (p == e) p = &front_pal8_c[core][front_pal8_next[core]++ % FRONT_PALS8];
        p->clut = clut;
        p->light = light | 1u << 24;
        memcpy(p->was, from, sizeof p->was);
        p->look = front_colours(p->pixel, (const u16*)from, 256, light, 1);
#ifdef FRONT_PACKED
        if (light >> 25 & 1)
            for (int i = 0; i < 256; i++) {
                const u32 t = p->pixel[i];
                p->wide[i] = front_wide_of(t, p->look.stp == 2);
            }
#endif
    }
    p->list = F->number;
    return p;
}

/* whether a palette so bright goes over 31 in a light: (t * light) >> 7 is at
 * most 31 below 4096 */
static inline int front_over31(int r, int g, int b, u32 brightest) {
    return r * (brightest & 0xFF) > 4095 || g * (brightest >> 8 & 0xFF) > 4095 || b * (brightest >> 16) > 4095;
}

/* the loop for light from the corners: in front_lit_fns or front_lit8_fns */
static inline __attribute__((always_inline)) int front_lit_kind(const Front* F, const FrontTri* T, int clamp, int stp, int zero) {
    const int more = clamp ? LIT_CLAMP : stp == 2 && !F->mask ? LIT_SOME : LIT_SOLID;
    if (T->semi && T->tpage >> 5 & 3) return LIT_SUM + zero;
    return (T->semi ? LIT_HALF + (more == LIT_CLAMP ? LIT_HALF_CLAMP - LIT_HALF : 0) : more) + zero;
}

/* which loop draws a texture of 8 bits, if one does (as front_choose) */
static __attribute__((noinline)) void front_choose8(const Front* F, FrontTri* T, int gouraud, u32 brightest, int two) {
    const int abr = T->tpage >> 5 & 3;
    if ((T->state & 0xFFFFF) || (T->clut >> 6 & 0x1FF) * VRAM_W + (T->clut & 0x3F) * 16 + 256 > VRAM_W * VRAM_H) return;
    const FrontPal8* const p = front_pal8(F, T->clut, T->light);
    const FrontLook k = p->look;
    if (T->semi && !k.stp) T->semi = 0;
    if (T->semi && (gouraud ? abr || k.stp == 2 : abr > 2)) return;
    T->pal = (const u16*)p->pixel;
    T->page = (const u8*)(vram + (T->tpage >> 4 & 1) * 256 * VRAM_W + (T->tpage & 15) * 64);
    T->solid = !(T->semi | k.zero);
    if (!gouraud) {
        if (T->semi) T->fn = abr == 0 ? front_flat8_blend0 : abr == 1 ? front_flat8_blend1 : front_flat8_blend2;
        else T->fn = k.zero ? front_flat8_holes : front_flat8;
        return;
    }
    T->top = k.stp || F->mask ? 0x8000 : 0;
    T->two = (u8)two;
    const int kind = front_lit_kind(F, T, front_over31(k.r, k.g, k.b, brightest), k.stp, k.zero);
    T->fn = front_lit8_fns[kind][two];
#if defined(FRONT_PACKED) && defined(__XTENSA__)
    {
        static const FrontFn s3[] = {front_s3_8, front_s3_8_holes, front_s3_8_some, front_s3_8_some_holes, front_s3_8_clamp, front_s3_8_clamp_holes,
                                     front_s3_8_half, front_s3_8_half, front_s3_8_half_clamp, front_s3_8_half_clamp};
        if (kind <= LIT_HALF_CLAMP_HOLES && (k.stp != 2 || kind == LIT_SOME || kind == LIT_SOME_HOLES)) {
            T->fn = s3[kind];
            T->two = 0;
        }
    }
#endif
}

/* Which loop draws it. For light from the corners: brightest: the most of each
 * colour, two: its red and green are the same. */
static void front_choose(Front* F, FrontTri* T, int gouraud, u32 brightest, int two) {
    const int abr = T->tpage >> 5 & 3;
    T->fn = front_slow;
    T->two = T->strips = 0;
    T->solid = !(T->textured | T->semi);
    if (!T->textured) {
        if (!T->semi) T->fn = front_plain;
        else T->fn = front_plain_blend;
        return;
    }
    if (T->tpage >> 7 & 3) {
        if ((T->tpage >> 7 & 3) == 1) front_choose8(F, T, gouraud, brightest, two);
        else if (T->semi && !abr && !gouraud && !(T->state & 0xFFFFF)) T->fn = front_flat15_half;
        return;
    }
    const FrontPal* const p = front_pal(F, T->clut, T->light);
    const int win = (T->state & 0xFFFFF) != 0;
    T->pal = p->pixel;
    if (T->semi && !p->stp) T->semi = 0;
    if (p->zero && !__atomic_load_n(&front_far[T->tpage & 31], __ATOMIC_RELAXED)) __atomic_store_n(&front_far[T->tpage & 31], FAR_ASKED, __ATOMIC_RELAXED);
    T->none = p->none;
    if (gouraud) {
        if (win || (T->semi && (abr > 1 || p->stp == 2))) return;
        T->top = p->stp || F->mask ? 0x8000 : 0;
        const int kind = front_lit_kind(F, T, front_over31(p->r, p->g, p->b, brightest), p->stp, p->zero);
        T->fn = front_lit_fns[kind][two];
#if defined(FRONT_PACKED) && defined(__XTENSA__)
        static const FrontFn s3[] = {front_s3_solid, front_s3_holes, front_s3_some, front_s3_some_holes};
        const FrontFn was = T->fn;
        if (p->stp == 2 && kind != LIT_SOME && kind != LIT_SOME_HOLES) {} /* (the mask setting: rare) */
        else if (kind <= LIT_SOME_HOLES) T->fn = s3[kind];
        else if (kind <= LIT_CLAMP_HOLES) T->fn = kind == LIT_CLAMP ? front_s3_clamp : front_s3_clamp_holes;
        else if (kind == LIT_HALF || kind == LIT_HALF_HOLES) T->fn = front_s3_half;
        else if (kind == LIT_HALF_CLAMP || kind == LIT_HALF_CLAMP_HOLES) T->fn = front_s3_half_clamp;
        if (T->fn != was) two = 0; /* (green's plane is asked for) */
#endif
        T->two = (u8)two;
        T->solid = !(T->semi | p->zero);
    } else if (T->semi) {
        if (win || abr > 2 || p->stp == 2) return;
        static const FrontFn fns[3][2] = {{front_flat_half, front_flat_blend0}, {front_flat_sum, front_flat_blend1}, {front_flat_diff, front_flat_blend2}};
        T->fn = fns[abr][p->zero];
    } else {
        T->fn = win ? (p->zero ? front_flat_window_holes : front_flat_window) : p->zero ? front_flat_holes : front_flat;
#if defined(FRONT_PACKED) && defined(__XTENSA__)
        if (!win) T->fn = p->zero ? front_s3_flat_holes : front_s3_flat;
#endif
        T->solid = !p->zero;
    }
#ifndef FRONT_PACKED
    T->strips = 1;
#endif
}

static inline __attribute__((always_inline)) u32* front_walk(const Front* F, const FrontTri* T, const FrontEdges* e, const int clip) {
    if (T->solid) return front_walk_solid(F, e, F->top, clip);
    return T->semi ? front_walk_blend(F, e, F->top, clip) : front_walk_holes(F, e, F->top, clip);
}
/* the runs up to rp: drawn now, or kept with what draws them */
static inline __attribute__((always_inline)) void front_put(Front* F, FrontTri* T, const u32* rp) {
    if (T->strips) {
        T->v >>= 3; /* (what gets over v's 8 bits is masked) */
        T->vx >>= 3;
        T->vy >>= 3;
    }
    if (!T->semi) {
        T->fn(F, T, F->top, rp);
        return;
    }
    T->n = (int)(rp - F->top);
    *(FrontTri*)rp = *T;
    F->top = (u32*)((FrontTri*)rp + 1);
}
/* room for the runs of so many rows, and what is kept with them */
static inline int front_room(const Front* F, int rows, int columns) {
    return F->top < F->safe || F->end - F->top > rows * (columns / 2 + 2) + (int)(sizeof(FrontTri) / 4);
}

/* a corner: where it is from the area's corner, and its word in the packet,
 * which has its light before it and its place in the texture after it */
typedef struct {
    int x, y;
    const u8* w;
} FrontCorner;
#define CORNER_LIGHT (-4)
#define CORNER_TEXTURE 4

/* One triangle of a polygon: corners a, b, c, in the packet's order (which
 * matters where the planes start). 0: no room. */
static inline __attribute__((always_inline)) int front_tri(Front* F, FrontTri* T, const int gouraud, const int clip,
                                                           const FrontCorner a, const FrontCorner b, const FrontCorner c) {
    /* the planes start at the leftmost corner (raster_tri's choice) */
    const FrontCorner* const o = b.x <= a.x ? (c.x <= b.x ? &c : &b) : (c.x < a.x ? &c : &a);
    const attr_t xc = (attr_t)o->x, yc = (attr_t)o->y;
    const u8* const wc = o->w;
    /* top to bottom */
    int xt = a.x, yt = a.y, xm = b.x, ym = b.y, xu = c.x, yu = c.y;
    const u8 *wt = a.w, *wm = b.w, *wu = c.w;
#define FRONT_SWAP(p, q)                                                       \
    {                                                                          \
        const int x_ = x##p, y_ = y##p;                                        \
        const u8* const w_ = w##p;                                             \
        x##p = x##q, y##p = y##q, w##p = w##q;                                 \
        x##q = x_, y##q = y_, w##q = w_;                                       \
    }
    if (yu < ym) FRONT_SWAP(u, m)
    if (ym < yt) FRONT_SWAP(m, t)
    if (yu < ym) FRONT_SWAP(u, m)
#undef FRONT_SWAP
    const int xtm = xm - xt, xmu = xu - xm, ytm = ym - yt, ymu = yu - ym;
    const int det = xtm * ymu - xmu * ytm;
    if (det == 0) return 1;
    FrontEdges e;
    const int y0 = yt > F->y0 ? yt : F->y0, y1 = yu < F->y1 ? yu : F->y1;
    if (y0 >= y1) return 1;
    e.y0 = y0;
    e.y1 = y1;
    {
        /* A row's columns go from the left edge's x, rounded up, to the right
         * one's: the console's 32.32 edges start just under the next column,
         * and so do these (all edges up to 1023 x 511 give the same rows). */
        const int dl = (xtm + xmu) * (1 << 19) / (ytm + ymu), l = FRONT_X(xt) + (y0 - yt) * dl;
        const int dw = ymu ? xmu * (1 << 19) / ymu : 0;
        int s = FRONT_X(xm), ds = dw;
        e.ty = y1;
        if (y0 < ym) {
            e.turn_x = s;
            e.turn_dx = dw;
            e.ty = ym;
            ds = xtm * (1 << 19) / ytm;
            s = FRONT_X(xt) + (y0 - yt) * ds;
        } else {
            s += (y0 - ym) * dw;
        }
        if (det > 0) {
            e.x[0] = l, e.dx[0] = dl;
            e.x[1] = s, e.dx[1] = ds;
            e.s = 1;
        } else {
            e.x[0] = s, e.dx[0] = ds;
            e.x[1] = l, e.dx[1] = dl;
            e.s = 0;
        }
    }
    if (!front_room(F, y1 - y0, F->w)) return 0;
    const u32* const rp = front_walk(F, T, &e, clip);
    if (rp == F->top) return 1;

    /* the planes: raster_tri's gradients */
#define FRONT_PLANE(p, at)                                                     \
    {                                                                          \
        const int f1 = wm[at], d0 = f1 - wt[at], d1 = wu[at] - f1;             \
        const attr_t dx = TRI_GRAD(d0 * ymu - d1 * ytm, det), dy = TRI_GRAD(xtm * d1 - xmu * d0, det); \
        T->p = ((attr_t)wc[at] << 24) + (2048 << 12) - xc * dx - yc * dy;      \
        T->p##x = dx;                                                          \
        T->p##y = dy - (dx << 10);                                             \
    }
    if (T->textured) {
        FRONT_PLANE(u, CORNER_TEXTURE)
        FRONT_PLANE(v, CORNER_TEXTURE + 1)
    }
    if (gouraud) {
        FRONT_PLANE(r, CORNER_LIGHT)
        if (!T->two) FRONT_PLANE(g, CORNER_LIGHT + 1)
        FRONT_PLANE(b, CORNER_LIGHT + 2)
    }
#undef FRONT_PLANE
    front_put(F, T, rp);
    return 1;
}

/* no light from the corners: the colour is a plane that does not move */
static void front_same_light(FrontTri* T) {
    const u32 light = T->light;
    T->r = light << 24;
    T->g = (light >> 8 & 0xFF) << 24;
    T->b = (light >> 16 & 0xFF) << 24;
    T->rx = T->ry = T->gx = T->gy = T->bx = T->by = 0;
}

static inline int front_min(int a, int b) { return a < b ? a : b; }
static inline int front_max(int a, int b) { return a > b ? a : b; }

/* textured, gouraud: of the packet */
static inline __attribute__((always_inline)) int front_poly_body(Front* F, const u32* w, u32 state, const int textured,
                                                                 const int gouraud) {
    const u32 code = w[0] >> 24;
    const int four = code >> 3 & 1, step = 1 + textured + gouraud;
    const int ox = F->ox, oy = F->oy;
    int i;
#define FRONT_CORNER(name, k)                                                  \
    FrontCorner name;                                                          \
    {                                                                          \
        const u32 xy = w[1 + (k) * step];                                      \
        name.x = ((int)(xy << 21) >> 21) + ox;                                 \
        name.y = ((int)(xy << 5) >> 21) + oy;                                  \
        name.w = (const u8*)(w + 1 + (k) * step);                              \
    }
    FRONT_CORNER(a, 0)
    FRONT_CORNER(b, 1)
    FRONT_CORNER(c, 2)
    FRONT_CORNER(d, 3 * four) /* (or the first once more) */
#undef FRONT_CORNER
#define FRONT_BOX(name, v)                                                     \
    int name##0 = a.v, name##1 = a.v;                                          \
    if (b.v < name##0) name##0 = b.v;                                          \
    else name##1 = b.v;                                                        \
    if (c.v < name##0) name##0 = c.v;                                          \
    else if (c.v > name##1) name##1 = c.v;                                     \
    if (d.v < name##0) name##0 = d.v;                                          \
    else if (d.v > name##1) name##1 = d.v;
    FRONT_BOX(x, x)
    FRONT_BOX(y, y)
#undef FRONT_BOX
    const int l = front_max(x0, 0), r = front_min(x1, F->w), top = front_max(y0, F->y0), end = front_min(y1, F->y1);
    if (l >= r || top >= end || !front_open(F, l, r, top, end)) return 1;

    FrontTri T;
    const int raw = textured && (code & 1);
    T.state = state;
    T.textured = (u8)textured;
    T.semi = (u8)(code >> 1 & 1);
    T.clut = (u16)(w[2] >> 16);
    T.tpage = (u16)(textured ? w[2 + step] >> 16 : state >> 20);
    T.page = front_page[T.tpage & 31];
    /* The same light at all corners is flat light, which the palette has in it.
     * (One of 256 colours takes a while to make: only where nothing else is.) */
    int lit = gouraud && !raw;
    if (lit && !(((w[0] ^ w[step]) | (w[0] ^ w[2 * step]) | (w[0] ^ w[3 * four * step])) & 0xFFFFFF))
        lit = (T.tpage >> 7 & 3) == 1 && !(T.semi && (T.tpage >> 5 & 3));
    u32 brightest = 0;
    int two = 0;
    if (lit) {
#define FRONT_TWO(k) (w[k] ^ w[k] >> 8)
        two = !((FRONT_TWO(0) | FRONT_TWO(step) | FRONT_TWO(2 * step) | FRONT_TWO(3 * four * step)) & 0xFF);
#undef FRONT_TWO
        const u32 any = w[0] | w[step] | w[2 * step] | w[3 * four * step];
        if (any & 0x808080) { /* (31 * 127 >> 7 is less than 31) */
            for (i = 0; i < (3 + four) * step; i += step) {
                const u32 c = w[i];
                if ((c & 0xFF) > (brightest & 0xFF)) brightest = (brightest & 0xFFFF00) | (c & 0xFF);
                if ((c & 0xFF00) > (brightest & 0xFF00)) brightest = (brightest & 0xFF00FF) | (c & 0xFF00);
                if ((c & 0xFF0000) > (brightest & 0xFF0000)) brightest = (brightest & 0xFFFF) | (c & 0xFF0000);
            }
        }
    }
    T.light = (lit ? FRONT_LIT_LIGHT : raw ? 0x808080 : w[0] & 0xFFFFFF) | F->masked; /* (the palette's) */
    front_choose(F, &T, lit, brightest, two);
    if (!lit && (T.fn == front_slow || !textured)) front_same_light(&T);
    /* (the console refuses a triangle wider than 1023 or higher than 511) */
    const int huge = x1 - x0 > 1023 || y1 - y0 > 511, clip = x0 < 0 || x1 > F->w;
    for (i = four;; i = 0) { /* (the second one first) */
        const FrontCorner p = i ? b : a, q = i ? c : b, t = i ? d : c;
        if (!huge || (front_max(p.x, front_max(q.x, t.x)) - front_min(p.x, front_min(q.x, t.x)) <= 1023 &&
                      front_max(p.y, front_max(q.y, t.y)) - front_min(p.y, front_min(q.y, t.y)) <= 511))
            if (!front_tri(F, &T, lit, clip, p, q, t)) return 0;
        if (!i) return 1;
    }
}
static __attribute__((noinline)) int front_poly_flat(Front* F, const u32* w, u32 state) { return front_poly_body(F, w, state, 1, 0); }
static __attribute__((noinline)) int front_poly_lit(Front* F, const u32* w, u32 state) { return front_poly_body(F, w, state, 1, 1); }
static __attribute__((noinline)) int front_poly_plain(Front* F, const u32* w, u32 state) {
    return front_poly_body(F, w, state, 0, w[0] >> 28 & 1);
}

typedef struct { int w, h; } FrontSize;
/* of a tile's or a sprite's packet */
static inline __attribute__((always_inline)) FrontSize front_size(const u32* w) {
    static const u8 fixed[4] = {0, 1, 8, 16};
    const int kind = w[0] >> 27 & 3;
    if (kind) return (FrontSize){fixed[kind], fixed[kind]};
    const u32 size = w[2 + (w[0] >> 26 & 1)]; /* (the others end before it) */
    return (FrontSize){(s16)size, (s16)(size >> 16)};
}
/* tiles and sprites */
static int front_rect(Front* F, const u32* w, u32 state) {
    const u32 code = w[0] >> 24;
    const int textured = (code & TEXTURED) != 0;
    const int x = ((int)(w[1] << 21) >> 21) + F->ox, y = ((int)(w[1] << 5) >> 21) + F->oy;
    const FrontSize size = front_size(w);
    FrontEdges e;
    const int l = front_max(x, 0), r = front_min(x + size.w, F->w);
    e.y0 = front_max(y, F->y0);
    e.y1 = e.ty = front_min(y + size.h, F->y1);
    if (l >= r || e.y0 >= e.y1) return 1;
    e.x[0] = l * (1 << 19);
    e.x[1] = r * (1 << 19);
    e.dx[0] = e.dx[1] = 0;
    FrontTri T;
    T.state = state;
    T.textured = (u8)textured;
    T.semi = (code & SEMITRANSP) != 0;
    T.clut = (u16)(textured ? w[2] >> 16 : 0);
    T.tpage = (u16)(state >> 20);
    T.page = front_page[T.tpage & 31];
    T.light = ((code & 1) && textured ? 0x808080 : w[0] & 0xFFFFFF) | F->masked;
    front_choose(F, &T, 0, 0, 0);
    front_same_light(&T);
    if (textured) {
        T.u = ((w[2] & 0xFF) - (u32)x) << 24;
        T.v = ((w[2] >> 8 & 0xFF) - (u32)y) << 24;
        T.ux = 1u << 24;
        T.uy = 0u - (T.ux << 10);
        T.vx = 0;
        T.vy = 1u << 24;
    }
    if (!front_room(F, e.y1 - e.y0, r - l)) return 0;
    const u32* const rp = front_walk(F, &T, &e, 0);
    if (rp > F->top) front_put(F, &T, rp);
    return 1;
}

/* a line's points as raster_line has them, those that are left; opaque ones
 * at once */
static int front_line(Front* F, const u32* w, u32 state) {
    const u32 code = w[0] >> 24;
    const int gouraud = (code & GOURAUD) != 0, semi = (code & SEMITRANSP) != 0;
    const u32 c0 = w[0], c1 = gouraud ? w[2] : c0, p0 = w[1], p1 = w[2 + gouraud];
    int x0 = ((int)(p0 << 21) >> 21) + F->ox, y0 = ((int)(p0 << 5) >> 21) + F->oy;
    const int x1 = ((int)(p1 << 21) >> 21) + F->ox, y1 = ((int)(p1 << 5) >> 21) + F->oy;
    const int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    const int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    const int r = c0 & 0xFF, g = c0 >> 8 & 0xFF, b = c0 >> 16 & 0xFF;
    const int dr = (int)(c1 & 0xFF) - r, dg = (int)(c1 >> 8 & 0xFF) - g, db = (int)(c1 >> 16 & 0xFF) - b;
    int err = dx + dy, steps = dx > -dy ? dx : -dy;
    if (!steps) steps = 1;
    if (F->end - F->top <= steps + 1 + (int)(sizeof(FrontTri) / 4)) return 0;
    u32* rp = F->top;
    for (int i = 0;; i++) {
        if (x0 >= 0 && x0 < F->w && y0 >= F->y0 && y0 < F->y1) {
            u32* const m = &F->left[y0 * FRONT_STRIDE + (x0 >> 5)];
            if (*m >> (x0 & 31) & 1) {
                const u32 q = (u32)((r + dr * i / steps) >> 3 | ((g + dg * i / steps) >> 3) << 5 |
                                    ((b + db * i / steps) >> 3) << 10);
                if (semi) {
                    *rp++ = q << 17 | (u32)y0 << 9 | (u32)x0;
                } else {
                    F->dst[y0 * VRAM_W + x0] = (u16)q | F->mask;
                    *m ^= 1u << (x0 & 31);
                }
            }
        }
        if (x0 == x1 && y0 == y1) break;
        const int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
    if (rp > F->top) {
        FrontTri T;
        memset(&T, 0, sizeof T);
        T.semi = 1;
        T.tpage = (u16)(state >> 20);
        T.fn = front_points;
        front_put(F, &T, rp);
    }
    return 1;
}

/* what nothing opaque covers */
static void front_fill(const Front* F, u16 colour) {
    const u32 two = colour | (u32)colour << 16;
    for (int y = F->y0; y < F->y1; y++) {
        const u32* const m = F->left + y * FRONT_STRIDE;
        for (int x = 0; x < F->w; x += 32) {
            u32 open = m[x >> 5];
            if (F->w - x < 32) open &= ~0u >> (32 - (F->w - x));
            u16* d = F->dst + y * VRAM_W + x;
            if (open == ~0u) {
                for (int i = 0; i < 16; i += 4) {
                    ((u32*)d)[i] = two;
                    ((u32*)d)[i + 1] = two;
                    ((u32*)d)[i + 2] = two;
                    ((u32*)d)[i + 3] = two;
                }
                continue;
            }
            while (open) { /* run by run, as front_bits */
                const u32 lo = open & -open, up = open + lo, hi = up & ~open;
                const int from = front_bit(lo);
                int n = (hi ? front_bit(hi & -hi) : 32) - from;
                u16* q = d + from;
                open &= up;
                if ((uintptr_t)q & 2) *q++ = colour, n--;
                for (; n >= 2; n -= 2, q += 2) *(u32*)q = two;
                if (n) *q = colour;
            }
        }
    }
}

// ---- lists -----------------------------------------------------------------

/* words in a primitive's packet, from its command */
static inline int front_words(u32 code) {
    const int textured = (code & TEXTURED) != 0, gouraud = (code & GOURAUD) != 0;
    if (code < 0x40) return (code & EXTRA_VERTEX ? 4 : 3) * (1 + textured + gouraud) + !gouraud;
    if (code < 0x60) return 3 + gouraud;
    return 2 + textured + !(code >> 3 & 3);
}

/* the bands a primitive's rows are in, with the state it is sent in now */
static inline u32 front_bands(const u32* w) {
    const SoftState* const S = &st_c[soft_core()];
    const u32 code = *w >> 24;
    /* (a corner's row is over its column: which is the highest shows before the
     * row is taken out) */
    int y0 = (int)(w[1] << 5), y1 = y0;
#define FRONT_ROW(at)                                                          \
    {                                                                          \
        const int y = (int)(w[at] << 5);                                       \
        if (y < y0) y0 = y;                                                    \
        if (y > y1) y1 = y;                                                    \
    }
    int more = S->oy - S->area_y0;
    if (code < 0x40) {
        const int step = 1 + (code >> 2 & 1) + (code >> 4 & 1);
        FRONT_ROW(1 + step)
        FRONT_ROW(1 + 2 * step)
        if (code & EXTRA_VERTEX) FRONT_ROW(1 + 3 * step)
    } else if (code < 0x60) {
        FRONT_ROW(2 + (code >> 4 & 1))
        more++;
    } else {
        more += front_size(w).h;
    }
#undef FRONT_ROW
    y0 = front_max((y0 >> 21) + S->oy - S->area_y0, 0);
    y1 = front_min((y1 >> 21) + more, front_min(S->area_y1 - S->area_y0 + 1, FRONT_H));
    return y0 < y1 ? (2u << ((y1 - 1) / FRONT_BAND)) - (1u << (y0 / FRONT_BAND)) : 0;
}

/* The list is to be drawn into the draw area as it is now. The arena: the one
 * this worker draws with (below). 0: it is no list for it: draw it in order.
 * Either way Draw_FrontWritten comes after it. */
int Draw_FrontBegin(FrontList* q, u32* arena) {
    const SoftState* const S = &st_c[soft_core()];
    q->w = S->x1 - S->x0 + 1;
    q->h = S->area_y1 - S->area_y0 + 1;
    if (q->w <= 0 || q->w > FRONT_W || q->h <= 0 || q->h > FRONT_H || S->x1 >= VRAM_W || S->area_y1 >= VRAM_H ||
        S->mask_check || !front_left || !front_slots)
        return 0;
    q->dst = vram + S->area_y0 * VRAM_W + S->x0;
    q->ox = S->ox - S->x0;
    q->oy = S->oy - S->area_y0;
    q->sets = (u16)S->mask_or;
    q->number = ++((FrontKept*)arena)->lists;
    return 1;
}
/* Draws the list's rows y0 .. y1 - 1 (whole bands), on any core. The arena is
 * this core's own, zeroes at first, and is passed again as it was left. 0: it
 * is full: then these rows are to be drawn in order, after their fill. What
 * was drawn here by then does no harm: each such pixel is an opaque
 * primitive's that comes again, over anything that saw it. */
int Draw_FrontRows(const FrontList* q, int y0, int y1, u32* arena, u32 arena_words) {
    Front* const F = &front_c[soft_core()];
    if (arena_words < 2 * sizeof(FrontKept) / 4) return 0;
    F->left = front_left;
    F->dst = q->dst;
    F->w = q->w;
    F->y0 = y0;
    F->y1 = y1;
    F->ox = q->ox;
    F->oy = q->oy;
    F->number = q->number;
    F->kept = (FrontKept*)arena;
    arena += sizeof(FrontKept) / 4;
    F->top = arena;
    F->end = (u32*)F->kept + arena_words;
    F->safe = F->end - (y1 - y0) * (q->w / 2 + 2) - sizeof(FrontTri) / 4;
    if (y0 >= y1) return 1;
    for (u32 *m = F->left + y0 * FRONT_STRIDE, *e = F->left + y1 * FRONT_STRIDE; m < e; m++) *m = ~0u;

    const u32 bands = (2u << ((y1 - 1) / FRONT_BAND)) - (1u << (y0 / FRONT_BAND));
    /* (front_slow draws with soft_raster.inc.c's state, this core's) */
    const u16 tpage = cur_tpage;
    const TexWindow window = tw;
    SoftState* const S = &st_c[soft_core()];
    const int mask_or = S->mask_or, mask_check = S->mask_check;
    S->mask_or = F->mask = q->sets;
    S->mask_check = 0;
    F->masked = q->sets ? FRONT_MASKED : 0;
    int ok = 1;
    for (const FrontPrim* p = q->prim + q->n - 1; ok && p >= q->prim; p--) {
        if (!(p->bands & bands)) continue;
        const u32 at = p->at & q->mask;
        const u32* c = q->words + at;
        const u32 code = *c >> 24;
        u32 whole[16];
        if (at + 12 > q->mask) { /* (it may go around the ring's end) */
            for (int i = 0; i < front_words(code); i++) whole[i] = q->words[(at + i) & q->mask];
            c = whole;
        }
        if (code >= 0x40) ok = code < 0x60 ? front_line(F, c, p->state) : front_rect(F, c, p->state);
        else if (!(code & TEXTURED)) ok = front_poly_plain(F, c, p->state);
        else ok = code & GOURAUD ? front_poly_lit(F, c, p->state) : front_poly_flat(F, c, p->state);
    }
    if (ok && q->fill) front_fill(F, q->colour);
    while (ok && F->top > arena) {
        FrontTri* const T = (FrontTri*)F->top - 1;
        const u32* const end = (const u32*)T;
        F->top = (u32*)end - T->n;
        if (T->textured && T->fn != front_slow && T->fn != front_flat15_half) /* (it may have another place now) */
            T->pal = T->tpage >> 7 & 3 ? (const u16*)front_pal8(F, T->clut, T->light)->pixel : front_pal(F, T->clut, T->light)->pixel;
        T->fn(F, T, F->top, end);
    }
    cur_tpage = tpage;
    tw = window;
    S->mask_or = mask_or;
    S->mask_check = mask_check;
    return ok;
}

/* the bits' memory: before the game starts, from the internal RAM (not the slow
 * part of it), or else from PSRAM */
int Draw_FrontInit(void) {
    if (front_left) return 1;
#ifdef ESP_PLATFORM
    front_left = fast_alloc(FRONT_STRIDE * FRONT_H * 4, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!front_left) front_left = heap_caps_malloc(FRONT_STRIDE * FRONT_H * 4, MALLOC_CAP_SPIRAM);
#else
    static u32 bits[FRONT_STRIDE * FRONT_H];
    front_left = bits;
#endif
    return front_left != NULL;
}
/* (heap memory of this run, for save states and the end, as the palettes') */
void** Draw_FrontSlot(void) { return (void**)&front_left; }
/* (as often as one likes; it can be taken again) */
void Draw_FrontFree(void) {
#ifdef ESP_PLATFORM
    free(front_left);
#endif
    front_left = NULL;
}
