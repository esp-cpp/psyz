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
// mask bit neither tested nor set. The shell takes care of the first two
// (rt_gpu.c).
//
// Rows are independent: two cores can draw different rows of a list at the same
// time (Draw_FrontRows), each with an arena of its own; of VRAM and of the bits
// they write only their own rows. All else they share is only read by then, but
// for a flag that both can only set (psyz_fb_texture_seen); with SOFT_CLUT_CACHE
// a core also takes that cache's memory at its first use.
// To save each a look at what is not in its rows, a primitive can come with the
// bands (of FRONT_BAND rows) that it is in.
//
// Coordinates here count from the draw area's corner.

#define FRONT_W 320 /* the largest area; anything else is drawn in order */
#define FRONT_H 256
#define FRONT_STRIDE (FRONT_W / 32)
#define FRONT_BAND 16

typedef struct {
    u32 at;    // where its first word is in the list's buffer
    u32 state; // the drawing state it was sent with: GP0 E2, and E1 << 20
    u32 bands; // a bit each (front_bands), or ~0
} FrontPrim;

typedef struct {
    const u32* words; // the packets, in a ring of mask + 1 words
    u32 mask;
    const FrontPrim* prim;
    int n;
    int fill;   // before the list the whole area is filled with this colour
    u16 colour;
    /* what Draw_FrontBegin adds */
    u16* dst;   // the area's corner in VRAM
    int w, h;   // its columns and rows
    int ox, oy; // the drawing offset from there
    u32 number;
} FrontList;

/* a run of pixels: where (row << 10 | column) and how many (<< 18) */
#define RUN(at, n) ((u32)(at) + ((u32)(n) << 18))
#define RUN_AT(r) ((r) & 0x3FFFF)
#define RUN_N(r) ((int)((r) >> 18))

/* A palette with the light of a flat primitive in it, or as it is (0x808080).
 * They stay from list to list; in each the first use looks whether VRAM still
 * has the same one. */
typedef struct {
    u32 clut, light; // light: with bit 24 set (0: nothing here yet)
    u32 list;        // the last list it was looked at in
    u32 was[8];      // what was in VRAM
    u16 pixel[16];
    u8 zero; // it has an entry that is not drawn
    u8 stp;  // its entries blend: 0 none, 1 all, 2 some
    u8 black; // a pixel to draw is 0, too, as those that are not: only the texel tells
    u8 r, g, b; // as it is: the most of each colour
} FrontPal;
#define FRONT_PALS 256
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
    FrontFn fn;
    int n; // blended: so many runs are before this in the arena
} FrontTri;

typedef struct Front {
    u32* left; // the bits: 1 where nothing opaque is yet
    u16* dst;  // the area's corner in VRAM
    int w, y0, y1; // columns; the rows to draw
    int ox, oy;
    u32 number;    // the list's
    FrontKept* kept;
    u32 *top, *end; // the arena: blended primitives, the last one of the list first
    u32* safe;      // up to here there is room for any one's runs
} Front;
static Front front_c[2];
static u32* front_left; /* for both cores */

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

/* a row that goes over more than one word of the bits (from q on) */
static inline __attribute__((always_inline)) u32* front_wide(u32* q, u32 row, u32 l, u32 r, u32* rp, const u32 mark) {
    u32 words = (r - 1) / 32 - l / 32;
    u32 bits = ~0u << (l & 31), from = row + l;
    u32 at = ~0u; /* all is open from here to where the loop is (~0: nothing is) */
    for (;;) {
        const u32 was = *q, open = bits & was;
        if (open == bits) {
            *q = was ^ (open & mark);
            if (at == ~0u) at = from;
        } else {
            if (at != ~0u) *rp++ = RUN(at, from - at);
            at = ~0u;
            if (open) {
                *q = was ^ (open & mark);
                rp = front_bits(rp, open, from & ~31);
            }
        }
        if (!words) break;
        from = (from | 31) + 1;
        if (!mark && at != ~0u) {
            *rp++ = RUN(at, from - at);
            at = ~0u;
        }
        q++;
        bits = --words ? ~0u : ~0u >> (-r & 31);
    }
    if (at != ~0u) *rp++ = RUN(at, row + r - at);
    return rp;
}

/* The runs that are left of a triangle's rows. mark: ~0 to take their pixels
 * (all of them will be drawn), else 0; then no run goes over a word's end.
 * clip: there are columns outside the area. */
static __attribute__((noinline)) u32* front_walk(const Front* F, const FrontEdges* e, u32* rp, const u32 mark, const int clip) {
    int y = e->y0, xl = e->x[0], xr = e->x[1], dl = e->dx[0], dr = e->dx[1];
    int stop = e->ty < e->y1 ? e->ty : e->y1;
    u32* m = F->left + y * FRONT_STRIDE;
    u32 row = (u32)y << 10;
rows:
    do {
        int l = xl >> 19, r = xr >> 19;
        xl += dl;
        xr += dr;
        if (clip) {
            l = l < 0 ? 0 : l;
            r = r > F->w ? F->w : r;
        }
        if (l < r) {
            u32* const q = (u32*)((u8*)m + (l >> 3 & ~3));
            if ((u32)(l ^ (r - 1)) >> 5) {
                rp = front_wide(q, row, (u32)l, (u32)r, rp, mark);
            } else {
                const u32 bits = (~0u << (l & 31)) & (~0u >> (-r & 31)), was = *q, open = bits & was;
                if (open) {
                    *q = was ^ (open & mark);
                    if (open == bits) *rp++ = RUN(row + l, r - l);
                    else rp = front_bits(rp, open, row + (l & ~31));
                }
            }
        }
        m += FRONT_STRIDE;
        row += 1024;
    } while (row < (u32)stop << 10);
    if (stop < e->y1) { /* the corner in the middle */
        stop = e->y1;
        if (e->s) xr = e->turn_x, dr = e->turn_dx;
        else xl = e->turn_x, dl = e->turn_dx;
        goto rows;
    }
    return rp;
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
// colour is in a palette), 256 to a row. A pixel is some five instructions
// shorter than from VRAM, and its row of texels is no more cache lines, as
// VRAM's lines have the next textures in them, too. The shell has the pages
// made as it collects a list (Draw_FrontPage), so that drawing only reads
// them, and says what else writes to VRAM (Draw_FrontWritten).

#define FRONT_PAGE 0x10000
static u8* front_texels;
static int front_slots;
static const u8* front_page[32]; /* by texture page: where it is, or NULL */
static u8 front_valid[32];       /* its 8 blocks of 32 rows that are what VRAM has */
static u8 front_slot[32];        /* by slot: whose page is there (+ 1) */
static u32 front_used[32];       /* ... and the last list that wanted it */

/* memory for the pages, and nothing in them */
void Draw_FrontTexels(void* memory, int pages) {
    front_texels = (u8*)memory;
    front_slots = pages < 32 ? pages : 32;
    memset(front_page, 0, sizeof front_page);
    memset(front_valid, 0, sizeof front_valid);
    memset(front_slot, 0, sizeof front_slot);
}
/* whether a palette of so many colours has something in there */
static inline int front_over(unsigned clut, int colours, int x, int y, int w, int h) {
    const int px = (int)(clut & 0x3F) * 16, py = (int)(clut >> 6 & 0x1FF);
    return (unsigned)(py - y) < (unsigned)h && px < x + w && px + colours > x;
}
/* the palettes soft_raster.inc.c keeps */
static void front_forget_palettes(void) {
    GEN_BUMP(mclut_gen);
    clut_cache_flush();
}
/* all of VRAM may have changed */
void Draw_FrontForget(void) {
    memset(front_valid, 0, sizeof front_valid);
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
            if (clut_cache_key_c[c][i] != 0xFFFF) kept |= front_over(clut_cache_key_c[c][i], 256, x, y, w, h);
#endif
    }
    if (kept) front_forget_palettes();
}
/* ... and what is made of VRAM's textures follows it, too */
void Draw_FrontWritten(int x, int y, int w, int h) {
    if (w <= 0 || h <= 0) return;
    Draw_PalettesWritten(x, y, w, h);
    if (x + w > VRAM_W || y + h > VRAM_H) { /* (it goes on at the other side) */
        Draw_FrontForget();
        return;
    }
    const u32 blocks = (2u << ((y + h - 1) >> 5)) - (1u << (y >> 5)); /* (16 of them down VRAM) */
    for (int c = x >> 6; c <= (x + w - 1) >> 6; c++) {
        front_valid[c] &= (u8)~blocks;
        front_valid[c + 16] &= (u8)~(blocks >> 8);
    }
}
static __attribute__((noinline)) void front_unpack(int page, int block, u8* to) {
    const u32* from = (const u32*)(vram + ((page >> 4) * 256 + block * 32) * VRAM_W + (page & 15) * 64);
    u32* q = (u32*)(to + block * 32 * 256);
    for (int y = 0; y < 32; y++, from += VRAM_W / 2) {
        for (int k = 0; k < 32; k++) {
            const u32 t = from[k];
            u32 a = t & 0xFFFF, b = t >> 16;
            a = (a | a << 8) & 0xFF00FF;
            b = (b | b << 8) & 0xFF00FF;
            *q++ = ((a | a << 4) & 0xF0F0F0F) << 1;
            *q++ = ((b | b << 4) & 0xF0F0F0F) << 1;
        }
    }
}
/* A primitive of list number `list` has this texture page. 0: all pages are
 * this list's already: draw what there is of it first. */
int Draw_FrontPage(int tpage, u32 list) {
    const int page = tpage & 31;
    if (tpage >> 7 & 3) return 1; /* (read from VRAM) */
    if (!front_page[page]) {
        int s = 0;
        for (int i = 1; i < front_slots; i++)
            if (!front_slot[s] ? 0 : !front_slot[i] || (s32)(front_used[i] - front_used[s]) < 0) s = i;
        if (front_slot[s]) {
            if (front_used[s] == list) return 0;
            front_page[front_slot[s] - 1] = NULL;
        }
        front_slot[s] = (u8)(page + 1);
        front_page[page] = front_texels + s * FRONT_PAGE;
        front_valid[page] = 0;
    }
    u8* const to = front_texels + (front_page[page] - front_texels);
    front_used[(to - front_texels) / FRONT_PAGE] = list;
    if (front_valid[page] == 0xFF) return 1;
    for (int b = 0; b < 8; b++)
        if (!(front_valid[page] >> b & 1)) front_unpack(page, b, to);
    front_valid[page] = 0xFF;
    return 1;
}

// ---- pixels ----------------------------------------------------------------
//
// The loops for what lists are made of: 4-bit textures with flat light (in the
// palette already) or with light from the corners. The rest goes a pixel at a
// time (front_slow).

/* a texel's colour in a palette */
#define FRONT_TEXEL(ui, vi) (page[((vi) >> 24 << 8) + ((ui) >> 24)])
#define FRONT_COLOUR(pal, texel) (*(const u16*)((const u8*)(pal) + (texel)))

#define FRONT_RUN                                                              \
    const u32 run = *r++, at = RUN_AT(run), y = at >> 10;                      \
    int n = RUN_N(run);                                                        \
    u16* d = dst + at;                                                         \
    attr_t ui = T->u + at * ux + y * T->uy, vi = T->v + at * vx + y * T->vy;
#define FRONT_RUN_RGB                                                          \
    attr_t ri = T->r + at * rx + y * T->ry, gi = T->g + at * gx + y * T->gy,   \
           bi = T->b + at * bx + y * T->by;

/* the bits of a run without holes: drawn */
static inline __attribute__((always_inline)) void front_take(const Front* F, u32 run, u32 holes) {
    const u32 at = RUN_AT(run);
    const u32 bits = (~0u >> (32 - RUN_N(run))) << (at & 31);
    F->left[(at >> 10) * FRONT_STRIDE + ((at & 1023) >> 5)] ^= bits & ~holes;
}

/* flat light, all of the palette is drawn: two pixels a round, their loads
 * apart from what waits for them */
static void front_flat(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const attr_t ux = T->ux, vx = T->vx;
    do {
        FRONT_RUN
        if (n & 1) {
            *d++ = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));
            ui += ux;
            vi += vx;
            if (!--n) continue;
        }
        u16* const de = d + n;
        do {
            const u32 i0 = FRONT_TEXEL(ui, vi);
            ui += ux;
            vi += vx;
            const u32 i1 = FRONT_TEXEL(ui, vi);
            ui += ux;
            vi += vx;
            const u16 p0 = FRONT_COLOUR(pal, i0), p1 = FRONT_COLOUR(pal, i1);
            d[0] = p0;
            d[1] = p1;
        } while ((d += 2) < de);
    } while (r < end);
}

/* flat light with holes, and with a texture window (win) */
static inline __attribute__((always_inline)) void front_holes_body(const Front* F, const FrontTri* T, const u32* r,
                                                                   const u32* end, const int win) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const attr_t ux = T->ux, vx = T->vx;
    /* the window on the planes' top byte */
    const u32 e2 = T->state, mu = (e2 & 31) << 27, mv = (e2 >> 5 & 31) << 27;
    const u32 ou = (e2 >> 10 & 31) << 27 & mu, ov = (e2 >> 15 & 31) << 27 & mv;
    do {
        FRONT_RUN
        u32 holes = 0, bit = 1u << (at & 31);
        const u16* const de = d + n;
        do {
            const u32 un = win ? (ui & ~mu) | ou : ui, vn = win ? (vi & ~mv) | ov : vi;
            const u32 p = FRONT_COLOUR(pal, FRONT_TEXEL(un, vn));
            ui += ux;
            vi += vx;
            if (p) *d = (u16)p;
            else holes |= bit;
            bit <<= 1;
        } while (++d < de);
        front_take(F, run, holes);
    } while (r < end);
}
static void front_flat_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_holes_body(F, T, r, end, 0); }
static void front_flat_window(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_holes_body(F, T, r, end, 1); }

/* a texel's three products with the light, each in its place << 7 (the bits
 * below it cut off): together a pixel. clamp: they can be more than 31. */
static inline __attribute__((always_inline)) u32 front_lit(u32 t, attr_t ri, attr_t gi, attr_t bi, const int clamp) {
    u32 p = (t & 0x1F) * (ri >> 24), q = (t & 0x3E0) * (gi >> 24), s = (t & 0x7C00) * (bi >> 24);
    if (clamp) {
        if (p > 0xFFF) p = 0xF80;
        if (q > 0x1FFFF) q = 0x1F000;
        if (s > 0x3FFFFF) s = 0x3E0000;
    }
    return ((p & 0xF80) | (q & 0x1F000) | (s & 0x3E0000)) >> 7;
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

static inline __attribute__((always_inline)) void front_flat_blend(const Front* F, const FrontTri* T, const u32* r,
                                                                   const u32* end, const int abr) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const attr_t ux = T->ux, vx = T->vx;
    do {
        FRONT_RUN
        const u16* const de = d + n;
        do {
            const u32 p = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));
            ui += ux;
            vi += vx;
            if (p) *d = (u16)front_blend(*d, p, abr);
        } while (++d < de);
    } while (r < end);
}
static void front_flat_blend0(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_blend(F, T, r, end, 0); }
static void front_flat_blend1(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_blend(F, T, r, end, 1); }
static void front_flat_blend2(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_flat_blend(F, T, r, end, 2); }

/* light from the corners: all of the palette is drawn; with holes; all of it
 * blended half and half */
enum { RGB_SOLID, RGB_HOLES, RGB_BLEND0 };
static inline __attribute__((always_inline)) void front_rgb_body(const Front* F, const FrontTri* T, const u32* r,
                                                                 const u32* end, const int kind) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const attr_t ux = T->ux, vx = T->vx, rx = T->rx, gx = T->gx, bx = T->bx;
    const u32 top = T->top;
    do {
        FRONT_RUN
        FRONT_RUN_RGB
        u32 holes = 0, bit = kind == RGB_HOLES ? 1u << (at & 31) : 0;
        const u16* const de = d + n;
        do {
            const u32 t = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));
            ui += ux;
            vi += vx;
            if (kind != RGB_HOLES || t) {
                const u32 p = front_lit(t, ri, gi, bi, 0);
                *d = (u16)(kind == RGB_BLEND0 ? front_blend(*d, p, 0) : p | top);
            } else {
                holes |= bit;
            }
            bit <<= 1;
            ri += rx;
            gi += gx;
            bi += bx;
        } while (++d < de);
        if (kind == RGB_HOLES) front_take(F, run, holes);
    } while (r < end);
}
static void front_rgb(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_rgb_body(F, T, r, end, RGB_SOLID); }
static void front_rgb_holes(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_rgb_body(F, T, r, end, RGB_HOLES); }
static void front_rgb_blend0(const Front* F, const FrontTri* T, const u32* r, const u32* end) { front_rgb_body(F, T, r, end, RGB_BLEND0); }

/* light from the corners that makes a colour more than 31 somewhere, or a
 * palette with the top bit in some of its colours: any of the three above */
static void front_rgb_clamp(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    u16* const dst = F->dst;
    const u8* const page = T->page;
    const u16* const pal = T->pal;
    const attr_t ux = T->ux, vx = T->vx, rx = T->rx, gx = T->gx, bx = T->bx;
    const int semi = T->semi;
    do {
        FRONT_RUN
        FRONT_RUN_RGB
        u32 holes = 0, bit = 1u << (at & 31);
        const u16* const de = d + n;
        do {
            const u32 t = FRONT_COLOUR(pal, FRONT_TEXEL(ui, vi));
            ui += ux;
            vi += vx;
            if (t) {
                const u32 q = front_lit(t, ri, gi, bi, 1);
                *d = (u16)(semi ? front_blend(*d, q, 0) : q | (t & 0x8000));
            } else {
                holes |= bit;
            }
            bit <<= 1;
            ri += rx;
            gi += gx;
            bi += bx;
        } while (++d < de);
        if (!semi) front_take(F, run, holes);
    } while (r < end);
}

/* no texture: the light's colour, over what is there; half of it or all of it
 * added */
static void front_plain(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    u16* const dst = F->dst;
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    do {
        const u32 run = *r++, at = RUN_AT(run), y = at >> 10;
        u16* d = dst + at;
        const u16* const de = d + RUN_N(run);
        FRONT_RUN_RGB
        do {
            *d = (u16)(ri >> 27 | (gi >> 27) << 5 | (bi >> 27) << 10);
            ri += rx;
            gi += gx;
            bi += bx;
        } while (++d < de);
    } while (r < end);
}
static void front_plain_blend(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    u16* const dst = F->dst;
    const attr_t rx = T->rx, gx = T->gx, bx = T->bx;
    const int add = T->tpage >> 5 & 1;
    do {
        const u32 run = *r++, at = RUN_AT(run), y = at >> 10;
        u16* d = dst + at;
        const u16* const de = d + RUN_N(run);
        FRONT_RUN_RGB
        do {
            const u32 p = ri >> 27 | (gi >> 27) << 5 | (bi >> 27) << 10;
            *d = (u16)((add ? front_blend(*d, p, 1) : front_blend(*d, p, 0)) & 0x7FFF);
            ri += rx;
            gi += gx;
            bi += bx;
        } while (++d < de);
    } while (r < end);
}

/* everything else: any texture or none, any blending, the pixels put_texel's
 * and put_flat's */
static void front_slow(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    Tex t;
    if (T->textured) {
        Draw_SetTextureWindowE2(T->state & 0xFFFFF);
        t = tex_from(T->tpage, T->clut);
    }
    u16* const dst = F->dst;
    const int semi = T->semi, abr = (T->tpage >> 5) & 3;
    const attr_t ux = T->ux, vx = T->vx, rx = T->rx, gx = T->gx, bx = T->bx;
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

/* a line's points: where they are (row << 9 | column) and their colour << 17 */
static void front_points(const Front* F, const FrontTri* T, const u32* r, const u32* end) {
    const int abr = (T->tpage >> 5) & 3;
    do {
        const u32 q = *r++;
        u16* const d = F->dst + (q >> 9 & 0xFF) * VRAM_W + (q & 0x1FF);
        *d = blend5551(*d, q >> 17 & 0x1F, q >> 22 & 0x1F, q >> 27, abr);
    } while (r < end);
}

// ---- primitives ------------------------------------------------------------

static __attribute__((noinline)) void front_pal_make(FrontPal* p, const u32* from, u32 clut, u32 light) {
    const int r = light & 0xFF, g = light >> 8 & 0xFF, b = light >> 16 & 0xFF;
    int zero = 0, stp = 0, plain = 0, black = 0;
    p->clut = clut;
    p->light = light | 1u << 24;
    for (int i = 0; i < 8; i++) p->was[i] = from[i];
    const u16* const c = (const u16*)p->was;
    if (light == 0x808080) {
        int mr = 0, mg = 0, mb = 0;
        for (int i = 0; i < 16; i++) {
            const int t = c[i];
            p->pixel[i] = (u16)t;
            if (!t) zero = 1;
            else if (t & 0x8000) stp = 1;
            else plain = 1;
            if ((t & 0x1F) > mr) mr = t & 0x1F;
            if ((t >> 5 & 0x1F) > mg) mg = t >> 5 & 0x1F;
            if ((t >> 10 & 0x1F) > mb) mb = t >> 10 & 0x1F;
        }
        p->r = (u8)mr;
        p->g = (u8)mg;
        p->b = (u8)mb;
    } else {
        for (int i = 0; i < 16; i++) {
            const int t = c[i];
            u32 q = 0;
            if (t) {
                q = (u32)(mod5(t & 0x1F, r) | mod5(t >> 5 & 0x1F, g) << 5 | mod5(t >> 10 & 0x1F, b) << 10 | (t & 0x8000));
                if (t & 0x8000) stp = 1;
                else plain = 1;
                if (!q) black = 1;
            } else {
                zero = 1;
            }
            p->pixel[i] = (u16)q;
        }
    }
    p->zero = (u8)zero;
    p->stp = (u8)(stp ? 1 + plain : 0);
    p->black = (u8)black;
}
static __attribute__((noinline)) const FrontPal* front_pal_look(Front* F, FrontPal* p, u32 clut, u32 light) {
    const u32* const from = (const u32*)(vram + (clut >> 6 & 0x1FF) * VRAM_W + (clut & 0x3F) * 16);
    int same = p->clut == clut && p->light == (light | 1u << 24);
    for (int i = 0; same && i < 8; i++) same = p->was[i] == from[i];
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

/* Which loop draws it. brightest: the most of each colour of the light, for
 * light from the corners. */
static void front_choose(Front* F, FrontTri* T, int gouraud, u32 brightest) {
    const int abr = T->tpage >> 5 & 3;
    T->fn = front_slow;
    T->solid = !(T->textured | T->semi);
    if (!T->textured) {
        if (!T->semi) T->fn = front_plain;
        else if (abr < 2) T->fn = front_plain_blend;
        return;
    }
    if (T->tpage >> 7 & 3) return;
    const FrontPal* const p = front_pal(F, T->clut, T->light);
    const int win = (T->state & 0xFFFFF) != 0;
    T->pal = p->pixel;
    if (T->semi && !p->stp) T->semi = 0;
    if (p->black && (p->zero || win)) return; /* (front_flat_window looks for holes in any case) */
    if (gouraud) {
        /* (t * light) >> 7 is at most 31 below 4096 */
        const int clamp = p->r * (brightest & 0xFF) > 4095 || p->g * (brightest >> 8 & 0xFF) > 4095 ||
                          p->b * (brightest >> 16) > 4095;
        if (win || (T->semi && (abr || p->stp == 2))) return;
        T->top = p->stp ? 0x8000 : 0;
        T->fn = clamp || p->stp == 2 || (T->semi && p->zero) ? front_rgb_clamp
                : T->semi                                    ? front_rgb_blend0
                : p->zero                                    ? front_rgb_holes
                                                             : front_rgb;
        T->solid = T->fn == front_rgb;
    } else if (T->semi) {
        if (win || abr > 2 || p->stp == 2) return;
        T->fn = abr == 0 ? front_flat_blend0 : abr == 1 ? front_flat_blend1 : front_flat_blend2;
    } else {
        T->fn = win ? front_flat_window : p->zero ? front_flat_holes : front_flat;
        T->solid = T->fn == front_flat;
    }
}

/* the runs up to rp: drawn now, or kept with what draws them */
static inline __attribute__((always_inline)) void front_put(Front* F, FrontTri* T, const u32* rp) {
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

/* One triangle of a polygon: corners a, b, c, in the packet's order (which
 * matters where the planes start). 0: no room. */
static inline __attribute__((always_inline)) int front_tri(Front* F, FrontTri* T, const u32* w, const int step,
                                                           const int gouraud, const int clip, const int* X,
                                                           const int* Y, const int a, const int b, const int c) {
    /* top to bottom */
    int t = a, m = b, u = c, q;
    if (Y[u] < Y[m]) { q = m; m = u; u = q; }
    if (Y[m] < Y[t]) { q = t; t = m; m = q; }
    if (Y[u] < Y[m]) { q = m; m = u; u = q; }
    const int xt = X[t], yt = Y[t], ym = Y[m], yu = Y[u];
    const int xtm = X[m] - xt, xmu = X[u] - X[m], ytm = ym - yt, ymu = yu - ym;
    const int det = xtm * ymu - xmu * ytm;
    if (det == 0) return 1;
    FrontEdges e;
    e.y0 = yt > F->y0 ? yt : F->y0;
    e.y1 = yu < F->y1 ? yu : F->y1;
    if (e.y0 >= e.y1) return 1;
    e.s = det > 0;
    {
        /* A row's columns go from the left edge's x, rounded up, to the right
         * one's: the console's 32.32 edges start just under the next column,
         * and so do these (all edges up to 1023 x 511 give the same rows). */
        const int dl = (xtm + xmu) * (1 << 19) / (ytm + ymu);
        e.x[e.s ^ 1] = FRONT_X(xt) + (e.y0 - yt) * dl;
        e.dx[e.s ^ 1] = dl;
        const int dw = ymu ? xmu * (1 << 19) / ymu : 0;
        if (e.y0 < ym) {
            const int du = xtm * (1 << 19) / ytm;
            e.x[e.s] = FRONT_X(xt) + (e.y0 - yt) * du;
            e.dx[e.s] = du;
            e.turn_x = FRONT_X(X[m]);
            e.turn_dx = dw;
            e.ty = ym;
        } else {
            e.x[e.s] = FRONT_X(X[m]) + (e.y0 - ym) * dw;
            e.dx[e.s] = dw;
            e.ty = e.y1;
        }
    }
    if (!front_room(F, e.y1 - e.y0, F->w)) return 0;
    const u32* const rp = front_walk(F, &e, F->top, T->solid ? ~0u : 0, clip);
    if (rp == F->top) return 1;

    /* the planes: raster_tri's gradients, from the leftmost corner */
    const int core = X[b] <= X[a] ? (X[c] <= X[b] ? c : b) : (X[c] < X[a] ? c : a);
    const attr_t xc = (attr_t)X[core], yc = (attr_t)Y[core];
    const u32 *const wt = w + t * step, *const wm = w + m * step, *const wu = w + u * step, *const wc = w + core * step;
#define FRONT_PLANE(p, at, shift)                                              \
    {                                                                          \
        const int f0 = wt[at] >> (shift) & 0xFF, f1 = wm[at] >> (shift) & 0xFF, f2 = wu[at] >> (shift) & 0xFF; \
        const int d0 = f1 - f0, d1 = f2 - f1;                                  \
        const attr_t dx = TRI_GRAD(d0 * ymu - d1 * ytm, det), dy = TRI_GRAD(xtm * d1 - xmu * d0, det); \
        T->p = ((((wc[at] >> (shift) & 0xFF) << 12) + 2048) << 12) - xc * dx - yc * dy; \
        T->p##x = dx;                                                          \
        T->p##y = dy - (dx << 10);                                             \
    }
    if (T->textured) {
        FRONT_PLANE(u, 2, 0)
        FRONT_PLANE(v, 2, 8)
    }
    if (gouraud) {
        FRONT_PLANE(r, 0, 0)
        FRONT_PLANE(g, 0, 8)
        FRONT_PLANE(b, 0, 16)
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
    const int n = 3 + (code >> 3 & 1), step = 1 + textured + gouraud;
    int X[4], Y[4];
    int x0 = 4096, y0 = 4096, x1 = -4096, y1 = -4096;
    const u32* corner = w + 1;
    const int ox = F->ox, oy = F->oy;
    int i = 0;
    do {
        const u32 xy = *corner;
        corner += step;
        const int x = ((int)(xy << 21) >> 21) + ox, y = ((int)(xy << 5) >> 21) + oy;
        X[i] = x;
        Y[i] = y;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    } while (++i < n);
    const int l = front_max(x0, 0), r = front_min(x1, F->w), top = front_max(y0, F->y0), end = front_min(y1, F->y1);
    if (l >= r || top >= end || !front_open(F, l, r, top, end)) return 1;

    FrontTri T;
    const int raw = textured && (code & 1), lit = gouraud && !raw;
    T.state = state;
    T.textured = (u8)textured;
    T.semi = (u8)(code >> 1 & 1);
    T.clut = (u16)(w[2] >> 16);
    T.tpage = (u16)(textured ? w[2 + step] >> 16 : state >> 20);
    T.page = front_page[T.tpage & 31];
    u32 brightest = 0;
    if (lit) {
        const u32 any = w[0] | w[step] | w[2 * step] | (n == 4 ? w[3 * step] : 0);
        if (any & 0x808080) { /* (31 * 127 >> 7 is less than 31) */
            for (i = 0; i < n * step; i += step) {
                const u32 c = w[i];
                if ((c & 0xFF) > (brightest & 0xFF)) brightest = (brightest & 0xFFFF00) | (c & 0xFF);
                if ((c & 0xFF00) > (brightest & 0xFF00)) brightest = (brightest & 0xFF00FF) | (c & 0xFF00);
                if ((c & 0xFF0000) > (brightest & 0xFF0000)) brightest = (brightest & 0xFFFF) | (c & 0xFF0000);
            }
        }
    }
    T.light = lit | raw ? 0x808080 : w[0] & 0xFFFFFF; /* (the palette's) */
    front_choose(F, &T, lit, brightest);
    if (!lit && (T.fn == front_slow || !textured)) front_same_light(&T);
    /* (the console refuses a triangle wider than 1023 or higher than 511) */
    const int huge = x1 - x0 > 1023 || y1 - y0 > 511, clip = x0 < 0 || x1 > F->w;
    i = n - 3;
    do {
        if (huge) {
            const int *x = X + i, *y = Y + i;
            if (front_max(x[0], front_max(x[1], x[2])) - front_min(x[0], front_min(x[1], x[2])) > 1023 ||
                front_max(y[0], front_max(y[1], y[2])) - front_min(y[0], front_min(y[1], y[2])) > 511)
                continue;
        }
        if (!front_tri(F, &T, w, step, lit, clip, X, Y, i, i + 1, i + 2)) return 0;
    } while (--i >= 0);
    return 1;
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
    T.light = (code & 1) && textured ? 0x808080 : w[0] & 0xFFFFFF;
    front_choose(F, &T, 0, 0);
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
    const u32* const rp = front_walk(F, &e, F->top, T.solid ? ~0u : 0, 0);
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
                    F->dst[y0 * VRAM_W + x0] = (u16)q;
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
            for (; open; open >>= 1, d++)
                if (open & 1) *d = colour;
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
        S->mask_check || S->mask_or || !front_left || !front_texels)
        return 0;
    q->dst = vram + S->area_y0 * VRAM_W + S->x0;
    q->ox = S->ox - S->x0;
    q->oy = S->oy - S->area_y0;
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
    const u16 tpage = cur_tpage;
    const TexWindow window = tw;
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
        if (T->textured && T->fn != front_slow) /* (it may have another place now) */
            T->pal = front_pal(F, T->clut, T->light)->pixel;
        T->fn(F, T, F->top, end);
    }
    cur_tpage = tpage;
    tw = window;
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
