/* Raster profiling counters, one block per core: two rasterizer workers run
 * at once, and a counter both cores bump per span bounces its cache line
 * between the two L1s. Each block is cache-line aligned. */
#ifndef PSYZ_PROF_H
#define PSYZ_PROF_H
typedef struct {
    unsigned rows, px, span_cy, texfrom_cy;
    unsigned cy[6], n[6];
    unsigned tri_off, tri_tiny, tri_ok, tri_huge;
    unsigned prim_by_code[8];
    unsigned retile_n, retile_cy; /* texture shadow regions (re)built */
    unsigned mip_tris[4];         /* textured triangles by mip level */
    /* textured spans by (clamp << 5 | bpp << 3 | gouraud << 2 | semi << 1 | modulate),
     * filled only when the rasterizer is built with SOFT_RASTER_PROF_SPANS */
    unsigned case_cy[64], case_px[64], case_rows[64];
    /* SOFT_RASTER_PROF_SPANS, the drawing loops: textured triangles' row
     * loops by case (index as above, bit 5 the 4bpp pre-modulated palette
     * loop instead of clamp), and the rest by slot (Draw_ProfReport) */
    unsigned case_n[64];
    unsigned slot_cy[16], slot_px[16], slot_n[16];
    unsigned slot_in[16], case_in[64]; /* instructions retired, beside the cycles */
    /* SOFT_RASTER_PROF_MISS: the core's L1 instruction, L1 data and L2
     * instruction cache misses, from the cache's own access counters */
    unsigned slot_im[16], slot_dm[16], slot_i2[16], case_im[64], case_dm[64], case_i2[64];
} __attribute__((aligned(64))) PsyzProf;
extern PsyzProf psyz_prof_c[2];
#endif
