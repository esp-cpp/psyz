#ifdef ESP_PLATFORM
#include "esp_memory_utils.h"
#endif
#include <psyz.h>
#ifdef ESP_PLATFORM
#include "esp_attr.h"
#define PSYZ_ESP_XRAM EXT_RAM_BSS_ATTR
#else
#define PSYZ_ESP_XRAM
#endif
#include <libgpu.h>
#include <psyz/log.h>
#include "../draw.h"
#include "../internal.h"

static u32 GPU_STATUS = 0;

typedef enum {
    // https://psx-spx.consoledev.net/graphicsprocessingunitgpu/#gpu-versions
    GPU_V0, // 1MB VRAM, retail
    GPU_V1, // 2MB VRAM, arcade
    GPU_V2, // 2MB VRAM, PSone
} GpuVersion;

struct Gpu {
    /* 0x00 */ const char* ver;
    /* 0x04 */ int (*addque)(
        int (*exec)(u_long p1, u_long p2), u_long p1, u_long p2);
    /* 0x08 */ int (*addque2)(
        int (*exec)(u_long p1, u_long p2), u_long p1, int len, u_long p2);
    /* 0x0C */ int (*clr)(RECT* rect, u32 color);
    /* 0x10 */ void (*ctl)(unsigned int);
    /* 0x14 */ int (*cwb)();
    /* 0x18 */ int (*cwc)(u_long p1, u_long p2);
    /* 0x1C */ int (*drs)(u_long p1, u_long p2);
    /* 0x20 */ int (*dws)(u_long p1, u_long p2);
    /* 0x24 */ int (*exeque)();
    /* 0x28 */ int (*getctl)(int);
    /* 0x2C */ void (*otc)(OT_TYPE* ot, s32 n);
    /* 0x30 */ int (*param)(int);
    /* 0x34 */ int (*reset)(int);
    /* 0x38 */ u_long (*status)(void);
    /* 0x3C */ int (*sync)(int mode);
};

u32 get_vram_wh(void);

static void GPU_clear_cache() { NOT_IMPLEMENTED; }

static void GPU_write_image() { NOT_IMPLEMENTED; }

static void GPU_read_image() { NOT_IMPLEMENTED; }

#ifdef ESP_PLATFORM
// queue_len gets overwritten by a still-unlocated wild DRAM writer on the
// NZ0 boot path; these canaries give a hardware watchpoint a quiet target
// (nothing legitimate ever writes them)
int psyz_queue_canary_lo;
static int queue_len = 0;
int psyz_queue_canary_hi;
#endif
#define QUEUE_CAP 0x4000
/* where the raster tasks have their stacks */
#ifndef PSYZ_RASTER_STACK
#define PSYZ_RASTER_STACK MALLOC_CAP_SPIRAM
#endif
#ifdef ESP_PLATFORM
/* The rasterizer runs on the other core (see Psyz_GpuWorkerStart): the game
 * fills one queue while the worker executes the other. Everything below that
 * touches queue_buf / queue_len is the FILL side and runs on the game core;
 * the worker only ever sees exec_buf / exec_len. */
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/idf_additions.h"
#include "esp_heap_caps.h"
#include "esp_cpu.h"
#ifdef ESP_PLATFORM
/* in the cart's arena (port/esp32_arena.c), bound at launch */
static u_long (*queue_bufs)[QUEUE_CAP];
static u_long* queue_buf;
size_t Psyz_GpuQueueBytes(void) { return 2 * QUEUE_CAP * sizeof(u_long); }
void Psyz_GpuBindQueues(void* p) {
    queue_bufs = (u_long(*)[QUEUE_CAP])p;
    queue_buf = p ? queue_bufs[0] : NULL;
    queue_len = 0;
}
#else
static u_long queue_bufs_storage[2][QUEUE_CAP];
static u_long (*queue_bufs)[QUEUE_CAP] = queue_bufs_storage;
static u_long* queue_buf = queue_bufs_storage[0];
#endif
static int fill_idx;
static u_long* exec_buf;
static int exec_len;
static volatile int raster_busy; /* workers still on the current batch */
static volatile int enqueue_in_progress;
static TaskHandle_t raster_task;  /* core 1: the top band, or the whole frame */
static TaskHandle_t raster_task0; /* core 0: the bottom band, when the game is idle */
static SemaphoreHandle_t raster_done;
static int exec_workers;          /* 1 or 2 for the batch in flight */
static int queue_has_move;        /* a VRAM-to-VRAM move or read: one worker only */
extern int psyz_fb_texture_seen;  /* soft_raster: a frame-buffer texture was sampled */
static int fb_texture_frames;     /* ... keep to one worker for a few frames */
unsigned psyz_prof_single_batches, psyz_prof_dual_batches;
static unsigned exec_us_c[2];     /* wall time of each worker's last run */
unsigned psyz_prof_exeq0_us;      /* the helper's time in bands, for the telemetry */
int psyz_raster_split_row;        /* telemetry: the helper's share of the bands (%) */
static int psyz_exec_queue(u_long* queue_buf, int queue_len, int y0, int y1);
extern unsigned short* g_RawVram;
static void psyz_launch(u_long* buf, int len, int workers);
static void psyz_lead_exec(u_long* queue_buf, int queue_len);
/* the drawing in bands: see psyz_lead_exec */
#define SEG_MAX 4096
#define SEG_SOLO 8          /* fewer primitives: the lead alone */
#define BAND_SHIFT 5        /* bands of 32 rows, a mask bit each */
#define HELPER_PRIO 4       /* below the mts threads (5) */
#define HELPER_BOOST_PRIO 6 /* above them, below the audio pump (7) */
typedef struct {
    int x0, y0, x1, y1; /* inclusive; empty when x0 > x1 */
} SegBox;
typedef struct {
    u_long e1, e5, e6;
    int ax0, ay0, ax1, ay1;
} SegState;
typedef struct {
    uint32_t off, bits; /* the command's word offset in the batch; its bands */
} SegEnt;
static SegEnt* seg_ent; /* SEG_MAX of them, from the heap at the worker's start */
static int seg_cnt, seg_prims;
static uint32_t seg_mask;  /* the bands the segment's entries touch */
static SegState seg_s0;    /* the drawing state it starts from */
/* VRAM the segment writes / reads (textures, CLUTs), as a few boxes: one
 * box around everything would join the textures to the frame buffer */
#define SEG_BOXES 8
typedef struct {
    int n;
    SegBox b[SEG_BOXES];
} SegBoxes;
static SegBoxes seg_wr, seg_rd;
static const u_long* seg_buf; /* the batch the entries are in */
static int seg_len;
/* what the commands parsed so far leave the rasterizer in (Draw_Reset's) */
static SegState ds = {0, 0, 0, 0, 0, VRAM_W - 1, VRAM_H - 1};
/* the hand-out: (generation << 16) | (bands left: [lo, hi) of seg_list) */
static volatile uint32_t seg_claim, seg_done;
static uint32_t seg_gen;
static uint8_t seg_list[32];
unsigned psyz_seg_count, psyz_seg_hazards, psyz_seg_self, psyz_seg_bands[2];
unsigned long long psyz_seg_wait_us;
static void psyz_helper_loop(void);
#ifdef PSYZ_SOFT_FRONT
/* Segments front to back: a platform whose shell has soft_front.inc.c in it
 * defines PSYZ_SOFT_FRONT, and asks for it with Psyz_GpuFront. */
#include "../platform/soft_front.h"
#ifdef FRONT_PACKED
#define FRONT_PAGES 0            /* (they are where there is room: front_pages_alloc) */
#else
#define FRONT_PAGES 22           /* MGS's textures are in pages 10 to 15 and 16 to 31 */
#endif
#ifndef FRONT_ARENA
#define FRONT_ARENA (1u << 16)   /* words: the lead's */
#endif
#ifndef HELPER_ARENA
#define HELPER_ARENA (1u << 14)  /* ... and the helper's, for a band at a time */
#endif
#define FRONT_MIN 16             /* fewer primitives are drawn in order ... */
#define FRONT_MIN_PX 1000        /* ... but for large blended sprites (text over the picture) */
/* A list goes over a piece several times: its opaque primitives, then its blended
 * ones. The rows are 2 KB apart in VRAM, which leaves the ESP32-P4's L2 cache room
 * for some 130 of them, less what textures and the game take: in larger pieces
 * the picture comes from PSRAM two to four times. */
#ifndef FRONT_PIECE
#define FRONT_PIECE 3            /* bands the lead takes at a time, at most */
#endif
static int front_want;           /* asked for */
static int front_on;             /* ... and done, in the batch the lead has */
static int front_stale = 1;      /* VRAM was written to without it knowing */
static u_char* front_mem;        /* from the heap at the worker's start: ... */
static u32* front_arena;         /* after the texture pages, the arenas (the helper's second) */
static FrontPrim* front_prim;    /* the segment's primitives, SEG_MAX */
static int seg_front;            /* the segment: its primitives are in front_prim */
static int front_fits, front_oy; /* the drawing state is one for it; the offset's rows */
static u32 front_seen;           /* the texture page (<< 16) and palette asked for last: fine (~0: none) */
#define FRONT_NO_PALETTE 0x8000FFFFu /* ... only the page is: no packet's palette (any 16 bits) makes this */
static int front_px;             /* of the segment's blended sprites */
static u32 front_list;           /* counts the segments */
static volatile u32 front_frame; /* ... and the pictures (Psyz_GpuFrameMark) */
static int front_now;            /* the bands being handed out are front_job's */
static FrontList front_job;
#define FRONT_UNIT 4             /* rows: a strip that does not fit an arena is halved down to these */
static uint8_t front_rest[(FRONT_H + FRONT_UNIT - 1) / FRONT_UNIT]; /* such that did not even so */
static uint32_t front_rests;     /* whether there are any */
unsigned psyz_front_count, psyz_front_prims, psyz_front_rest, psyz_front_split;
/* The game clears the draw area with a tile of its own before it sends a list.
 * Most of it is drawn over: the tile waits for the list, and fills what that
 * leaves (FrontList.fill). Whatever else looks at VRAM there, or writes to it,
 * has it drawn first. */
static struct {
    int on;
    SegBox a;
    u16 colour;
} front_bg;
unsigned psyz_front_bg_folded, psyz_front_bg_drawn;
static void front_bg_rows(const SegBox* a, int y0, int y1, u16 colour) {
    const u32 two = colour | (u32)colour << 16;
    for (int y = y0; y <= y1; y++) {
        u16* d = g_RawVram + y * VRAM_W + a->x0;
        int n = a->x1 - a->x0 + 1;
        if ((uintptr_t)d & 2) *d++ = colour, n--;
        for (; n >= 2; n -= 2, d += 2) *(u32*)d = two;
        if (n) *d = colour;
    }
}
/* (by the lead between lists, or by the game's thread while nothing is drawn) */
static void front_bg_draw(void) {
    if (!__atomic_exchange_n(&front_bg.on, 0, __ATOMIC_ACQ_REL)) return;
    psyz_front_bg_drawn++;
    front_bg_rows(&front_bg.a, front_bg.a.y0, front_bg.a.y1, front_bg.colour);
}
/* ... if it is where this is */
static void front_bg_near(int x, int y, int w, int h) {
    if (front_bg.on && x <= front_bg.a.x1 && x + w > front_bg.a.x0 && y <= front_bg.a.y1 && y + h > front_bg.a.y0) front_bg_draw();
}
/* something was copied to VRAM (nothing is being drawn) */
static void front_written(int x, int y, int w, int h) {
    if (!front_on) return; /* (it forgets all when it is turned on) */
    if (x < 0 || y < 0) Draw_FrontForget();
    else Draw_FrontWritten(x, y, w, h);
}
#endif
#ifdef PSYZ_BAND_CHECK
static void psyz_band_check(u_long* buf, int len);
static void psyz_band_check_free(void);
#endif
static void rec_append(const u_long* w, int n);
#include <stdio.h>
#include <string.h>
#else
static int queue_len = 0;
static u_long queue_buf[QUEUE_CAP];
#endif
#ifdef ESP_PLATFORM
/* rough phase timing: where does the frame actually go? */
unsigned psyz_prof_exeq_us, psyz_prof_load_us, psyz_prof_load_n;
#include "psyz_prof.h"
#endif
#ifdef ESP_PLATFORM
extern unsigned sotn_move_count, sotn_exeque_count;
#endif

#ifdef ESP_PLATFORM
/* Wait until the worker has finished the batch it holds (no-op without one).
 * Told again if that takes long: the task that launched it may have been stopped
 * between the flag and the notification (the lead ignores one too many). */
static void psyz_wait_raster(void) {
    while (raster_busy) {
        if (xSemaphoreTake(raster_done, pdMS_TO_TICKS(100)) != pdTRUE && raster_busy && raster_task) {
            xTaskNotifyGive(raster_task);
        }
    }
}

/* Hand the fill queue to the worker. Blocks only while the worker is still
 * busy with the previous batch. Without a worker, executes synchronously. */
int Psyz_GpuExeque() {
    if (queue_len == 0) {
        return 0;
    }
    if (!raster_task) {
#ifdef PSYZ_SOFT_FRONT
        front_stale = 1;
#endif
        psyz_exec_queue(queue_buf, queue_len, 0, VRAM_H - 1);
        queue_len = 0;
        return 0;
    }
    /* The vblank tick's poll (DrawSync(1)) may submit too, and it preempts
     * this thread on the same core: a submit it starts in the middle of ours
     * swapped the buffers twice and left the game filling the buffer being
     * drawn -- seen as the title screen's text and logo flickering. The
     * flag hands the tick off until the swap is published. */
    enqueue_in_progress = 1;
    psyz_wait_raster();
    {
        u_long* buf = queue_buf;
        const int len = queue_len;
        int workers;
        fill_idx ^= 1;
        queue_buf = queue_bufs[fill_idx];
        queue_len = 0;
        workers = raster_task0 ? 2 : 1;
        queue_has_move = 0;
        rec_append(buf, len);
        psyz_launch(buf, len, workers);
    }
    enqueue_in_progress = 0;
    return 0;
}

/* soft_raster's rendezvous before a primitive that samples the frame buffer:
 * nothing to wait for -- the lead orders such primitives in its segments */
void Psyz_GpuBarrier(void) {}

/* start the lead on a batch (workers 2: in bands with the helper; 1: alone,
 * as one worker); the caller has waited for the previous one */
static void psyz_launch(u_long* buf, int len, int workers) {
    exec_buf = buf;
    exec_len = len;
    exec_workers = (workers == 2 && raster_task0) ? 2 : 1;
    if (exec_workers == 1) {
        psyz_prof_single_batches++;
    }
    raster_busy = 1;
    xTaskNotifyGive(raster_task);
}

/* --- frame recording and replay benchmark ------------------------------
 * Every batch is copied into a record of the current frame (DG_SwapFrame
 * marks the frame boundary). The pause menu writes the last complete frame
 * next to its VRAM dump; at the next cart start that frame is replayed
 * through the workers before the game runs, so the rasterizer's speed is
 * measured on an identical scene from build to build. */
#define REC_WORDS (QUEUE_CAP * 2)
#define REC_BATCHES 8
#define REC_FRAMES 6 /* a ring: the last complete frames, oldest first in the dump */
typedef struct {
    int nb, total;
    int len[REC_BATCHES];
} RecHdr;
static u_long* rec_words[REC_FRAMES];
static RecHdr rec_hdr[REC_FRAMES];
static int rec_cur;
static void rec_append(const u_long* w, int n) {
#ifndef MGS_REPLAY_BENCH
    (void)w;
    (void)n;
    return; /* development build only (CONFIG_MGS_REPLAY_BENCH) */
#endif
    RecHdr* h = &rec_hdr[rec_cur];
    if (!rec_words[0]) {
        for (int i = 0; i < REC_FRAMES; i++) {
            rec_words[i] = heap_caps_malloc(REC_WORDS * sizeof(u_long), MALLOC_CAP_SPIRAM);
            if (!rec_words[i]) {
                rec_words[0] = NULL;
                return;
            }
        }
    }
    if (h->nb >= REC_BATCHES || h->total + n > REC_WORDS) {
        return;
    }
    memcpy(rec_words[rec_cur] + h->total, w, (size_t)n * sizeof(u_long));
    h->len[h->nb++] = n;
    h->total += n;
}
void Psyz_GpuFrameMark(void) {
    rec_cur = (rec_cur + 1) % REC_FRAMES;
    rec_hdr[rec_cur].nb = 0;
    rec_hdr[rec_cur].total = 0;
#ifdef PSYZ_SOFT_FRONT
    front_frame++;
#endif
}
/* file: int count, then per frame RecHdr + words; the newest frame last */
void Psyz_GpuDumpFrame(const char* path) {
    FILE* f;
    int count = 0;
    if (!rec_words[0]) {
        printf("[gpu] no recorded frame to dump (CONFIG_MGS_REPLAY_BENCH)\n");
        return;
    }
    f = fopen(path, "wb");
    if (!f) {
        printf("[gpu] cannot write %s\n", path);
        return;
    }
    for (int k = 1; k < REC_FRAMES; k++) {
        if (rec_hdr[(rec_cur + k) % REC_FRAMES].nb > 0) {
            count++;
        }
    }
    fwrite(&count, sizeof count, 1, f);
    for (int k = 1; k < REC_FRAMES; k++) {
        const int i = (rec_cur + k) % REC_FRAMES;
        if (rec_hdr[i].nb > 0) {
            fwrite(&rec_hdr[i], sizeof(RecHdr), 1, f);
            fwrite(rec_words[i], sizeof(u_long), (size_t)rec_hdr[i].total, f);
        }
    }
    fclose(f);
    printf("[gpu] frame dump: %s (%d frames, newest %d batches %d words)\n", path, count,
           rec_hdr[(rec_cur + REC_FRAMES - 1) % REC_FRAMES].nb,
           rec_hdr[(rec_cur + REC_FRAMES - 1) % REC_FRAMES].total);
}
static void psyz_replay_bench(void) {
#ifndef MGS_REPLAY_BENCH
    return;
#endif
    extern unsigned short *g_RawVram;
    extern long long esp_timer_get_time(void);
    void Draw_FlushCaches(void);
    RecHdr h;
    u_long* w = NULL;
    int count = 0;
    FILE* f = fopen("/sdcard/mgs_gpu_frame.bin", "rb");
    if (!f) {
        return;
    }
    if (fread(&count, sizeof count, 1, f) != 1 || count <= 0 || count > REC_FRAMES) {
        fclose(f);
        return;
    }
    /* every recorded frame but the last: rendered once, exact single worker,
     * on the dumped VRAM, and written to the card as a picture (the flicker
     * alternates between frames, so one of these should hold a bad one) */
    for (int k = 0; k < count; k++) {
        if (fread(&h, sizeof h, 1, f) != 1 || h.nb <= 0 || h.nb > REC_BATCHES || h.total <= 0 ||
            h.total > REC_WORDS) {
            fclose(f);
            free(w);
            return;
        }
        free(w);
        w = heap_caps_malloc((size_t)h.total * sizeof(u_long), MALLOC_CAP_SPIRAM);
        if (!w || fread(w, sizeof(u_long), (size_t)h.total, f) != (size_t)h.total) {
            fclose(f);
            free(w);
            return;
        }
        if (k == count - 1) {
            break; /* the newest: the comparison and timing below */
        }
        {
            extern int psyz_tex_rows, psyz_mip_enable;
            FILE* v = fopen("/sdcard/mgs_vram.bin", "rb");
            char path[48];
            if (v) {
                fread(g_RawVram, 2, 1024u * 512u, v);
                fclose(v);
            }
            Draw_FlushCaches();
            psyz_tex_rows = 0;
            psyz_mip_enable = 0;
            {
                int off = 0;
                for (int b = 0; b < h.nb; b++) {
                    psyz_wait_raster();
                    psyz_launch(w + off, h.len[b], 1);
                    off += h.len[b];
                }
                psyz_wait_raster();
            }
            psyz_tex_rows = 1;
            snprintf(path, sizeof path, "/sdcard/mgs_cmp_f%d.bin", k);
            v = fopen(path, "wb");
            if (v) {
                for (unsigned y = 0; y < 256; y++) {
                    fwrite(&g_RawVram[y * 1024u], 2, 640, v);
                }
                fclose(v);
            }
            printf("[cmp] recorded frame %d of %d (%d words) rendered to %s\n", k, count, h.total, path);
        }
    }
    fclose(f);
    {
        /* Correctness first: the frame under each optimisation against the
         * exact-arithmetic single-worker rendering, as differing pixels in
         * the two display buffers (640x256). VRAM is reloaded from the dump
         * before every rendering. The display regions are written to the
         * card for inspection. */
        extern int psyz_tex_rows, psyz_mip_enable;
        static const char* const names[6] = {"reference (per-row dispatch)", "row loops",
                                             "row loops + modulated palettes", "two workers",
                                             "one worker", "two workers, front to back"};
        int modes = 5;
#ifdef PSYZ_SOFT_FRONT
        const int want = front_want;
        if (front_mem) modes = 6;
#endif
        u16* ref = heap_caps_malloc(640u * 256u * 2u, MALLOC_CAP_SPIRAM);
        u16* two = heap_caps_malloc(640u * 256u * 2u, MALLOC_CAP_SPIRAM);
        for (int m = 0; m < modes && ref; m++) {
            f = fopen("/sdcard/mgs_vram.bin", "rb");
            if (!f) {
                break;
            }
            fread(g_RawVram, 2, 1024u * 512u, f);
            fclose(f);
            Draw_FlushCaches();
            psyz_tex_rows = m == 0 ? 0 : m == 1 ? 2 : 1;
            psyz_mip_enable = 0;
            int rounds = 1;
#ifdef PSYZ_SOFT_FRONT
            front_want = m == 5;
            front_stale = 1;
            if (m == 5) rounds = 40; /* (what it makes of the textures is there after some frames) */
#endif
            for (int round = 0; round < rounds; round++) {
                int off = 0;
#ifdef PSYZ_SOFT_FRONT
                if (rounds > 1 && two) { /* the display buffers of the dump */
                    for (unsigned y = 0; y < 256; y++) {
                        if (!round) memcpy(&two[y * 640u], &g_RawVram[y * 1024u], 1280);
                        else memcpy(&g_RawVram[y * 1024u], &two[y * 640u], 1280);
                    }
                    front_written(0, 0, 640, 256);
                    Psyz_GpuFrameMark();
                }
#endif
                for (int b = 0; b < h.nb; b++) {
                    psyz_wait_raster();
                    psyz_launch(w + off, h.len[b], ((m == 3 || m == 5) && raster_task0) ? 2 : 1);
                    off += h.len[b];
                }
                psyz_wait_raster();
            }
            {
                unsigned diff = 0, maxd = 0;
                char path[48];
                for (unsigned y = 0; y < 256; y++) {
                    const u16* row = &g_RawVram[y * 1024u];
                    u16* rrow = &ref[y * 640u];
                    for (unsigned x = 0; x < 640; x++) {
                        if (m == 0) {
                            rrow[x] = row[x];
                        } else if (rrow[x] != row[x]) {
                            const unsigned a = rrow[x], b = row[x];
                            unsigned d = 0, c;
                            for (c = 0; c < 15; c += 5) {
                                const unsigned ca = (a >> c) & 31, cb = (b >> c) & 31;
                                const unsigned dc = ca > cb ? ca - cb : cb - ca;
                                if (dc > d) d = dc;
                            }
                            if ((a ^ b) & 0x8000) d = 32;
                            diff++;
                            if (d > maxd) maxd = d;
                        }
                    }
                }
                printf("[cmp] %s: %u pixels differ from the reference (max channel diff %u)\n",
                       names[m], diff, maxd);
                if (two && (m == 3 || m == 4)) {
                    unsigned d2 = 0;
                    for (unsigned y = 0; y < 256; y++) {
                        for (unsigned x = 0; x < 640; x++) {
                            if (m == 3) {
                                two[y * 640u + x] = g_RawVram[y * 1024u + x];
                            } else if (two[y * 640u + x] != g_RawVram[y * 1024u + x]) {
                                d2++;
                            }
                        }
                    }
                    if (m == 4) {
                        printf("[cmp] two workers against one worker, the same arithmetic: %u pixels differ\n", d2);
                    }
                }
                snprintf(path, sizeof path, "/sdcard/mgs_cmp_%d.bin", m);
                f = fopen(path, "wb");
                if (f) {
                    for (unsigned y = 0; y < 256; y++) {
                        fwrite(&g_RawVram[y * 1024u], 2, 640, f);
                    }
                    fclose(f);
                }
            }
        }
        free(ref);
        free(two);
        psyz_tex_rows = 1;
        psyz_mip_enable = 0;
#ifdef PSYZ_SOFT_FRONT
        front_want = want;
        front_stale = 1;
#endif
    }
    f = fopen("/sdcard/mgs_vram.bin", "rb");
    if (f) {
        fread(g_RawVram, 2, 1024u * 512u, f);
        fclose(f);
    }
    Draw_FlushCaches();
    int modes = 3;
#ifdef PSYZ_SOFT_FRONT
    const int want = front_want;
    if (front_mem) modes = 4;
#endif
    for (int mode = 0; mode < modes; mode++) {
        extern int psyz_mip_enable;
        const int iters = mode == 2 ? 10 : mode == 3 ? 80 : 30;
#ifdef PSYZ_SOFT_FRONT
        front_want = mode == 3;
#endif
        psyz_mip_enable = mode == 1; /* mode 1 measures the mips ON */
        long long tsum = 0;
        int counted = 0;
        for (int it = 0; it < iters; it++) {
#ifdef SOFT_RASTER_PROF_SPANS
            if (it == iters / 2) {
                void Draw_ProfReset(void);
                Draw_ProfReset();
            }
#endif
#ifdef PSYZ_SOFT_FRONT
            if (mode == 3) Psyz_GpuFrameMark();
#endif
            const long long t0 = esp_timer_get_time();
            int off = 0;
            for (int b = 0; b < h.nb; b++) {
                psyz_wait_raster();
                psyz_launch(w + off, h.len[b], (mode != 2 && raster_task0) ? 2 : 1);
            if (mode == 1) { extern int psyz_mip_enable; psyz_mip_enable = 1; }
                off += h.len[b];
            }
            psyz_wait_raster();
            if (it >= iters / 2) {
                tsum += esp_timer_get_time() - t0;
                counted++;
            }
        }
        printf("[bench] frame replay, %d batches %d words: %s %lld us/frame, split %d\n", h.nb,
               h.total, mode == 0 ? "two workers" : mode == 1 ? "two workers, mips on" : mode == 2 ? "single worker" :
               "two workers, front to back", tsum / counted, psyz_raster_split_row);
#ifdef SOFT_RASTER_PROF_SPANS
        {
            void Draw_ProfReport(const char* tag, unsigned cy_per_ms);
            char tag[64];
            snprintf(tag, sizeof tag, "MGS replay x%d, %s", counted,
                     mode == 0 ? "two workers" : mode == 1 ? "two workers, mips on" : "one worker");
            Draw_ProfReport(tag, 360000);
        }
#endif
        psyz_mip_enable = 0;
    }
#ifdef PSYZ_SOFT_FRONT
    front_want = want;
    front_stale = 1;
#endif
    free(w);
    Draw_FlushCaches();
}

/* DrawSync(0): everything queued so far has been drawn. */
void Psyz_GpuSync(void) {
    Psyz_GpuExeque();
    psyz_wait_raster();
#ifdef PSYZ_SOFT_FRONT
    front_bg_draw(); /* (what comes now may read it, or write there) */
#endif
}

/* DrawSync(1): is the GPU still busy? Never blocks -- the vblank tick asks
 * this. Submits the fill queue when the worker is free so nothing sits
 * unexecuted waiting for a DrawOTag that may not come. */
static int Psyz_GpuPoll(void) {
    if (queue_len > 0 && !raster_busy && !enqueue_in_progress) {
        Psyz_GpuExeque();
    }
    if (raster_busy) return 1;
#ifdef PSYZ_SOFT_FRONT
    front_bg_draw(); /* (a picture of nothing but a clearing is about to be shown) */
#endif
    return 0;
}

static void psyz_raster_task(void* arg) {
    const int core = (int)(intptr_t)arg;
    if (core == 0) {
        psyz_helper_loop(); /* (does not return) */
    }
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (!raster_busy) {
            continue; /* a stray wake: nothing was handed over */
        }
        if (exec_workers == 2) {
#ifdef PSYZ_BAND_CHECK
            psyz_band_check(exec_buf, exec_len);
#else
            psyz_lead_exec(exec_buf, exec_len);
#endif
        } else {
#ifdef PSYZ_SOFT_FRONT
            front_stale = 1;
            front_bg_draw();
#endif
            psyz_exec_queue(exec_buf, exec_len, 0, VRAM_H - 1);
        }
        if (__atomic_sub_fetch(&raster_busy, 1, __ATOMIC_SEQ_CST) == 0) {
            xSemaphoreGive(raster_done);
        }
    }
}

#ifdef PSYZ_SOFT_FRONT
/* Whether segments are drawn front to back, each pixel once: the same picture.
 * Asked for before Psyz_GpuWorkerStart, that takes the memory (1.8 MB of PSRAM
 * and 10 KB of internal RAM); after it, it can be turned off and on. */
void Psyz_GpuFront(int on) { front_want = on; }
#ifdef FRONT_PACKED
/* The pages' copies, where there is room: MGS's textures are in pages 10 to 31.
 * What the platform has to spare first, then the heap, which keeps some. */
#ifndef FRONT_WANT
#define FRONT_WANT 22
#endif
#ifndef FRONT_HEAP_REST
#define FRONT_HEAP_REST (96 * 1024)
#endif
static u_char *front_spare, *front_heap[FRONT_WANT];
static int front_spare_pages, front_heap_pages;
void Psyz_GpuFrontSpare(void* p, size_t bytes) {
    const size_t skip = -(uintptr_t)p & 63;
    front_spare = p && bytes > skip + FRONT_PAGE ? (u_char*)p + skip : NULL;
    front_spare_pages = front_spare ? (int)((bytes - skip) / FRONT_PAGE) : 0;
    if (front_spare_pages > FRONT_WANT) front_spare_pages = FRONT_WANT;
}
static void front_pages_alloc(void) {
    while (front_spare_pages + front_heap_pages < FRONT_WANT && heap_caps_get_free_size(MALLOC_CAP_SPIRAM) > FRONT_HEAP_REST + FRONT_PAGE) {
        u_char* const p = heap_caps_aligned_alloc(64, FRONT_PAGE, MALLOC_CAP_SPIRAM);
        if (!p) break;
        front_heap[front_heap_pages++] = p;
    }
    printf("[gpu] copies of texture pages: %d spare, %d from the heap (%u KB left)\n", front_spare_pages, front_heap_pages,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024);
}
#endif
/* what is in front_mem: nothing is known of VRAM then */
static void front_bind(void) {
    front_stale = 1;
    if (!front_mem) return;
    front_arena = (u32*)(front_mem + FRONT_PAGES * FRONT_PAGE);
    front_prim = (FrontPrim*)(front_arena + FRONT_ARENA + HELPER_ARENA);
    Draw_FrontTexels(front_mem, FRONT_PAGES);
#ifdef FRONT_PACKED
    if (front_spare) Draw_FrontMoreTexels(front_spare, front_spare_pages);
    for (int i = 0; i < front_heap_pages; i++) Draw_FrontMoreTexels(front_heap[i], 1);
#endif
}
static void front_free(void) {
    Draw_FrontFree();
#ifdef FRONT_PACKED
    while (front_heap_pages) heap_caps_free(front_heap[--front_heap_pages]);
    front_spare = NULL;
    front_spare_pages = 0;
    Draw_FrontTexels(NULL, 0);
#endif
    heap_caps_free(front_mem);
    front_mem = NULL;
    front_on = 0;
}
static void front_alloc(void) {
    const size_t arenas = (FRONT_ARENA + HELPER_ARENA) * sizeof(u32);
    if (!front_want || !raster_task0 || front_mem) return;
    /* (the pages first, on a cache line) */
    front_mem = heap_caps_aligned_alloc(128, FRONT_PAGES * FRONT_PAGE + arenas + SEG_MAX * sizeof *front_prim, MALLOC_CAP_SPIRAM);
    if (!front_mem || !Draw_FrontInit()) {
        printf("[gpu] no memory to draw front to back\n");
        front_free();
        return;
    }
#ifdef FRONT_PACKED
    front_pages_alloc();
    if (front_spare_pages + front_heap_pages < 4) { /* (a picture would come and go) */
        printf("[gpu] no memory for textures front to back\n");
        front_free();
        return;
    }
#endif
    front_bind();
    memset(front_arena, 0, arenas);
}
#endif

void Psyz_GpuWorkerStart(void) {
    if (raster_task) {
        return;
    }
    if (!raster_done) {
        raster_done = xSemaphoreCreateBinary();
    }
    raster_busy = 0;
#ifdef MGS_REPLAY_BENCH
    {
        /* the span-loop micro-benchmark, once, before the game loads any
         * texture (a constructor is too early for the console) */
        void Draw_Benchmark(void);
        Draw_Benchmark();
    }
#endif
    if (xTaskCreatePinnedToCoreWithCaps(psyz_raster_task, "psyz_raster", 8192,
                                        (void*)1, 4, &raster_task, 1,
                                        PSYZ_RASTER_STACK) != pdPASS) {
        raster_task = NULL;
        printf("[gpu] no raster worker: drawing stays on the game core\n");
        return;
    }
    if (!seg_ent) {
        seg_ent = heap_caps_malloc(SEG_MAX * sizeof *seg_ent, MALLOC_CAP_SPIRAM);
    }
    /* the helper: below the game threads (5) so it only takes the time core
     * 0 would otherwise idle while the game waits for the frame (the lead
     * lifts it for a band it waits on) */
    if (!seg_ent ||
        xTaskCreatePinnedToCoreWithCaps(psyz_raster_task, "psyz_raster0", 8192,
                                        (void*)0, HELPER_PRIO, &raster_task0, 0,
                                        PSYZ_RASTER_STACK) != pdPASS) {
        raster_task0 = NULL;
        printf("[gpu] no second raster worker: core 1 draws everything\n");
    }
    printf("[gpu] raster lead on core 1, helper on core 0 (prio 4): bands of %d rows, %d-word queues x2\n",
           1 << BAND_SHIFT, QUEUE_CAP);
#ifdef PSYZ_SOFT_FRONT
    front_alloc();
#endif
    psyz_replay_bench();
}

/* --- save states (ESP): the worker and the CLUT cache belong to this run -- */
void Mgs_SnapshotPreserve(void* p, size_t n);
void** Draw_ClutCacheSlot(void);
void Draw_FlushCaches(void);
void Psyz_GpuSnapshotSetup(void) {
    Mgs_SnapshotPreserve(&raster_task, sizeof raster_task);
    Mgs_SnapshotPreserve(&raster_task0, sizeof raster_task0);
    Mgs_SnapshotPreserve(&raster_done, sizeof raster_done);
    Mgs_SnapshotPreserve(&seg_ent, sizeof seg_ent);
    Mgs_SnapshotPreserve(Draw_ClutCacheSlot(), 2 * sizeof(void*));
#ifdef PSYZ_SOFT_FRONT
    Mgs_SnapshotPreserve(&front_want, sizeof front_want);
    Mgs_SnapshotPreserve(&front_mem, sizeof front_mem);
    Mgs_SnapshotPreserve(Draw_FrontSlot(), sizeof(void*));
#ifdef FRONT_PACKED
    Mgs_SnapshotPreserve(&front_spare, sizeof front_spare);
    Mgs_SnapshotPreserve(front_heap, sizeof front_heap);
    Mgs_SnapshotPreserve(&front_spare_pages, sizeof front_spare_pages);
    Mgs_SnapshotPreserve(&front_heap_pages, sizeof front_heap_pages);
#endif
#endif
    {
        void** Draw_TiledSlot(void);
        void** Draw_MipSlot(int* count);
        void** Draw_MipGenSlot(void);
        int n;
        void** mips;
        Mgs_SnapshotPreserve(Draw_TiledSlot(), sizeof(void*));
        mips = Draw_MipSlot(&n);
        Mgs_SnapshotPreserve(mips, (size_t)n * sizeof(void*));
        Mgs_SnapshotPreserve(Draw_MipGenSlot(), sizeof(void*));
    }
}
void Psyz_GpuAfterRestore(void) {
    raster_busy = 0;
    seg_cnt = 0;
    __atomic_store_n(&seg_claim, seg_gen << 16, __ATOMIC_RELEASE);
    enqueue_in_progress = 0;
    queue_len = 0;
    fill_idx = 0;
    queue_buf = queue_bufs[0];
#ifdef PSYZ_SOFT_FRONT
    front_on = 0;
    front_bind();
#endif
    Draw_FlushCaches();
}

void Psyz_GpuWorkerStop(void) {
    if (!raster_task) {
        return;
    }
    Psyz_GpuSync();
    vTaskDeleteWithCaps(raster_task);
    raster_task = NULL;
    if (raster_task0) {
        vTaskDeleteWithCaps(raster_task0);
        raster_task0 = NULL;
    }
    vSemaphoreDelete(raster_done);
    raster_done = NULL;
    raster_busy = 0;
    free(seg_ent);
    seg_ent = NULL;
#ifdef PSYZ_SOFT_FRONT
    front_free();
#endif
#ifdef PSYZ_BAND_CHECK
    psyz_band_check_free();
#endif
    /* the cart's statics are reset for the next launch, so everything this
     * run took from the heap goes back now: the frame recorder's buffers
     * and the rasterizer's caches and shadows */
    for (int i = 0; i < REC_FRAMES; i++) {
        free(rec_words[i]);
        rec_words[i] = NULL;
        rec_hdr[i].nb = 0;
        rec_hdr[i].total = 0;
    }
    rec_cur = 0;
    {
        void Draw_FreeCaches(void);
        Draw_FreeCaches();
    }
}

volatile int psyz_trace_env; /* frames of E5/E6 tracing left (set by the game) */
void Draw_SetBand(int y0, int y1);
#ifdef ESP_PLATFORM
/* the per-primitive diagnostics (on the worker that parses the batch) */
static void prim_census(const u_long* q, int code, int core) {
#ifdef PSYZ_NO_CENSUS
    return;
#endif
                {
                    /* census of what actually reaches the rasterizer, and
                     * the screen coords of the first few polys */
                    static int shown = 8;
                    psyz_prof_c[core].prim_by_code[(code >> 4) & 7]++;
                    if (shown > 0 && code >= 0x20 && code < 0x40) {
                        shown--;
                        const short* w = (const short*)&q[1];
                        printf("[prim] code %02X xy %d,%d %d,%d\n", code,
                               w[0], w[1], w[2], w[3]);
                    }
                    /* Who painted the whole screen?
                     *
                     * An untextured polygon big enough to cover most of the
                     * frame is never scenery -- it is a flash, a fade or a
                     * curtain. When one of those comes out opaque white the
                     * picture is gone and the cause is invisible from the
                     * panel, so name it here: its colour says whether the
                     * source is white to begin with, and bit 1 of the code is
                     * ABE, the semi-transparency enable. A flash meant to be
                     * blended that arrives with ABE clear is drawn solid, and
                     * that alone turns a lighting effect into a blank screen.
                     *
                     * Flat primitives only (0x20-0x2F): their layout is one
                     * colour word then plain XY pairs, so the vertices can be
                     * read without decoding the gouraud interleave. */
                    {
                        /* The vertex stride is not fixed: a polygon packet is
                         * one colour word and then, per vertex, XY plus a UV
                         * word if textured plus a colour word if gouraud. My
                         * first version assumed plain XY pairs and read the
                         * next primitive's PSRAM pointer as a coordinate --
                         * hence boxes like 24671,15472. Derive the stride from
                         * the code bits instead: 0x10 gouraud, 0x08 quad,
                         * 0x04 textured, 0x02 semi-transparent. */
                        static int big = 12;
                        const unsigned long* p = q;
                        int lo_x = 32767, hi_x = -32768;
                        int lo_y = 32767, hi_y = -32768;

                        if (code < 0x40) {
                            int stride = 1 + ((code & 0x04) ? 1 : 0) +
                                         ((code & 0x10) ? 1 : 0);
                            int n = (code & 0x08) ? 4 : 3;
                            int v;
                            for (v = 0; v < n; v++) {
                                const short* xy =
                                    (const short*)&p[1 + (long)v * stride];
                                if (xy[0] < lo_x) lo_x = xy[0];
                                if (xy[0] > hi_x) hi_x = xy[0];
                                if (xy[1] < lo_y) lo_y = xy[1];
                                if (xy[1] > hi_y) hi_y = xy[1];
                            }
                        } else if (code >= 0x60) {
                            /* Rectangles are a different packet entirely --
                             * colour, top-left, then a size word only when the
                             * code says variable-size (bits 4-3 zero; 1/2/3
                             * mean 1x1, 8x8, 16x16). A textured one slips a UV
                             * word in between. Reading the size as if it were a
                             * second vertex is what produced boxes like
                             * 0,-7424. A full-screen fill is most likely to
                             * arrive as exactly this. */
                            const short* xy = (const short*)&p[1];
                            int sz = (code >> 3) & 3;
                            int w = sz == 2 ? 8 : sz == 3 ? 16 : 1;
                            int h = w;
                            if (sz == 0) {
                                const short* wh = (const short*)
                                    &p[2 + ((code & 0x04) ? 1 : 0)];
                                w = wh[0];
                                h = wh[1];
                            }
                            lo_x = xy[0];
                            lo_y = xy[1];
                            hi_x = xy[0] + w;
                            hi_y = xy[1] + h;
                        }
                        /* The opaque black full-screen rectangle is the routine
                         * background fill, once or twice per frame. Reporting
                         * it would burn the quota long before anything
                         * interesting happens, and what we are hunting only
                         * shows up minutes into a session. Stay quiet for it. */
                        /* Textured primitives are IN. They were excluded on the
                         * reasoning that a white flash carries no texture --
                         * which was wrong, and excluded the very thing being
                         * hunted: a searchlight cone is a textured quad, and
                         * the frame it appears in pays for three full screens
                         * of texels. Instead of narrowing by kind, dedupe by
                         * (code, colour) so a cone reported once does not
                         * report again every frame. */
                        static unsigned seen_key[16];
                        static int      n_key;
                        unsigned key = (unsigned)code << 24 |
                                       (p[0] & 0xFFFFFFu);
                        int k, fresh = 1;
                        for (k = 0; k < n_key; k++)
                            if (seen_key[k] == key) { fresh = 0; break; }

                        if (big > 0 && fresh && (hi_x - lo_x) >= 240 &&
                            (hi_y - lo_y) >= 160 &&
                            !(code == 0x60 && (p[0] & 0xFFFFFF) == 0)) {
                            unsigned long c = p[0];
                            big--;
                            if (n_key < 16) seen_key[n_key++] = key;
                            printf("[cover] code %02X abe %d tex %d rgb "
                                   "%02lX%02lX%02lX box %d,%d..%d,%d\n",
                                   code, (code >> 1) & 1, (code >> 2) & 1,
                                   c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF,
                                   lo_x, lo_y, hi_x, hi_y);
                        }
                    }
                }
}
#endif
#include "esp_timer.h"
#ifdef ESP_PLATFORM
/* ---- the drawing in bands (two workers) -------------------------------
 * The lead (psyz_raster, core 1) parses each batch alone and collects its
 * drawing -- primitives, fills and the E1-E6 state between them -- into a
 * segment: entries of the command's offset in the batch and the bands of
 * VRAM rows it touches. Both workers then draw the segment a band at a
 * time, whichever is free taking the next band nobody has drawn: the lead
 * from the top, the helper (psyz_raster0, core 0, below the game threads)
 * from the bottom. A band's rows see its primitives in stream order, so the
 * pixels are those of one worker. The lead never waits for the helper but
 * for a band it is in the middle of (the game may have preempted it), and
 * then lifts it above the game threads until that band is done.
 *
 * A segment ends before anything the bands could disagree on: VRAM uploads
 * and moves (the lead runs those alone, between segments), the end of the
 * batch, a full segment, and a command that reads VRAM an earlier one in
 * the segment wrote (a texture or CLUT drawn this frame: the frame-buffer
 * effects) or writes VRAM an earlier one read. A primitive that samples rows
 * it draws itself is drawn whole by the lead, alone. (tpm-decomp's runtime
 * GPU works the same way.)
 *
 * Front to back (Psyz_GpuFront), a segment whose primitives all read nothing in
 * its draw area goes to soft_front.inc.c, in bands of that one's, handed out
 * the same way. Such a segment also ends where the area or the offset changes,
 * and before a command that is not for it: fills, lines of more than one
 * piece, effects with the frame buffer. Those make segments of the other
 * kind. */

static void seg_ds_apply(const SegState* s) {
    u_long t = s->e1;
    Draw_SetTexpageMode((ParamDrawTexpageMode*)&t);
    Draw_SetAreaStart(s->ax0, s->ay0);
    Draw_SetAreaEnd(s->ax1, s->ay1);
    Draw_SetOffset((int)s->e5 & 0x7FF, (int)(s->e5 >> 11) & 0x7FF);
    Draw_SetMask(!!(s->e6 & 1), !!(s->e6 & 2));
}
static void seg_ds_update(u_long op) {
    switch ((op >> 24) & 0xFF) {
    case 0xE1: ds.e1 = op; break;
    case 0xE3: ds.ax0 = (int)op & 0x3FF; ds.ay0 = (int)(op >> 10) & 0x3FF; break;
    case 0xE4: ds.ax1 = (int)op & 0x3FF; ds.ay1 = (int)(op >> 10) & 0x3FF; break;
    case 0xE5: ds.e5 = op & 0x3FFFFF; break;
    case 0xE6: ds.e6 = op & 3; break;
    default: break; /* E2, the texture window: this rasterizer ignores it */
    }
}

static inline void sbox_set(SegBox* b, int x0, int y0, int x1, int y1) {
    b->x0 = x0;
    b->y0 = y0;
    b->x1 = x1;
    b->y1 = y1;
}
static inline void sbox_clear(SegBox* b) { sbox_set(b, 1, 1, 0, 0); }
static inline int sbox_empty(const SegBox* b) { return b->x0 > b->x1; }
static inline void sbox_add(SegBox* b, const SegBox* a) {
    if (sbox_empty(a)) return;
    if (sbox_empty(b)) {
        *b = *a;
        return;
    }
    if (a->x0 < b->x0) b->x0 = a->x0;
    if (a->y0 < b->y0) b->y0 = a->y0;
    if (a->x1 > b->x1) b->x1 = a->x1;
    if (a->y1 > b->y1) b->y1 = a->y1;
}
static inline int sbox_hit(const SegBox* a, const SegBox* b) {
    return !sbox_empty(a) && !sbox_empty(b) && a->x0 <= b->x1 && b->x0 <= a->x1 &&
           a->y0 <= b->y1 && b->y0 <= a->y1;
}
static inline int sboxes_hit(const SegBox* a, const SegBoxes* l) {
    for (int i = 0; i < l->n; i++)
        if (sbox_hit(a, &l->b[i])) return 1;
    return 0;
}
static inline int sbox_area(const SegBox* b) { return (b->x1 - b->x0 + 1) * (b->y1 - b->y0 + 1); }
/* into a box it touches, else a new one, else the one it grows least */
static void sboxes_add(SegBoxes* l, const SegBox* a) {
    if (sbox_empty(a)) return;
    int best = -1, best_cost = 0;
    for (int i = 0; i < l->n; i++) {
        const SegBox* b = &l->b[i];
        if (a->x0 <= b->x1 + 1 && b->x0 <= a->x1 + 1 && a->y0 <= b->y1 + 1 && b->y0 <= a->y1 + 1) {
            sbox_add(&l->b[i], a);
            return;
        }
        SegBox u = *b;
        sbox_add(&u, a);
        const int cost = sbox_area(&u) - sbox_area(b);
        if (best < 0 || cost < best_cost) best = i, best_cost = cost;
    }
    if (l->n < SEG_BOXES) {
        l->b[l->n++] = *a;
        return;
    }
    sbox_add(&l->b[best], a);
}

/* The VRAM a textured primitive reads, from the range of its UVs (a texel of
 * slack for the interpolation's rounding; the whole page when a wrap makes
 * the range unclear): its texels and its CLUT. */
static void seg_tex_reads(u_long tpage, u_long clut, int u0, int u1, int v0, int v1, SegBox* tx,
                          SegBox* cl) {
    const int px = (int)(tpage & 0xF) * 64, py = (int)((tpage >> 4) & 1) * 256;
    const int bpp = (int)((tpage >> 7) & 3);
    const int sh = bpp == 0 ? 2 : bpp == 1 ? 1 : 0;
    u0--, u1++, v0--, v1++;
    if (u0 < 0 || u1 > 255) u0 = 0, u1 = 255;
    if (v0 < 0 || v1 > 255) v0 = 0, v1 = 255;
    sbox_set(tx, px + (u0 >> sh), py + v0, px + (u1 >> sh), py + v1);
    if (tx->x1 >= VRAM_W) /* past the row's end: the next row's start */
        sbox_set(tx, 0, tx->y0, VRAM_W - 1, tx->y1 + 1 < VRAM_H ? tx->y1 + 1 : VRAM_H - 1);
    sbox_clear(cl);
    if (bpp < 2) {
        const int cx = (int)(clut & 0x3F) * 16, cy = (int)((clut >> 6) & 0x1FF);
        const int n = bpp == 0 ? 16 : 256;
        if (cx + n <= VRAM_W)
            sbox_set(cl, cx, cy, cx + n - 1, cy);
        else
            sbox_set(cl, 0, cy, VRAM_W - 1, cy + 1 < VRAM_H ? cy + 1 : VRAM_H - 1);
    }
}

static inline int seg_s11(u_long v) { return (int)(((v & 0x7FF) ^ 0x400) - 0x400); }

/* the words of the primitive at p: Draw_PushPrim's own accounting */
static int seg_prim_len(const u_long* p, int max_len) {
    const int c = (int)(p[0] >> 24) & 0xFF;
    const int tex = (c & 0x04) != 0, gou = (c & 0x10) != 0;
    int n;
    if (!(c & 0x40)) { /* polygon */
        const int nv = (c & 0x08) ? 4 : 3;
        n = 1 + nv * (1 + tex) + (nv - 1) * gou;
    } else if (!(c & 0x20)) { /* line */
        int np = ((c >> 2) & 3) + 1, pad = 1;
        if (np == 1) {
            pad = 0;
            np = 2;
        }
        n = 1 + np + (np - 1) * gou + pad;
    } else { /* rectangle */
        n = 2 + tex + (((c & ~3) == 0x60 || (c & ~3) == 0x64) ? 1 : 0);
    }
    return n < max_len ? n : max_len;
}

/* What a drawing command writes (a primitive: clipped to the draw area; a
 * fill ignores it) and, textured, reads. 0: it draws nothing. Mirrors the
 * rasterizer's arithmetic (Draw_PushPrim, soft_clear_image). */
static int ext_tpage; /* ... and its texture page (-1: none) */
static int seg_extent(const u_long* cmd, int len, SegBox* wr, SegBox* tx, SegBox* cl) {
    const int c = (int)(cmd[0] >> 24) & 0xFF;
    sbox_clear(tx);
    sbox_clear(cl);
    if (c == 0x02) {
        int x = (short)(cmd[1] & 0xFFFF), y = (short)((cmd[1] >> 16) & 0xFFFF);
        int w = (short)(cmd[2] & 0xFFFF), h = (short)((cmd[2] >> 16) & 0xFFFF);
        if (w <= 0 || h <= 0) return 0;
        if (w > VRAM_W) w = VRAM_W;
        if (h > VRAM_H) h = VRAM_H;
        if (x < 0 || x + w > VRAM_W) x = 0, w = VRAM_W; /* (it wraps) */
        y &= VRAM_H - 1;
        sbox_set(wr, x, y, x + w - 1, y + h - 1);
        if (wr->y1 >= VRAM_H) wr->y0 = 0, wr->y1 = VRAM_H - 1;
        return 1;
    }
    const int ox = (int)(ds.e5 & 0x7FF) % VRAM_W, oy = (int)((ds.e5 >> 11) & 0x7FF) % VRAM_H;
    const int tex = (c & 4) && (c < 0x40 || c >= 0x60); /* (bit 2 of a line is not) */
    int x0 = 1 << 20, y0 = 1 << 20, x1 = -(1 << 20), y1 = -(1 << 20);
    int u0 = 255, u1 = 0, v0 = 255, v1 = 0;
    u_long tpage = ds.e1 & 0x1FF, clut = 0;
    ext_tpage = -1;
#define EXT_XY(xy)                                                             \
    do {                                                                       \
        const int X = seg_s11(xy) + ox, Y = seg_s11((xy) >> 16) + oy;          \
        if (X < x0) x0 = X;                                                    \
        if (X > x1) x1 = X;                                                    \
        if (Y < y0) y0 = Y;                                                    \
        if (Y > y1) y1 = Y;                                                    \
    } while (0)
    if (c < 0x40) { /* polygon */
        const int n = (c & 8) ? 4 : 3, gou = (c & 0x10) != 0;
        int i = 1;
        for (int k = 0; k < n; k++) {
            if (k && gou) i++;
            if (i >= len) break;
            EXT_XY(cmd[i]);
            i++;
            if (tex && i < len) {
                const u_long uv = cmd[i++];
                const int U = (int)(uv & 0xFF), V = (int)((uv >> 8) & 0xFF);
                if (U < u0) u0 = U;
                if (U > u1) u1 = U;
                if (V < v0) v0 = V;
                if (V > v1) v1 = V;
                if (k == 0) clut = uv >> 16;
                if (k == 1) tpage = uv >> 16;
            }
        }
    } else if (c < 0x60) { /* line */
        int np = ((c >> 2) & 3) + 1;
        if (np == 1) np = 2;
        int i = 1;
        for (int k = 0; k < np && i < len; k++) {
            EXT_XY(cmd[i]);
            i++;
            if (k + 1 < np && (c & 0x10)) i++;
        }
    } else { /* rectangle */
        int i = 1;
        EXT_XY(cmd[i]);
        i++;
        int U = 0, V = 0;
        if (tex) {
            const u_long uv = cmd[i++];
            U = (int)(uv & 0xFF);
            V = (int)((uv >> 8) & 0xFF);
            clut = uv >> 16;
        }
        int w, h;
        switch ((c >> 3) & 3) {
        case 0: w = (short)(cmd[i] & 0xFFFF); h = (short)(cmd[i] >> 16); break;
        case 1: w = h = 1; break;
        case 2: w = h = 8; break;
        default: w = h = 16; break;
        }
        if (w <= 0 || h <= 0) return 0;
        x1 = x0 + w - 1;
        y1 = y0 + h - 1;
        u0 = U, u1 = U + w - 1, v0 = V, v1 = V + h - 1;
    }
#undef EXT_XY
    if (x0 > x1) return 0;
    if (x0 < ds.ax0) x0 = ds.ax0;
    if (x1 > ds.ax1) x1 = ds.ax1;
    if (y0 < ds.ay0) y0 = ds.ay0;
    if (y1 > ds.ay1) y1 = ds.ay1;
    if (x1 > VRAM_W - 1) x1 = VRAM_W - 1;
    if (y1 > VRAM_H - 1) y1 = VRAM_H - 1;
    if (x0 > x1 || y0 > y1) return 0;
    sbox_set(wr, x0, y0, x1, y1);
    if (tex) {
        ext_tpage = (int)(tpage & 0x1FF);
        seg_tex_reads(tpage, clut, u0, u1, v0, v1, tx, cl);
    }
    return 1;
}

static inline uint32_t seg_band_bits(int y0, int y1) {
    const int b0 = y0 >> BAND_SHIFT, b1 = y1 >> BAND_SHIFT;
    return (uint32_t)((2ull << b1) - (1ull << b0));
}

/* one drawing command (a primitive, a fill, E1-E6) into the rasterizer */
static void seg_draw_cmd(const u_long* cmd, int max_len) {
    const u_long op = cmd[0];
    const int code = (int)(op >> 24) & 0xFF;
    if (code >= 0x20 && code < 0x80) {
        Draw_PushPrim((u_long*)cmd, max_len);
        return;
    }
    switch (code) {
    case 0x02: {
        RECT rect;
        rect.x = (short)(cmd[1] & 0xFFFF);
        rect.y = (short)((cmd[1] >> 16) & 0xFFFF);
        rect.w = (short)(cmd[2] & 0xFFFF);
        rect.h = (short)((cmd[2] >> 16) & 0xFFFF);
        Draw_ClearImage(&rect, (u_char)(op & 0xFF), (u_char)((op >> 8) & 0xFF),
                        (u_char)((op >> 16) & 0xFF));
        break;
    }
    case 0xE1: {
        u_long t = op;
        Draw_SetTexpageMode((ParamDrawTexpageMode*)&t);
        break;
    }
    case 0xE3: Draw_SetAreaStart((int)op & 0x3FF, (int)(op >> 10) & 0x3FF); break;
    case 0xE4: Draw_SetAreaEnd((int)op & 0x3FF, (int)(op >> 10) & 0x3FF); break;
    case 0xE5: Draw_SetOffset((int)op & 0x7FF, (int)(op >> 11) & 0x7FF); break;
    case 0xE6: Draw_SetMask(!!(op & 1), !!(op & 2)); break;
    default: break;
    }
}

/* the segment, clipped to rows y0..y1: the entries with a bit in `bits` */
static void seg_run(uint32_t bits, int y0, int y1) {
    seg_ds_apply(&seg_s0);
    Draw_SetBand(y0, y1);
    for (int k = 0; k < seg_cnt; k++) {
        if (seg_ent[k].bits & bits) {
            const int off = (int)seg_ent[k].off;
            seg_draw_cmd(seg_buf + off, seg_len - off);
        }
    }
}
#ifdef PSYZ_SOFT_FRONT
/* rows y0 .. y1 - 1 of front_job. What is blended in them has to fit the arena:
 * else in halves (many layers of water and spray: a quarter of the time that
 * drawing them in order takes). */
static void front_rows(int y0, int y1, int helper) {
    if (y0 >= y1 || Draw_FrontRows(&front_job, y0, y1, front_arena + (helper ? FRONT_ARENA : 0),
                                   helper ? HELPER_ARENA : FRONT_ARENA))
        return;
    if (y1 - y0 <= FRONT_UNIT) {
        front_rest[y0 / FRONT_UNIT] = 1; /* (no other core has these) */
        __atomic_store_n(&front_rests, 1, __ATOMIC_RELAXED);
        return;
    }
    __atomic_fetch_add(&psyz_front_split, 1, __ATOMIC_RELAXED);
    const int half = y0 + (((y1 - y0 + 1) / 2 + FRONT_UNIT - 1) & -FRONT_UNIT);
    front_rows(y0, half, helper);
    front_rows(half, y1, helper);
}
/* bands lo .. hi - 1 of front_job */
static void front_bands(int lo, int hi, int helper) {
    front_rows(lo * FRONT_BAND, hi * FRONT_BAND < front_job.h ? hi * FRONT_BAND : front_job.h, helper);
}
#endif
/* seg_list[lo..hi) in one pass: a triangle crossing their bands is set up
 * once, not once per band (the bands between are empty or in the list) */
static void seg_bands(int lo, int hi, int helper) {
#ifdef PSYZ_SOFT_FRONT
    if (front_now) {
        front_bands(lo, hi, helper);
        return;
    }
#endif
    const int rows = 1 << BAND_SHIFT;
    uint32_t bits = 0;
    for (int i = lo; i < hi; i++) bits |= 1u << seg_list[i];
    seg_run(bits, seg_list[lo] * rows, seg_list[hi - 1] * rows + rows - 1);
}
/* the helper's share of a segment's bands lately, in 1/256ths: the lead
 * takes what the helper has not been taking as one run first */
static uint32_t helper_share = 64;

/* the nb bands in seg_list, drawn by both: the lead's part, until all are done */
static void seg_share(int nb) {
    __atomic_store_n(&seg_done, 0, __ATOMIC_RELAXED);
    seg_gen = (seg_gen + 1) & 0xFFFF;
    __atomic_store_n(&seg_claim, (seg_gen << 16) | ((uint32_t)nb << 8), __ATOMIC_RELEASE);
    xTaskNotifyGive(raster_task0);
    /* The first claim is a run of the bands the helper is not expected
     * to take (its recent share), less one it may take if it is free:
     * while the game keeps core 0 busy the lead draws in about two
     * passes instead of one per band. Then a band at a time, the helper
     * taking from the back. (Front to back each claim is such a run, but
     * of FRONT_PIECE bands at most.) */
    uint32_t mine = 0;
    int first = 1;
    for (;;) {
        uint32_t s = __atomic_load_n(&seg_claim, __ATOMIC_ACQUIRE);
        const uint32_t lo = s & 0xFF, hi = (s >> 8) & 0xFF;
        if (lo >= hi) break;
        uint32_t k = 1;
#ifdef PSYZ_SOFT_FRONT
        if (first || front_now) {
#else
        if (first) {
#endif
            k = (hi - lo) * (256 - helper_share) / 256;
            k = k > 1 ? k - 1 : 1;
        }
#ifdef PSYZ_SOFT_FRONT
        if (front_now && k > FRONT_PIECE) k = FRONT_PIECE;
#endif
        if (!__atomic_compare_exchange_n(&seg_claim, &s, s + k, 0, __ATOMIC_ACQ_REL,
                                         __ATOMIC_ACQUIRE))
            continue;
        seg_bands((int)lo, (int)(lo + k), 0);
        mine += k;
        first = 0;
    }
    /* the helper's bands: done, or one in flight (the game may have
     * preempted it mid-band: lift it above the game threads) */
    const uint32_t theirs = (uint32_t)nb - mine;
    if (__atomic_load_n(&seg_done, __ATOMIC_ACQUIRE) != theirs) {
        const long long t0 = esp_timer_get_time();
        vTaskPrioritySet(raster_task0, HELPER_BOOST_PRIO);
        while (__atomic_load_n(&seg_done, __ATOMIC_ACQUIRE) != theirs) {
        }
        vTaskPrioritySet(raster_task0, HELPER_PRIO);
        psyz_seg_wait_us += (unsigned long long)(esp_timer_get_time() - t0);
    }
    psyz_seg_bands[0] += theirs;
    psyz_seg_bands[1] += mine;
    helper_share = (helper_share * 7 + theirs * 256 / (uint32_t)nb) / 8;
    psyz_prof_dual_batches++;
}
#ifdef PSYZ_SOFT_FRONT
/* the segment is nothing but a clearing of the draw area: kept for the next */
static int front_bg_take(void) {
    if (!seg_front || seg_prims != 1) return 0;
    const u_long* const w = seg_buf + front_prim[0].at;
    if (w[0] >> 24 != 0x60) return 0;
    const int x = ((int)(w[1] << 21) >> 21) + ((int)(seg_s0.e5 << 21) >> 21), y = ((int)(w[1] << 5) >> 21) + ((int)(seg_s0.e5 << 10) >> 21);
    if (x > seg_s0.ax0 || y > seg_s0.ay0 || x + (int)(w[2] & 0x3FF) <= seg_s0.ax1 || y + (int)(w[2] >> 16 & 0x1FF) <= seg_s0.ay1) return 0;
    front_bg_draw(); /* (one before, elsewhere) */
    front_bg.a = (SegBox){seg_s0.ax0, seg_s0.ay0, seg_s0.ax1, seg_s0.ay1};
    front_bg.colour = (u16)((w[0] >> 3 & 31) | (w[0] >> 11 & 31) << 5 | (w[0] >> 19 & 31) << 10 | (seg_s0.e6 & 1 ? 0x8000 : 0));
    front_bg.on = 1;
    return 1;
}
/* the segment front to back; 0: it is to be drawn in order */
static int front_draw(void) {
    if (!seg_front || (seg_prims < FRONT_MIN && front_px < FRONT_MIN_PX)) return 0;
    seg_ds_apply(&seg_s0);
    FrontList q = {(const u32*)seg_buf, QUEUE_CAP - 1, front_prim, seg_prims};
    if (!Draw_FrontBegin(&q, front_arena)) return 0;
    const SegBox* const a = &front_bg.a;
    q.fill = front_bg.on && a->x0 == seg_s0.ax0 && a->y0 == seg_s0.ay0 && a->x1 == seg_s0.ax1 && a->y1 == seg_s0.ay1;
    if (q.fill) {
        q.colour = front_bg.colour;
        front_bg.on = 0;
        psyz_front_bg_folded++;
    } else {
        front_bg_draw();
    }
    front_job = q;
    front_now = 1;
    const int nb = (q.h + FRONT_BAND - 1) / FRONT_BAND;
    for (int b = 0; b < nb; b++) seg_list[b] = (uint8_t)b;
    seg_share(nb);
    front_now = 0;
    psyz_front_count++;
    psyz_front_prims += (unsigned)seg_prims;
    for (int b = 0; front_rests && b < (int)sizeof front_rest; b++) { /* (an arena was full: these rows in order) */
        if (!front_rest[b]) continue;
        front_rest[b] = 0;
        const int y = seg_s0.ay0 + b * FRONT_UNIT, e = y + FRONT_UNIT - 1 < seg_s0.ay1 ? y + FRONT_UNIT - 1 : seg_s0.ay1;
        if (q.fill) front_bg_rows(a, y, e, q.colour);
        seg_run(~0u, y, e);
        psyz_front_rest++;
    }
    front_rests = 0;
    return 1;
}
#endif

/* Draws the segment (with the helper, when it is worth it) and empties it.
 * Afterwards the lead's rasterizer state is the stream's, over all rows. */
static void seg_flush(void) {
    if (!seg_cnt) return;
    const uint32_t mask = seg_mask;
    int done = 0;
#ifdef PSYZ_SOFT_FRONT
    done = front_bg_take() || front_draw();
    if (!done) front_bg_draw(); /* (first, as sent) */
#endif
    if (done) {
        /* (all of it) */
    } else if (mask && (seg_prims < SEG_SOLO || !(mask & (mask - 1)) || !raster_task0)) {
        seg_run(~0u, 0, VRAM_H - 1);
        psyz_prof_single_batches++;
    } else if (mask) {
        int nb = 0;
        for (int b = 0; b < 32; b++)
            if ((mask >> b) & 1) seg_list[nb++] = (uint8_t)b;
        seg_share(nb);
    }
    seg_cnt = seg_prims = 0;
    seg_mask = 0;
#ifdef PSYZ_SOFT_FRONT
    if (seg_front) Draw_FrontWritten(seg_s0.ax0, seg_s0.ay0, seg_s0.ax1 - seg_s0.ax0 + 1, seg_s0.ay1 - seg_s0.ay0 + 1);
    for (int i = 0; i < seg_wr.n; i++) { /* (a palette may have been drawn over) */
        const SegBox* b = &seg_wr.b[i];
        const int w = b->x1 - b->x0 + 1, h = b->y1 - b->y0 + 1;
        if (front_on) Draw_FrontWritten(b->x0, b->y0, w, h);
        else Draw_PalettesWritten(b->x0, b->y0, w, h);
    }
    front_list++;
    front_seen = ~0u;
    front_px = 0;
    seg_front = 0;
#endif
    seg_wr.n = seg_rd.n = 0;
    psyz_seg_count++;
    seg_ds_apply(&ds); /* (uploads and moves run on the lead's state) */
    Draw_SetBand(0, VRAM_H - 1);
}

#ifdef PSYZ_SOFT_FRONT
/* whether the state is one Draw_FrontBegin takes */
static void front_look(void) {
    const int w = ds.ax1 - ds.ax0 + 1, h = ds.ay1 - ds.ay0 + 1;
    front_fits = w > 0 && w <= FRONT_W && h > 0 && h <= FRONT_H && ds.ax1 < VRAM_W && ds.ay1 < VRAM_H && !(ds.e6 & 2);
    front_oy = (int)((ds.e5 >> 11) & 0x7FF) % VRAM_H;
}
/* a state command. 0: it goes on as without front to back */
static int front_state(u_long op) {
    const SegState was = ds;
    seg_ds_update(op);
    if (!memcmp(&was, &ds, sizeof ds)) return 1; /* (each DRAWENV has them all) */
    front_look();
    if (!seg_cnt) return 1;
    const SegState now = ds;
    ds = was;
    if (!seg_front || (op >> 24 & 0xFF) == 0xE1) return 0;
    seg_flush();
    ds = now;
    return 1;
}
/* A primitive that can be drawn front to back, in rows y0 .. y1 of the draw
 * area, into the segment. look: as front_seen, or that if it has no texture. */
static void front_put(int off, int y0, int y1, u32 look) {
    if (seg_cnt && (!seg_front || seg_cnt == SEG_MAX)) seg_flush();
    if (look != front_seen) {
        /* (a clearing that waits is done before a texture page is copied from there) */
        front_bg_near((int)(look >> 16 & 15) * 64, (int)(look >> 20 & 1) * 256, 64, 256);
        if (!Draw_FrontPage((int)(look >> 16), front_list, front_frame)) {
            seg_flush(); /* (all pages are this segment's) */
            Draw_FrontPage((int)(look >> 16), front_list, front_frame);
        }
        front_seen = look;
    }
    if (!seg_cnt) seg_s0 = ds;
    seg_front = 1;
    const uint32_t bits = seg_band_bits(y0, y1);
    seg_mask |= bits;
    seg_ent[seg_cnt].off = (uint32_t)off;
    seg_ent[seg_cnt++].bits = bits;
    FrontPrim* const p = &front_prim[seg_prims++];
    p->at = (u32)off;
    p->state = (u32)(ds.e1 & 0x1FF) << 20;
    p->bands = (2u << ((y1 - ds.ay0) / FRONT_BAND)) - (1u << ((y0 - ds.ay0) / FRONT_BAND));
}
/* A primitive, after seg_extent. 0: it is not for this. */
static int front_add(int off, int n, const SegBox* wr, const SegBox* tx, const SegBox* cl) {
    const int c = (int)(seg_buf[off] >> 24) & 0xFF;
    const SegBox area = {ds.ax0, ds.ay0, ds.ax1, ds.ay1};
    if (!front_fits || c < 0x20 || ((c & 0x60) == 0x40 && (c & 0xC)) || sbox_hit(tx, &area) || sbox_hit(cl, &area) ||
        (off + 12 > seg_len && n < seg_prim_len(seg_buf + off, 12))) /* (cut off) */
        return 0;
    /* (it reads only a part of its page: front_poly shall look for itself) */
    front_put(off, wr->y0, wr->y1,
              ext_tpage < 0 || (u32)ext_tpage << 16 == (front_seen & 0x1FF0000) ? front_seen : (u32)ext_tpage << 16 | FRONT_NO_PALETTE);
    /* (those front_slow would draw are faster in order: 15 bits a texel, or mode 3) */
    if (c >= 0x60 && (c & 6) == 6 && (ext_tpage >> 7 & 3) < 2 && (ext_tpage >> 5 & 3) < 3)
        front_px += (wr->x1 - wr->x0 + 1) * (wr->y1 - wr->y0 + 1);
    else if (c < 0x40 && (c & 6) == 2) /* (a fade, over all of the picture) */
        front_px += (wr->x1 - wr->x0 + 1) * (wr->y1 - wr->y0 + 1) / 2;
    return 1;
}
/* The same for a textured polygon, as nearly all are, without seg_extent: it is
 * enough that its whole texture page is not in the draw area, and which rows it
 * is in. 0: it has to be looked at in full. */
static int front_poly(int off, int c) {
    const u_long* const w = seg_buf + off;
    const int step = 2 + (c >> 4 & 1);
    if (!front_fits || off + 12 > seg_len) return 0;
    const u32 look = (w[2 + step] & 0x1FF0000) | w[2] >> 16;
    if (look != front_seen) {
        const SegBox area = {ds.ax0, ds.ay0, ds.ax1, ds.ay1};
        SegBox tx, cl;
        seg_tex_reads(look >> 16, look & 0xFFFF, 0, 255, 0, 255, &tx, &cl);
        if (sbox_hit(&tx, &area) || sbox_hit(&cl, &area)) return 0;
    }
    /* (a corner's row is over its column, 11 bits with a sign) */
    int y0 = (int)(w[1] << 5), y1 = y0;
    for (int k = c & 8 ? 3 : 2, i = 1 + step; k; k--, i += step) {
        const int y = (int)(w[i] << 5);
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    /* (one that is large, and see-through, is worth it by itself: a title's) */
    if (c & 2 && front_px < FRONT_MIN_PX && (look >> 23 & 3) < 2 && (look >> 21 & 3) < 3) {
        int x0 = (int)(w[1] << 21), x1 = x0;
        for (int k = c & 8 ? 3 : 2, i = 1 + step; k; k--, i += step) {
            const int x = (int)(w[i] << 21);
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
        }
        const int wide = (x1 >> 21) - (x0 >> 21), high = (y1 >> 21) - (y0 >> 21);
        front_px += (wide < ds.ax1 - ds.ax0 ? wide : ds.ax1 - ds.ax0) * (high < ds.ay1 - ds.ay0 ? high : ds.ay1 - ds.ay0) / 2;
    }
    y0 = (y0 >> 21) + front_oy;
    y1 = (y1 >> 21) + front_oy;
    if (y0 < ds.ay0) y0 = ds.ay0;
    if (y1 > ds.ay1) y1 = ds.ay1;
    if (y0 <= y1) front_put(off, y0, y1, look);
    return 1;
}
#endif

/* the drawing command at seg_buf[off] (n words) into the segment */
static void seg_add(int off, int n) {
    const u_long* cmd = seg_buf + off;
    const int c = (int)(cmd[0] >> 24) & 0xFF;
    const int state = c >= 0xE1 && c <= 0xE6;
    SegBox wr, tx, cl;
    uint32_t bits = ~0u;
    int one_band = 0;
#ifdef PSYZ_SOFT_FRONT
    if (front_on && (state ? front_state(cmd[0]) : (c & 0xE4) == 0x24 && front_poly(off, c))) return;
#endif
    if (state && !seg_cnt) {
        seg_ds_update(cmd[0]); /* (the next segment starts from it) */
        return;
    }
    if (!state) {
        if (!seg_extent(cmd, n, &wr, &tx, &cl)) return; /* draws nothing */
#ifdef PSYZ_SOFT_FRONT
        if (front_on) {
            if (front_add(off, n, &wr, &tx, &cl)) return;
            if (seg_front) seg_flush();
        }
#endif
        bits = seg_band_bits(wr.y0, wr.y1);
        /* reads and writes all in one band: one core draws it, after the
         * segment's earlier entries there -- as one worker would */
        uint32_t rbits = 0;
        if (!sbox_empty(&tx)) rbits |= seg_band_bits(tx.y0, tx.y1);
        if (!sbox_empty(&cl)) rbits |= seg_band_bits(cl.y0, cl.y1);
        one_band = !(bits & (bits - 1)) && !(rbits & ~bits);
        if (one_band) {
            /* (no ordering against the other bands: nothing to check) */
        } else if (sbox_hit(&tx, &wr) || sbox_hit(&cl, &wr)) {
#ifdef PSYZ_BAND_DIAG
            {
                static int shown = 24;
                if (shown > 0) {
                    shown--;
                    printf("[bands] self-sampling %02X: writes %d,%d..%d,%d reads %d,%d..%d,%d clut %d,%d..%d,%d "
                           "e1 %03lx w1 %08lx w2 %08lx w3 %08lx\n",
                           c, wr.x0, wr.y0, wr.x1, wr.y1, tx.x0, tx.y0, tx.x1, tx.y1, cl.x0, cl.y0, cl.x1,
                           cl.y1, (unsigned long)(ds.e1 & 0x1FF), (unsigned long)cmd[1],
                           (unsigned long)cmd[2], (unsigned long)(n > 3 ? cmd[3] : 0));
                }
            }
#endif
            /* samples rows it draws: whole, by the lead, in order */
            psyz_seg_self++;
            seg_flush();
            seg_s0 = ds;
            seg_ent[0].off = (uint32_t)off;
            seg_ent[0].bits = bits;
            seg_cnt = 1;
            seg_prims = 1;
            seg_mask = bits;
            sboxes_add(&seg_wr, &wr);
            seg_flush();
            return;
        }
#ifdef PSYZ_SOFT_FRONT
        /* (a palette drawn over ends a segment in any case: until then the
         * rasterizer may have it as it was; seg_flush makes it look again) */
        const int cl_drawn = !sbox_empty(&cl) && sboxes_hit(&cl, &seg_wr);
#else
        const int cl_drawn = !one_band && sboxes_hit(&cl, &seg_wr);
#endif
        if ((!one_band && sboxes_hit(&tx, &seg_wr)) || cl_drawn || sboxes_hit(&wr, &seg_rd)) {
#ifdef PSYZ_BAND_DIAG
            {
                static int shown = 12;
                if (shown > 0) {
                    shown--;
                    printf("[bands] split before %02X: writes %d,%d..%d,%d reads %d,%d..%d,%d | segment boxes "
                           "written %d read %d\n",
                           c, wr.x0, wr.y0, wr.x1, wr.y1, tx.x0, tx.y0, tx.x1, tx.y1, seg_wr.n, seg_rd.n);
                }
            }
#endif
            psyz_seg_hazards++;
            seg_flush();
        }
    }
    if (seg_cnt == SEG_MAX) seg_flush();
    if (!seg_cnt) seg_s0 = ds;
    seg_ent[seg_cnt].off = (uint32_t)off;
    seg_ent[seg_cnt].bits = bits;
    seg_cnt++;
    if (state) {
        seg_ds_update(cmd[0]);
        return;
    }
    seg_mask |= bits;
    seg_prims++;
    sboxes_add(&seg_wr, &wr);
    if (!one_band) {
        /* (a one-band entry's reads come before any later write to its
         * rows: the same band, the same core, in order) */
        sboxes_add(&seg_rd, &tx);
        sboxes_add(&seg_rd, &cl);
    }
}

/* the helper (psyz_raster0): bands from the back of each segment's list */
static void psyz_helper_loop(void) {
    for (;;) {
        uint32_t s = __atomic_load_n(&seg_claim, __ATOMIC_ACQUIRE);
        const uint32_t lo = s & 0xFF, hi = (s >> 8) & 0xFF;
        if (lo >= hi) {
            ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(10));
            continue;
        }
        if (!__atomic_compare_exchange_n(&seg_claim, &s, s - 0x100, 0, __ATOMIC_ACQ_REL,
                                         __ATOMIC_ACQUIRE))
            continue;
        const long long t0 = esp_timer_get_time();
        seg_bands((int)hi - 1, (int)hi, 1);
        psyz_prof_exeq0_us += (unsigned)(esp_timer_get_time() - t0);
        __atomic_add_fetch(&seg_done, 1, __ATOMIC_RELEASE);
    }
}

/* the lead's batch: parse, collect, draw in bands */
static void psyz_lead_exec(u_long* queue_buf, int queue_len) {
    const long long exec_t0 = esp_timer_get_time();
    RECT rect;
    unsigned int x, y;
    sotn_exeque_count++;
    if (psyz_trace_env > 0) {
        printf("[env] --- queue of %d words ---\n", queue_len);
        psyz_trace_env--;
    }
    seg_buf = queue_buf;
    seg_len = queue_len;
#ifdef PSYZ_SOFT_FRONT
    front_on = front_want && front_mem;
    if (!front_on) {
        front_stale = 1;
    } else {
        if (front_stale) Draw_FrontForget();
        front_stale = 0;
        front_seen = ~0u;
        front_look();
    }
#endif
    Draw_SetBand(0, VRAM_H - 1);
    for (int i = 0; i < queue_len; i++) {
        const u_long op = queue_buf[i];
        const int code = (int)(op >> 24) & 0xFF;
        switch (code) {
        case 0x00:
            break;
        case 0x01: /* clear cache: nothing to do here */
            GPU_clear_cache();
            break;
        case 0x02:
            seg_add(i, 3);
            i += 2;
            break;
        case 0x80: /* move image; the GPU truncates coords to 10/9 bits */
            seg_flush();
            rect.x = (short)(queue_buf[i + 1] & 0x3FF);
            rect.y = (short)((queue_buf[i + 1] >> 16) & 0x1FF);
            rect.w = (short)(queue_buf[i + 3] & 0x7FF);
            rect.h = (short)((queue_buf[i + 3] >> 16) & 0x3FF);
            x = queue_buf[i + 2] & 0x3FF;
            y = (queue_buf[i + 2] >> 16) & 0x1FF;
#ifdef PSYZ_SOFT_FRONT
            front_bg_near(rect.x, rect.y, rect.w, rect.h);
            front_bg_near((int)x, (int)y, rect.w, rect.h);
#endif
            Draw_MoveImage(&rect, x, y);
#ifdef PSYZ_SOFT_FRONT
            front_written((int)x, (int)y, rect.w, rect.h);
#endif
            sotn_move_count++;
            i += 3;
            break;
        case 0xA0: { /* an upload inside the display list (see psyz_exec_queue) */
            RECT wrect;
            u32 words;
            seg_flush();
            wrect.x = (short)(queue_buf[i + 1] & 0x3FF);
            wrect.y = (short)((queue_buf[i + 1] >> 16) & 0x1FF);
            wrect.w = (short)(queue_buf[i + 2] & 0x7FF);
            wrect.h = (short)((queue_buf[i + 2] >> 16) & 0x3FF);
            words = ((u32)wrect.w * (u32)wrect.h + 1) / 2;
            if (wrect.w > 0 && wrect.h > 0 && i + 2 + (int)words < queue_len) {
#ifdef PSYZ_SOFT_FRONT
                front_bg_near(wrect.x, wrect.y, wrect.w, wrect.h);
#endif
                Draw_LoadImage(&wrect, (u_long*)&queue_buf[i + 3]);
#ifdef PSYZ_SOFT_FRONT
                front_written(wrect.x, wrect.y, wrect.w, wrect.h);
#endif
            }
            i += 2 + (int)words;
            break;
        }
        case 0xC0: /* read image */
            seg_flush();
#ifdef PSYZ_SOFT_FRONT
            front_bg_draw();
#endif
            GPU_read_image();
            break;
        case 0xE1:
        case 0xE2:
        case 0xE6:
            seg_add(i, 1);
            break;
        case 0xE3:
            { static int b = 6; if (b > 0) { b--;
                printf("[env] E3 area start %d,%d (raw %08lx)\n",
                       (int)op & 0x3FF, (int)(op >> 10) & 0x3FF, (unsigned long)op); } }
            seg_add(i, 1);
            break;
        case 0xE4:
            { static int b = 6; if (b > 0) { b--;
                printf("[env] E4 area end %d,%d (raw %08lx)\n",
                       (int)op & 0x3FF, (int)(op >> 10) & 0x3FF, (unsigned long)op); } }
            seg_add(i, 1);
            break;
        case 0xE5:
            { static int b = 6; if (b > 0) { b--;
                printf("[env] E5 offset %d,%d (raw %08lx)\n",
                       (int)op & 0x7FF, (int)(op >> 11) & 0x7FF, (unsigned long)op); } }
            seg_add(i, 1);
            break;
        default:
            if (code >= 0x20 && code < 0x80) {
                const int n = seg_prim_len(&queue_buf[i], queue_len - i);
                prim_census(&queue_buf[i], code, 1);
                seg_add(i, n);
                i += n - 1;
                break;
            }
            WARNF("unsupported command %02X", code);
            break;
        }
    }
    seg_flush();
    {
        const unsigned us = (unsigned)(esp_timer_get_time() - exec_t0);
        psyz_prof_exeq_us += us;
    }
    {
        /* the helper's share of the bands, for the telemetry; now and then
         * the whole picture on the console */
        static unsigned batches, last[2];
        const unsigned h = psyz_seg_bands[0] - last[0], w = psyz_seg_bands[1] - last[1];
        if (h + w >= 64) {
            psyz_raster_split_row = (int)(h * 100 / (h + w));
            last[0] = psyz_seg_bands[0];
            last[1] = psyz_seg_bands[1];
        }
        if (++batches % 600 == 0) {
            printf("[gpu] bands: %u segments, %u VRAM-dependency splits, %u self-sampling, "
                   "helper %u / lead %u bands, the lead waited %u ms\n",
                   psyz_seg_count, psyz_seg_hazards, psyz_seg_self, psyz_seg_bands[0],
                   psyz_seg_bands[1], (unsigned)(psyz_seg_wait_us / 1000));
#ifdef PSYZ_SOFT_FRONT
            extern unsigned psyz_front_unpacks, psyz_front_evicts;
            printf("[gpu] front to back: picture %u, %u lists, %u strips halved for want of room, %u of 4 rows in order, clearings folded %u drawn %u, "
                   "texture blocks copied %u, pages put out %u\n", front_frame, psyz_front_count, psyz_front_split, psyz_front_rest,
                   psyz_front_bg_folded, psyz_front_bg_drawn, psyz_front_unpacks, psyz_front_evicts);
#endif
        }
    }
}

#ifdef PSYZ_BAND_CHECK
/* development: every batch drawn by one worker, then again in bands from the
 * same VRAM (front to back where it is asked for), and the two compared over
 * the whole of VRAM */
static u16 *chk_pre, *chk_one;
static unsigned chk_batches, chk_bad;
static void psyz_band_check_free(void) {
    free(chk_pre);
    free(chk_one);
    chk_pre = chk_one = NULL;
}
static void psyz_band_check(u_long* buf, int len) {
    extern unsigned short* g_RawVram;
    void Draw_FlushCaches(void);
    const size_t bytes = (size_t)VRAM_W * VRAM_H * 2;
    if (!chk_pre) {
        chk_pre = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM);
        chk_one = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM);
        if (!chk_pre || !chk_one) {
            printf("[bandchk] no memory: checks off\n");
            free(chk_pre);
            free(chk_one);
            chk_pre = chk_one = NULL;
        }
    }
    if (!chk_pre) {
        psyz_lead_exec(buf, len);
        return;
    }
    memcpy(chk_pre, g_RawVram, bytes);
#ifdef PSYZ_SOFT_FRONT
    /* (a clearing that waits for its list: the reference has it drawn) */
    if (front_bg.on) front_bg_rows(&front_bg.a, front_bg.a.y0, front_bg.a.y1, front_bg.colour);
#endif
    const SegState ds0 = ds;
    seg_ds_apply(&ds); /* (the lead only does with its next segment) */
    psyz_exec_queue(buf, len, 0, VRAM_H - 1);
    ds = ds0;
    memcpy(chk_one, g_RawVram, bytes);
    memcpy(g_RawVram, chk_pre, bytes);
    Draw_FlushCaches();
    seg_ds_apply(&ds); /* the state the batch started from */
    psyz_lead_exec(buf, len);
    unsigned diff = 0, fx = 0, fy = 0;
    for (unsigned k = 0; k < VRAM_W * VRAM_H; k++) {
        u16 got = g_RawVram[k];
#ifdef PSYZ_SOFT_FRONT
        if (front_bg.on && (int)(k % VRAM_W) >= front_bg.a.x0 && (int)(k % VRAM_W) <= front_bg.a.x1 &&
            (int)(k / VRAM_W) >= front_bg.a.y0 && (int)(k / VRAM_W) <= front_bg.a.y1)
            got = front_bg.colour;
#endif
        if (got != chk_one[k]) {
            if (!diff) fx = k % VRAM_W, fy = k / VRAM_W;
            diff++;
        }
    }
    chk_batches++;
    if (diff) {
        chk_bad++;
        if (chk_bad <= 20)
            printf("[bandchk] batch %u (%d words): %u pixels differ, the first at %u,%u\n",
                   chk_batches, len, diff, fx, fy);
        memcpy(g_RawVram, chk_one, bytes); /* carry on from the reference */
        Draw_FlushCaches();
#ifdef PSYZ_SOFT_FRONT
        front_stale = 1;
        front_bg.on = 0;
#endif
    }
    if (chk_batches % 300 == 0)
        printf("[bandchk] %u batches checked, %u differ (segments %u, splits %u, self %u)\n",
               chk_batches, chk_bad, psyz_seg_count, psyz_seg_hazards, psyz_seg_self);
#ifdef PSYZ_SOFT_FRONT
    if (chk_batches % 300 == 0)
        printf("[bandchk] front to back: %u segments of %u primitives, %u bands did not fit an arena\n",
               psyz_front_count, psyz_front_prims, psyz_front_rest);
#endif
}
#endif
#endif
static int psyz_exec_queue(u_long* queue_buf, int queue_len, int band_y0, int band_y1) {
    RECT rect;
    unsigned int x, y;
    extern long long esp_timer_get_time(void);
    const long long exec_t0 = esp_timer_get_time();
    const int core = (int)esp_cpu_get_core_id();
    if (core == 1) {
        sotn_exeque_count++;
        if (psyz_trace_env > 0) {
            printf("[env] --- queue of %d words ---\n", queue_len);
            psyz_trace_env--;
        }
    }
    Draw_SetBand(band_y0, band_y1);
#else
int Psyz_GpuExeque() {
    RECT rect;
    unsigned int x, y;
#endif
    Draw_ResetBuffer();
    for (int i = 0; i < queue_len; i++) {
        u_long op = queue_buf[i];
        int code = (int)(queue_buf[i] >> 24) & 0xFF;
        // https://psx-spx.consoledev.net/graphicsprocessingunitgpu/#gpu-render-polygon-commands
        switch (code) {
        case 0x00:
            // empty?!
            break;
        case 0x01: // clear cache
            GPU_clear_cache();
            break;
        case 0x02: // frame buffer rectangle draw
            rect.x = (short)(queue_buf[i + 1] & 0xFFFF);
            rect.y = (short)((queue_buf[i + 1] >> 16) & 0xFFFF);
            rect.w = (short)(queue_buf[i + 2] & 0xFFFF);
            rect.h = (short)((queue_buf[i + 2] >> 16) & 0xFFFF);
            Draw_ClearImage(
                &rect, (u_char)(op & 0xFF), (u_char)((op >> 8) & 0xFF),
                (u_char)((op >> 16) & 0xFF));
            i += 2;
            break;
        case 0x80: // move image; the GPU truncates coords to 10/9 bits
            rect.x = (short)(queue_buf[i + 1] & 0x3FF);
            rect.y = (short)((queue_buf[i + 1] >> 16) & 0x1FF);
            rect.w = (short)(queue_buf[i + 3] & 0x7FF);
            rect.h = (short)((queue_buf[i + 3] >> 16) & 0x3FF);
            x = queue_buf[i + 2] & 0x3FF;
            y = (queue_buf[i + 2] >> 16) & 0x1FF;
#ifdef ESP_PLATFORM
            /* one worker moves, after both have drawn everything before it
             * and before either draws anything after it */
            Psyz_GpuBarrier();
            if (exec_workers != 2 || core == 1) {
                Draw_MoveImage(&rect, x, y);
            }
            Psyz_GpuBarrier();
            if (core == 1) {
                sotn_move_count++;
            }
#else
            Draw_MoveImage(&rect, x, y);
#endif
            i += 3; // consume the three parameter words or the parser
                    // re-reads them as opcodes and desyncs the stream
            break;
        case 0xA0: // write image: inline texture upload inside the display
                   // list. MGS's libdg streams stage textures this way, so an
                   // unhandled A0 leaves its pixel payload in the stream and
                   // the parser reads pixels as opcodes -- the screen fills
                   // with marching diagonal garbage as the queue desyncs.
        {
            RECT wrect;
            u32 words;
            wrect.x = (short)(queue_buf[i + 1] & 0x3FF);
            wrect.y = (short)((queue_buf[i + 1] >> 16) & 0x1FF);
            wrect.w = (short)(queue_buf[i + 2] & 0x7FF);
            wrect.h = (short)((queue_buf[i + 2] >> 16) & 0x3FF);
            words = ((u32)wrect.w * (u32)wrect.h + 1) / 2;
            if (wrect.w > 0 && wrect.h > 0 && i + 2 + (int)words < queue_len) {
                Draw_LoadImage(&wrect, (u_long*)&queue_buf[i + 3]);
            }
            i += 2 + (int)words; // consume header + pixel payload
            break;
        }
        case 0xC0: // read image
#ifdef ESP_PLATFORM
            Psyz_GpuBarrier();
            if (exec_workers != 2 || core == 1) {
                GPU_read_image();
            }
            Psyz_GpuBarrier();
#else
            GPU_read_image();
#endif
            break;
        case 0xE1:
#ifdef ESP_PLATFORM
            seg_ds_update(op);
#endif
            Draw_SetTexpageMode((ParamDrawTexpageMode*)&op);
            break;
        case 0xE2:
            // https://psx-spx.consoledev.net/graphicsprocessingunitgpu/#gp0e2h-texture-window-setting
            Draw_SetTextureWindow(
                (op & 0x1F) * 8 - 1, ((op >> 5) & 0x1F) * 8 - 1,
                ((op >> 10) & 0x1F) * 8, ((op >> 15) & 0x1F) * 8);
            break;
        case 0xE3:
#ifdef ESP_PLATFORM
            { static int b = 6; if (b > 0) { b--;
                printf("[env] E3 area start %d,%d (raw %08lx)\n",
                       (int)op & 0x3FF, (int)(op >> 10) & 0x3FF,
                       (unsigned long)op); } }
#endif
#ifdef ESP_PLATFORM
            seg_ds_update(op);
#endif
            Draw_SetAreaStart((int)op & 0x3FF, (int)(op >> 10) & 0x3FF);
            break;
        case 0xE4:
#ifdef ESP_PLATFORM
            { static int b = 6; if (b > 0) { b--;
                printf("[env] E4 area end %d,%d (raw %08lx)\n",
                       (int)op & 0x3FF, (int)(op >> 10) & 0x3FF,
                       (unsigned long)op); } }
#endif
#ifdef ESP_PLATFORM
            seg_ds_update(op);
#endif
            Draw_SetAreaEnd((int)op & 0x3FF, (int)(op >> 10) & 0x3FF);
            break;
        case 0xE5:
#ifdef ESP_PLATFORM
            { static int b = 6; if (b > 0) { b--;
                printf("[env] E5 offset %d,%d (raw %08lx)\n",
                       (int)op & 0x7FF, (int)(op >> 11) & 0x7FF,
                       (unsigned long)op); } }
#endif
#ifdef ESP_PLATFORM
            seg_ds_update(op);
#endif
            Draw_SetOffset((int)op & 0x7FF, (int)(op >> 11) & 0x7FF);
#ifdef ESP_PLATFORM
            if (psyz_trace_env > 0) {
                printf("[env] q%d/%d E5 offset %d,%d\n", i, queue_len, (int)op & 0x7FF,
                       (int)(op >> 11) & 0x7FF);
            }
#endif
            break;
        case 0xE6:
#ifdef ESP_PLATFORM
            if (psyz_trace_env > 0) {
                printf("[env] q%d/%d E6 mask set %d check %d\n", i, queue_len, (int)(op & 1),
                       (int)((op >> 1) & 1));
            }
#endif
#ifdef ESP_PLATFORM
            seg_ds_update(op);
#endif
            Draw_SetMask(!!(op & 1), !!(op & 2));
            break;
        default:
            if (code >= 0x20 && code < 0x80) {
#ifdef ESP_PLATFORM
                prim_census(&queue_buf[i], code, core);
#endif
#ifdef PSYZ_BAND_CHECK
                {
                    /* the reference sees each palette as VRAM has it; a build
                     * without the check keeps one that is drawn over until
                     * the next upload, move or fill, in this loop only */
                    void Draw_FlushCaches(void);
                    Draw_FlushCaches();
                }
#endif
                i += Draw_PushPrim(&queue_buf[i], queue_len - i) - 1;
                break;
            }
            WARNF("unsupported command %02X", code);
#ifdef ESP_PLATFORM
            {
                // stream forensics: an unknown opcode usually means the
                // stream desynced a few words earlier - dump the window
                static int dumps;
                if (dumps < 4) {
                    dumps++;
                    int lo = i >= 8 ? i - 8 : 0;
                    int hi = i + 8 <= queue_len ? i + 8 : queue_len;
                    printf("gpuq desync @%d/%d:", i, queue_len);
                    for (int k = lo; k < hi; k++) {
                        printf(" %08lx%s", (unsigned long)queue_buf[k],
                               k == i ? "*" : "");
                    }
                    printf("\n");
                }
            }
#endif
        }
    }
    Draw_FlushBuffer();
    Draw_ExequeSync();
#ifdef ESP_PLATFORM
    Draw_SetBand(0, VRAM_H - 1);
    {
        const unsigned us = (unsigned)(esp_timer_get_time() - exec_t0);
        exec_us_c[core] = us;
        if (core == 1) {
            psyz_prof_exeq_us += us;
        } else {
            psyz_prof_exeq0_us += us;
        }
    }
#else
    queue_len = 0;
#endif
    return 0;
}

#ifdef ESP_PLATFORM
// A corrupt chain link must not walk the parser into unmapped space: prims
// legitimately live in PSRAM (game buffers) or internal DRAM statics.
static inline int prim_ptr_ok(const void* p) {
    // mapped windows only: external RAM (game buffers, and the flash rodata
    // when it runs XIP from PSRAM) and internal DRAM statics; anything else
    // faults on access. The windows differ per chip (ESP32-S3: 0x3C000000 /
    // 0x3FC80000, ESP32-P4: 0x48000000 / 0x4FF00000), so ask the SoC layer.
    return esp_ptr_external_ram(p) || esp_ptr_in_dram(p);
}
#else
#define prim_ptr_ok(p) 1
#endif

static int GPU_Enqueue(u_long p1, u_long p2) {
    int mask = (int)p2;
    if (mask) {
        WARNF("mask not supported (mask:%08X)", mask);
    }
    DR_ENV* env = (DR_ENV*)(uintptr_t)p1;
    DR_ENV* prev_env = NULL;
#ifdef ESP_PLATFORM
    int walked = 0;
    enqueue_in_progress = 1;
#endif
    while (1) {
        if (!prim_ptr_ok(env)) {
            WARNF("prim chain walked to %p (bad link stored at %p) - rest "
                  "of OT dropped",
                  (void*)env, (void*)prev_env);
#ifdef ESP_PLATFORM
            if (prev_env) {
                /* the packet that carried the bad link, and the words before
                 * it: a texpage or mask command word in a link means a
                 * packet was allocated with the console's 4-byte-tag size */
                static int dumps = 4;
                if (dumps > 0) {
                    const u32* w = (const u32*)prev_env - 40;
                    dumps--;
                    printf("[gpu] OT %p: words around %p (link #%d):", (void*)(uintptr_t)p1,
                           (void*)prev_env, walked);
                    for (int k = 0; k < 52; k++) {
                        printf(" %08lx%s", (unsigned long)w[k], k == 40 ? "*" : "");
                    }
                    printf("\n");
                }
            }
#endif
            break;
        }
        prev_env = env;
#ifdef ESP_PLATFORM
        walked++;
        {
            /* a MoveImage / DR_MOVE packet (0x01 cache clear then 0x80) or a
             * StoreImage (0xC0): VRAM-to-VRAM work that one worker must do
             * before the other draws from it -> this batch runs single */
            const int c0 = (int)(getcode(env) & 0xFF);
            if ((c0 == 0x01 && env->len > 2) || c0 == 0xC0) {
                queue_has_move = 1;
            }
        }
        if ((getcode(env) & 0xFF) == 0 && env->len > 2) { /* 0x01 (cache clear) heads a MoveImage */
            // a multi-word packet with command byte 0: not a legal prim.
            // Its ADDRESS names the producer via the symbol table.
            static int zero_log = 8;
            if (zero_log > 0) {
                zero_log--;
                u32* w = (u32*)env;
                printf("[gpu] code-0 prim at %p:", (void*)env);
                for (int k = 0; k < 14; k++) {
                    printf(" %08lx", (unsigned long)w[k]);
                }
                printf("\n");
            }
        }
#endif
        if (env->len > 0x100) {
            // no legit primitive is this long: drop it WITHOUT advancing
            // queue_len, or the queue walks off into unmapped memory.
            // Logging every drop stalls the frame on slow consoles - count
            // instead (surfaced in the ESP frame telemetry).
#ifdef ESP_PLATFORM
            {
                extern unsigned sotn_pkt_drops;
                static int drop_log = 12;
                sotn_pkt_drops++;
                if (drop_log > 0) {
                    drop_log--;
                    WARNF("dropped pkt at %p: len 0x%X code 0x%02X",
                          (void*)env, (unsigned)env->len,
                          (unsigned)(getcode(env) & 0xFF));
                }
            }
#else
            ERRORF("packet 0x%X long, likely corrupted - dropped", env->len);
#endif
            if (isendprim(env)) {
                break;
            }
            env = (DR_ENV*)nextPrim(env);
            continue;
        }
        if (queue_len + env->len > QUEUE_CAP) {
            // drain and RETRY this packet: falling through without copying
            // would still bump queue_len and enqueue garbage words
            INFOF("GPU queue full, calling exeque");
            Psyz_GpuExeque();
            continue;
        }
        if (sizeof(u_long) == 4) {
            // this is fine on 32-bit systems
            memcpy(queue_buf + queue_len, env->code, env->len * sizeof(u_long));
        } else if (sizeof(u_long) == 8) {
            // Wow okay, this part is uuuugly...
            // Gpu code is usually written to a u_long array, which will work
            // fine on both 32-bit and 64-bit compiled code.
            // But primitives are mapped from structs, we need to align the data
            int code = getcode(env) & ~3;
            if (code >= 0x20 && code < 0x80) {
                // it is a prim, we need to split
                u32* prim_data = (u32*)env->code;
                for (u_long i = 0; i < env->len; i++) {
                    queue_buf[queue_len + i] = prim_data[i];
                }
            } else if (env->len > 0) {
                // TODO this is a temporary solution:
                // if gpu commands get merged with primitives, this will not
                // work
                memcpy(queue_buf + queue_len, env->code,
                       env->len * sizeof(u_long));
            }
        }
        queue_len += (int)env->len;
        if (isendprim(env)) {
            break;
        }
        env = (DR_ENV*)nextPrim(env);
    }
#ifdef ESP_PLATFORM
    /* an ordering table is a whole frame: start drawing it now, while the
     * game goes on to build the next one (the submit clears the flag) */
    Psyz_GpuExeque();
    enqueue_in_progress = 0;
#endif
    return 0;
}
static int GPU_DataWrite(u_long p1, u_long p2) {
#ifdef ESP_PLATFORM
    extern long long esp_timer_get_time(void);
    long long t = esp_timer_get_time();
    {
        /* Queue the upload behind the draws that precede it, as the GPU's
         * own 0xA0 packet with the pixels inline: the caller may reuse its
         * buffer the moment we return (on the console a DMA had to finish
         * first, but the sources are not that careful). An upload too big
         * for the queue waits for the worker and goes straight to VRAM. */
        const RECT* r = (const RECT*)(uintptr_t)p1;
        int words = ((int)r->w * (int)r->h + 1) / 2;
        int need = words + 3;
        if (p2 != 0 && r->w > 0 && r->h > 0 && need <= QUEUE_CAP / 2) {
            /* (a null source -- the menu's "nouse" slots do this -- takes the
             * direct path, which has always tolerated it) */
            if (queue_len + need > QUEUE_CAP) {
                Psyz_GpuExeque();
            }
            enqueue_in_progress = 1;
            queue_buf[queue_len] = 0xA0000000u;
            queue_buf[queue_len + 1] =
                ((u_long)(r->y & 0x1FF) << 16) | (u_long)(r->x & 0x3FF);
            queue_buf[queue_len + 2] =
                ((u_long)(r->h & 0x3FF) << 16) | (u_long)(r->w & 0x7FF);
            memcpy(&queue_buf[queue_len + 3], (const void*)(uintptr_t)p2,
                   (size_t)words * 4u);
            queue_len += need;
            enqueue_in_progress = 0;
        } else {
            Psyz_GpuSync();
            Draw_LoadImage((RECT*)(uintptr_t)p1, (u_long*)(uintptr_t)p2);
#ifdef PSYZ_SOFT_FRONT
            front_written(r->x, r->y, r->w, r->h);
#endif
        }
    }
#else
    Psyz_GpuExeque();
    Draw_LoadImage((RECT*)(uintptr_t)p1, (u_long*)(uintptr_t)p2);
#endif
#ifdef ESP_PLATFORM
    psyz_prof_load_us += (unsigned)(esp_timer_get_time() - t);
    psyz_prof_load_n++;
    {
        /* who loads an image every frame in steady state? */
        static unsigned calls;
        calls++;
        if (calls > 400 && calls <= 406) {
            const RECT* r = (const RECT*)(uintptr_t)p1;
            printf("[load] rect %d,%d %dx%d\n", r->x, r->y, r->w, r->h);
        }
    }
#endif
    return 0;
}
static int GPU_DataRead(u_long p1, u_long p2) {
#ifdef ESP_PLATFORM
    Psyz_GpuSync(); /* the read must see every queued draw */
#else
    Psyz_GpuExeque();
#endif
    Draw_StoreImage((RECT*)(uintptr_t)p1, (u_long*)(uintptr_t)p2);
    return 0;
}

static int _param(int x) { return 0; }
static int psyz_addque2(
    int (*exec)(u_long p1, u_long p2), u_long p1, int len, u_long p2) {
    return exec(p1, p2);
}
static int psyz_addque(
    int (*exec)(u_long p1, u_long p2), u_long p1, u_long p2) {
    return psyz_addque2(exec, p1, 0, p2);
}

// psyz_clr is very similar to _clr from libgpu/sys.c
static DR_ENV clear_cmd;
static int psyz_clr(RECT* rect, u32 color) {
    const u32 wh = get_vram_wh();
    const unsigned short w = wh & 0xFFFF;
    const unsigned short h = wh >> 16;
    rect->w = CLAMP(rect->w, 0, w - 1);
    rect->h = CLAMP(rect->h, 0, h - 1);

    setlen(&clear_cmd, 5);
    clear_cmd.code[0] = 0xE6000000; // mask bit setting
    clear_cmd.code[1] = 0xE1000000 | GPU_STATUS & 0x7FF | (color >> 0x1F) << 10;
    clear_cmd.code[2] = (color & 0xFFFFFF) | 0x02000000;
    clear_cmd.code[3] = (u_long) * (u32*)&rect->x;
    clear_cmd.code[4] = (u_long) * (u32*)&rect->w;
    termPrim(&clear_cmd);
    GPU_Enqueue((u_long)&clear_cmd, 0);
    return 0;
}

void Psyz_GpuDisplayCommand(unsigned int cmd) {
    unsigned char op = (cmd >> 24) & 0x3F;
    switch (op) {
    case 0:
        Draw_Reset();
        break;
    case 1:
        LOG_ONCE("Reset FIFO not implemented");
        break;
    case 2:
        LOG_ONCE("Ack IRQ not implemented");
        break;
    case 3:
        Draw_DisplayEnable(!(cmd & 1));
        break;
    case 4:
        LOG_ONCE("DMA direction not implemented");
        break;
    case 5:
        Draw_DisplayArea(cmd & 0x3FF, (cmd >> 10) & 0x3FF);
        break;
    case 6:
        Draw_DisplayHorizontalRange(cmd & 0xFFF, (cmd >> 12) & 0xFFF);
        break;
    case 7:
        Draw_DisplayVerticalRange(cmd & 0x3FF, (cmd >> 10) & 0x3FF);
        break;
    case 8:
        cmd &= 0xFFFFFF;
        Draw_SetDisplayMode((DisplayMode*)&cmd);
        break;
    default:
        WARNF("unhandled ctl %02X (%08X)", op, cmd);
        break;
    }
}
static int psyz_cwb() {
    NOT_IMPLEMENTED;
    return 0;
}
static int psyz_getctl(int _) {
    NOT_IMPLEMENTED;
    return 0;
}
static void psyz_otc(OT_TYPE* ot, s32 n) {
    // The PSX built the reverse-linked table with the OTC DMA (channel 6); this
    // is that DMA in software: entry i links to entry i-1 and entry 0 carries
    // the terminator (ClearOTagR's caller may re-link entry 0 afterwards).
    // SOTN never hits this path -- it clears forward with ClearOTag -- so the
    // stub only became load-bearing with MGS, whose libdg clears reversed.
    s32 i;
    for (i = n - 1; i > 0; i--) {
        setlen(ot + i, 0);
        setaddr(ot + i, ot + i - 1);
    }
    setlen(ot, 0);
    setaddr(ot, 0xFFFFFF);
}
static int psyz_param(int _) {
    NOT_IMPLEMENTED;
    return 0;
}
static int psyz_reset(int _) { return GPU_V0; }
static u_long psyz_status(void) {
    NOT_IMPLEMENTED;
    return 0;
}
static int psyz_sync(int mode) {
    // see decomp/src/libgpu/sys.c
    // mode 0 waits until all the queue is drawn on screen
    // mode 1 process the queue and return how many elements have been queued
    // return -1 if GPU has timed out
    // but on PC the implementation is much simpler as it's always synced
#ifdef ESP_PLATFORM
    if (mode == 1) {
        /* The game asks this from its vsync callback and SKIPS the vblank
         * when the GPU is busy (a console GPU that has not finished within
         * a frame means the frame is lost). The worker is busy most of the
         * time by design -- that is the overlap we want -- so answer "idle":
         * the frame swap waits for the worker before showing a buffer, which
         * is the guarantee the check was standing in for. */
        Psyz_GpuPoll();
        return 0;
    }
    Psyz_GpuSync();
    return 0;
#else
    Psyz_GpuExeque();
    return 0;
#endif
}

int psyz_gpu_version(int mode) { return GPU_V0; }

// forwards raw GP0 words into the internal queue, then trigger execution.
void Psyz_GpuWriteGP0(unsigned int word) {
    if (queue_len >= (int)QUEUE_CAP) {
        WARNF("GPU queue full");
        return;
    }
    queue_buf[queue_len++] = (u_long)word;
}

void GPU_cw(u_long* param) {
    struct Gpu* gpu = (struct Gpu*)param;
    gpu->ver = "psyz";
    gpu->addque = psyz_addque;
    gpu->addque2 = psyz_addque2;
    gpu->clr = psyz_clr;
    gpu->ctl = Psyz_GpuDisplayCommand;
    gpu->cwb = psyz_cwb;
    gpu->cwc = GPU_Enqueue;
    gpu->drs = GPU_DataRead;
    gpu->dws = GPU_DataWrite;
    gpu->exeque = Psyz_GpuExeque;
    gpu->getctl = psyz_getctl;
    gpu->otc = psyz_otc;
    gpu->param = psyz_param;
    gpu->reset = psyz_reset;
    gpu->status = psyz_status;
    gpu->sync = psyz_sync;
}

// these are not yet decompiled
int _addque2() { return 0; }
int _exeque() { return 0; }
int get_alarm(void) { return 0; }
