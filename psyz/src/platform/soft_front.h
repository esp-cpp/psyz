// PSY-Z software rasterizer - a whole list of primitives, front to back: what a
// shell needs of soft_front.inc.c (which tells what it is), when it is not in
// the same file.

#ifndef PSYZ_SOFT_FRONT_H
#define PSYZ_SOFT_FRONT_H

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
    u16 sets;   // the mask bit, if each pixel gets it
    u32 number;
} FrontList;

int Draw_FrontInit(void);
void** Draw_FrontSlot(void);
void Draw_FrontFree(void);
void Draw_FrontTexels(void* memory, int pages);
int Draw_FrontPage(int tpage, u32 list, u32 frame);
void Draw_FrontWritten(int x, int y, int w, int h);
void Draw_PalettesWritten(int x, int y, int w, int h);
void Draw_FrontMoreTexels(void* memory, int pages);
void Draw_FrontForget(void);
int Draw_FrontBegin(FrontList* q, u32* arena);
int Draw_FrontRows(const FrontList* q, int y0, int y1, u32* arena, u32 arena_words);
#ifdef FRONT_PACKED
#define FRONT_PAGE 0x8000 /* bytes of a texture page, for Draw_FrontTexels */
#else
#define FRONT_PAGE 0x10000
#endif

#endif
