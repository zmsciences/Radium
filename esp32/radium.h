// radium.h: runs a Radium model from one int8 file. plain C++, no libraries, works on a PC and
// on an ESP32-S3.
//
// the engine never copies the weights. it points straight into the file, so on the ESP32 they can
// stay in flash. it never calls malloc either: you hand it the memory it needs.
//
//     Radium r;
//     const char *err = radium_open(&r, file, file_size);      // nullptr = ok
//     radium_set_memory(&r, big, small);                       // sizes: see the two functions
//     float *logits = radium_step(&r, token);                  // one score per possible next token
//
// names: V = vocab, C = d_model, H = C / n_heads, T = tokens so far

#pragma once
#include <stddef.h>
#include <stdint.h>

enum { RADIUM_EOT = 0, RADIUM_UNK = 1, RADIUM_FIRST_BYTE = 2, RADIUM_FIRST_MERGE = 258, RADIUM_MAX_LAYERS = 16 };

// an int8 matrix. the real weight is q[r * cols + c] * scale[r]
struct Matrix {
    const float *scale;  // [rows]
    const int8_t *q;     // [rows * cols]
    int rows, cols;
};

struct Norm {
    const float *scale, *shift;  // [C] each
};

struct Block {
    Norm norm1;
    Matrix query, key, value, proj;  // all heads stacked: rows h*H .. h*H+H-1 belong to head h
    Norm norm2;
    Matrix up, down;
};

struct Radium {
    // sizes, from the file
    int vocab, ctx, d_model, n_heads, n_layers, n_merges;

    // pointers into the file
    const uint32_t *text_start;  // [V + 1]
    const uint8_t *text;
    const uint16_t *merges;  // [n_merges * 2]
    Matrix tok_emb, pos_emb;
    Block blocks[RADIUM_MAX_LAYERS];
    Norm norm;
    Matrix to_logits;

    // working memory
    float *keys, *values;            // [n_layers * ctx * C] each, the notes from earlier tokens
    float *x, *y, *q, *att, *wide;   // [C] [C] [C] [ctx] [4C]
    float *logits;                   // [V]
    int pos;                         // how many tokens it has read, 0..ctx
};

const char *radium_open(Radium *r, const void *file, size_t size);

// "big" is read once per token and fits in slow memory (PSRAM), "small" is used constantly
size_t radium_big_bytes(const Radium *r);
size_t radium_small_bytes(const Radium *r);
void radium_set_memory(Radium *r, void *big, void *small);

// forget everything and start a new story
void radium_reset(Radium *r);

// read one token, return the scores [V] for the one after it. nullptr if ctx tokens were already read
float *radium_step(Radium *r, int token);

// pick a token from the scores. changes logits. top_k is capped at 64, 1 = always the most likely
int radium_pick(Radium *r, float *logits, float temperature, int top_k, uint32_t *rng);

// text -> tokens. returns how many, or -1 if they don't fit in max_out
int radium_encode(const Radium *r, const char *text, uint16_t *out, int max_out);

// the bytes of one token. not zero terminated, and it can be only part of a character
const uint8_t *radium_token_text(const Radium *r, int token, int *len);
