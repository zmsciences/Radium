#include "radium.h"

#include <math.h>
#include <string.h>

// ---- opening the file ----

// walks through the file, array by array, the same way export_q8.py wrote it
struct Reader {
    const uint8_t *base;
    size_t size, at;
    bool ok;
};

static const void *take(Reader *f, size_t bytes) {
    f->at = (f->at + 15) & ~(size_t)15;  // every array starts at a multiple of 16
    if (!f->ok || f->at > f->size || bytes > f->size - f->at) {
        f->ok = false;
        return nullptr;
    }
    const void *p = f->base + f->at;
    f->at += bytes;
    return p;
}

static Matrix take_matrix(Reader *f, int rows, int cols) {
    Matrix m;
    m.scale = (const float *)take(f, rows * sizeof(float));
    m.q = (const int8_t *)take(f, (size_t)rows * cols);
    m.rows = rows;
    m.cols = cols;
    return m;
}

static Norm take_norm(Reader *f, int C) {
    Norm n;
    n.scale = (const float *)take(f, C * sizeof(float));
    n.shift = (const float *)take(f, C * sizeof(float));
    return n;
}

const char *radium_open(Radium *r, const void *file, size_t size) {
    memset(r, 0, sizeof *r);
    if (size < 32 || memcmp(file, "RAD1", 4) != 0) return "not a radium.bin file";
    if ((uintptr_t)file % 4 != 0) return "the file has to start at a multiple of 4 in memory";

    uint32_t h[7];
    memcpy(h, (const uint8_t *)file + 4, sizeof h);
    // limits far above anything we'd run, so a broken file can't overflow the math below
    if (h[0] < RADIUM_FIRST_MERGE || h[0] > 65536 || h[1] < 1 || h[1] > 8192 || h[2] < 1 || h[2] > 4096 ||
        h[3] < 1 || h[2] % h[3] != 0 || h[4] < 1 || h[4] > RADIUM_MAX_LAYERS || h[5] != h[0] - RADIUM_FIRST_MERGE)
        return "the sizes in the file make no sense";
    r->vocab = h[0];
    r->ctx = h[1];
    r->d_model = h[2];
    r->n_heads = h[3];
    r->n_layers = h[4];
    r->n_merges = h[5];
    const int V = r->vocab, C = r->d_model;

    Reader f = {(const uint8_t *)file, size, 32, true};
    r->text_start = (const uint32_t *)take(&f, (V + 1) * sizeof(uint32_t));
    r->text = (const uint8_t *)take(&f, h[6]);
    r->merges = (const uint16_t *)take(&f, r->n_merges * 2 * sizeof(uint16_t));
    r->tok_emb = take_matrix(&f, V, C);
    r->pos_emb = take_matrix(&f, r->ctx, C);
    for (int n = 0; n < r->n_layers; n++) {
        Block *b = &r->blocks[n];
        b->norm1 = take_norm(&f, C);
        b->query = take_matrix(&f, C, C);
        b->key = take_matrix(&f, C, C);
        b->value = take_matrix(&f, C, C);
        b->proj = take_matrix(&f, C, C);
        b->norm2 = take_norm(&f, C);
        b->up = take_matrix(&f, 4 * C, C);
        b->down = take_matrix(&f, C, 4 * C);
    }
    r->norm = take_norm(&f, C);
    r->to_logits = take_matrix(&f, V, C);
    if (!f.ok || f.at != size) return "the file is cut off or has extra data";

    for (int i = 0; i < V; i++)
        if (r->text_start[i] > r->text_start[i + 1]) return "the token table is broken";
    if (r->text_start[V] != h[6]) return "the token table is broken";
    return nullptr;
}

// ---- memory ----

size_t radium_big_bytes(const Radium *r) {
    return (size_t)2 * r->n_layers * r->ctx * r->d_model * sizeof(float);
}

size_t radium_small_bytes(const Radium *r) {
    return (size_t)(7 * r->d_model + r->ctx + r->vocab) * sizeof(float);
}

void radium_set_memory(Radium *r, void *big, void *small) {
    r->keys = (float *)big;
    r->values = r->keys + (size_t)r->n_layers * r->ctx * r->d_model;
    float *p = (float *)small;
    r->x = p, p += r->d_model;
    r->y = p, p += r->d_model;
    r->q = p, p += r->d_model;
    r->wide = p, p += 4 * r->d_model;
    r->att = p, p += r->ctx;
    r->logits = p;
    radium_reset(r);
}

void radium_reset(Radium *r) { r->pos = 0; }

// ---- the math. same steps as model.py, for one token at a time ----

// out[rows] = m @ in[cols]. almost all of the time is spent in this inner loop
static void matmul(float *out, const Matrix *m, const float *in) {
    const int8_t *q = m->q;
    for (int r = 0; r < m->rows; r++, q += m->cols) {
        float sum = 0;
        for (int c = 0; c < m->cols; c++) sum += q[c] * in[c];
        out[r] = sum * m->scale[r];
    }
}

static void add_row(float *out, const Matrix *m, int row) {
    const int8_t *q = m->q + (size_t)row * m->cols;
    for (int c = 0; c < m->cols; c++) out[c] += q[c] * m->scale[row];
}

static void layer_norm(float *out, const Norm *n, const float *in, int C) {
    float mean = 0, var = 0;
    for (int i = 0; i < C; i++) mean += in[i];
    mean /= C;
    for (int i = 0; i < C; i++) var += (in[i] - mean) * (in[i] - mean);
    const float div = 1.0f / sqrtf(var / C + 1e-5f);
    for (int i = 0; i < C; i++) out[i] = (in[i] - mean) * div * n->scale[i] + n->shift[i];
}

static void softmax(float *a, int n) {
    // subtracting the biggest one first changes nothing in the result, but keeps expf from overflowing
    float max = a[0], sum = 0;
    for (int i = 1; i < n; i++)
        if (a[i] > max) max = a[i];
    for (int i = 0; i < n; i++) sum += a[i] = expf(a[i] - max);
    for (int i = 0; i < n; i++) a[i] /= sum;
}

// x += attention(norm1(x)). model.py does all T tokens at once with (T, T) scores. here we only
// have the newest token, so it's one row of that table. the keys and values of older tokens never
// change, so we keep them (the "kv cache") instead of calculating them again
static void attention(Radium *r, int layer) {
    const Block *b = &r->blocks[layer];
    const int C = r->d_model, H = C / r->n_heads, t = r->pos;
    float *keys = r->keys + (size_t)layer * r->ctx * C;      // [ctx][C]
    float *values = r->values + (size_t)layer * r->ctx * C;  // [ctx][C]

    layer_norm(r->y, &b->norm1, r->x, C);
    matmul(r->q, &b->query, r->y);
    matmul(keys + (size_t)t * C, &b->key, r->y);
    matmul(values + (size_t)t * C, &b->value, r->y);

    float *out = r->y;  // done with the normed x, reuse it for the glued together head outputs
    memset(out, 0, C * sizeof(float));
    const float div = 1.0f / sqrtf((float)H);
    for (int h = 0; h < r->n_heads; h++) {
        const int at = h * H;  // this head's slice of every C sized array
        // no mask needed: tokens after t don't exist yet, so there's no future to peek at
        for (int s = 0; s <= t; s++) {
            const float *k = keys + (size_t)s * C + at;
            float dot = 0;
            for (int i = 0; i < H; i++) dot += r->q[at + i] * k[i];
            r->att[s] = dot * div;
        }
        softmax(r->att, t + 1);
        for (int s = 0; s <= t; s++) {
            const float *v = values + (size_t)s * C + at;
            for (int i = 0; i < H; i++) out[at + i] += r->att[s] * v[i];
        }
    }
    matmul(r->q, &b->proj, out);
    for (int i = 0; i < C; i++) r->x[i] += r->q[i];
}

// x += mlp(norm2(x))
static void mlp(Radium *r, int layer) {
    const Block *b = &r->blocks[layer];
    const int C = r->d_model;
    layer_norm(r->y, &b->norm2, r->x, C);
    matmul(r->wide, &b->up, r->y);
    for (int i = 0; i < 4 * C; i++) {
        const float v = r->wide[i];
        r->wide[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f));  // gelu
    }
    matmul(r->y, &b->down, r->wide);
    for (int i = 0; i < C; i++) r->x[i] += r->y[i];
}

float *radium_step(Radium *r, int token) {
    if (r->pos >= r->ctx || token < 0 || token >= r->vocab) return nullptr;
    memset(r->x, 0, r->d_model * sizeof(float));
    add_row(r->x, &r->tok_emb, token);
    add_row(r->x, &r->pos_emb, r->pos);
    for (int n = 0; n < r->n_layers; n++) {
        attention(r, n);
        mlp(r, n);
    }
    layer_norm(r->y, &r->norm, r->x, r->d_model);
    matmul(r->logits, &r->to_logits, r->y);
    r->pos++;
    return r->logits;
}

// ---- picking the next token ----

int radium_pick(Radium *r, float *logits, float temperature, int top_k, uint32_t *rng) {
    enum { MAX_K = 64 };
    int best[MAX_K];
    float score[MAX_K];
    if (top_k < 1) top_k = 1;
    if (top_k > MAX_K) top_k = MAX_K;
    if (top_k > r->vocab - 1) top_k = r->vocab - 1;
    if (!(temperature > 0.01f)) top_k = 1, temperature = 1;

    // the k highest scores, sorted, biggest first. new ones get pushed in where they belong
    int n = 0;
    for (int i = 0; i < r->vocab; i++) {
        if (i == RADIUM_UNK || (n == top_k && logits[i] <= score[n - 1])) continue;
        int at = n < top_k ? n++ : n - 1;
        for (; at > 0 && score[at - 1] < logits[i]; at--) score[at] = score[at - 1], best[at] = best[at - 1];
        score[at] = logits[i];
        best[at] = i;
    }
    if (n == 1) return best[0];
    for (int i = 0; i < n; i++) score[i] /= temperature;
    softmax(score, n);

    // xorshift, a tiny random number generator. its state must never be 0
    uint32_t s = *rng ? *rng : 1;
    s ^= s << 13, s ^= s >> 17, s ^= s << 5;
    *rng = s;
    float dice = (s >> 8) * (1.0f / 16777216.0f);  // 0 <= dice < 1
    for (int i = 0; i < n; i++)
        if ((dice -= score[i]) < 0) return best[i];
    return best[n - 1];
}

// ---- tokenizer, the encode half of tokenizer.py ----

enum Kind { SPACE, WORD, OTHER };

// reads one utf-8 character, moves *p past it, and says what kind it is. python's regex knows all of
// unicode. this knows ascii and accented latin letters, everything else counts as punctuation.
// a wrong guess never loses text, it can only split it a bit differently than in training
static Kind next_char(const uint8_t **p) {
    const uint8_t *s = *p;
    uint32_t c = *s++;
    if (c >= 0xC0) {
        int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
        c &= 0x3F >> extra;
        while (extra-- > 0 && (*s & 0xC0) == 0x80) c = c << 6 | (*s++ & 0x3F);
    }
    *p = s;
    if (c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x1F) || c == 0x85 || c == 0xA0) return SPACE;
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') return WORD;
    if (c >= 0xC0 && c < 0x250 && c != 0xD7 && c != 0xF7) return WORD;
    return OTHER;
}

// finds where the chunk starting at s ends. same rules as CHUNK in tokenizer.py:
//     " ?\w+"  or  " ?[^\w\s]+"  or  "\s+(?!\S)"  or  "\s+"
static const uint8_t *chunk_end(const uint8_t *s) {
    const uint8_t *p = s;
    Kind kind = next_char(&p);
    if (*s == ' ' && *p) {  // a single space sticks to what comes after it
        const uint8_t *after = p;
        Kind next = next_char(&after);
        if (next != SPACE) kind = next, p = after;
    }
    const uint8_t *last = s;  // start of the last character in the chunk
    while (*p) {
        const uint8_t *next = p;
        if (next_char(&next) != kind) break;
        last = p;
        p = next;
    }
    // several spaces before a word: leave the last one out, it belongs to the word
    if (kind == SPACE && *p && last != s) return last;
    return p;
}

int radium_encode(const Radium *r, const char *text, uint16_t *out, int max_out) {
    int n = 0;
    for (const uint8_t *s = (const uint8_t *)text; *s;) {
        const uint8_t *end = chunk_end(s);
        const int first = n;
        for (; s < end; s++) {
            if (n >= max_out) return -1;
            out[n++] = RADIUM_FIRST_BYTE + *s;
        }
        // replay the merges on this chunk, the one that was learned first goes first
        while (n - first > 1) {
            int found = r->n_merges;
            for (int i = first; i + 1 < n; i++)
                for (int m = 0; m < found; m++)
                    if (r->merges[2 * m] == out[i] && r->merges[2 * m + 1] == out[i + 1]) found = m;
            if (found == r->n_merges) break;
            const int left = r->merges[2 * found], right = r->merges[2 * found + 1];
            int w = first;
            for (int i = first; i < n; w++) {
                const bool hit = i + 1 < n && out[i] == left && out[i + 1] == right;
                out[w] = hit ? RADIUM_FIRST_MERGE + found : out[i];
                i += hit ? 2 : 1;
            }
            n = w;
        }
    }
    return n;
}

const uint8_t *radium_token_text(const Radium *r, int token, int *len) {
    *len = r->text_start[token + 1] - r->text_start[token];
    return r->text + r->text_start[token];
}
