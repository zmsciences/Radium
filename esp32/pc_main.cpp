// pc_main.cpp: runs the engine on a normal computer, so we can test it without a board.
//
//     c++ -O3 -march=native -ffast-math -o radium_pc esp32/pc_main.cpp esp32/radium.cpp
//     ./radium_pc checkpoints/radium.bin "Once upon a time"
//
// for the tests, instead of a story:
//     ./radium_pc model.bin --encode    text on stdin -> token ids
//     ./radium_pc model.bin --logits    token ids on stdin -> raw float32 scores for each one

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <vector>

#include "radium.h"

static std::string read_all(FILE *f) {
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    return s;
}

static void write_story(Radium *r, const char *prompt, uint32_t rng) {
    // every story in the training data starts with <|endoftext|> and a newline
    std::vector<uint16_t> ids(r->ctx);
    ids[0] = RADIUM_EOT;
    int n = radium_encode(r, (std::string("\n") + prompt).c_str(), ids.data() + 1, r->ctx - 1);
    if (n < 0) {
        fprintf(stderr, "that's too long, the model can only see %d tokens\n", r->ctx);
        exit(1);
    }
    printf("%s", prompt);
    clock_t start = clock();
    float *logits = nullptr;
    for (int i = 0; i < n + 1; i++) logits = radium_step(r, ids[i]);
    while (logits) {  // nullptr once all ctx tokens are used up
        int token = radium_pick(r, logits, 0.8f, 40, &rng);
        if (token == RADIUM_EOT) break;
        int len;
        const uint8_t *text = radium_token_text(r, token, &len);
        fwrite(text, 1, len, stdout);
        fflush(stdout);
        logits = radium_step(r, token);
    }
    double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("\n");
    fprintf(stderr, "\n%d tokens, %.0f per second\n", r->pos, r->pos / seconds);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s radium.bin \"Once upon a time\" [seed]\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    std::string file = read_all(f);
    fclose(f);

    Radium r;
    if (const char *err = radium_open(&r, file.data(), file.size())) {
        fprintf(stderr, "%s: %s\n", argv[1], err);
        return 1;
    }
    std::vector<char> big(radium_big_bytes(&r)), small(radium_small_bytes(&r));
    radium_set_memory(&r, big.data(), small.data());

    if (!strcmp(argv[2], "--encode")) {
        std::string text = read_all(stdin);
        std::vector<uint16_t> ids(text.size() + 1);
        int n = radium_encode(&r, text.c_str(), ids.data(), (int)ids.size());
        for (int i = 0; i < n; i++) printf("%d ", ids[i]);
    } else if (!strcmp(argv[2], "--logits")) {
        int id;
        while (scanf("%d", &id) == 1) {
            float *logits = radium_step(&r, id);
            if (!logits) break;
            fwrite(logits, sizeof(float), r.vocab, stdout);
        }
    } else {
        write_story(&r, argv[2], argc > 3 ? strtoul(argv[3], nullptr, 10) : (uint32_t)time(nullptr));
    }
    return 0;
}
