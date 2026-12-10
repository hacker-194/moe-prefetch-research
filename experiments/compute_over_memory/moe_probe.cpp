// Dump the MoE router probabilities (ffn_moe_probs) of a GGUF model for one
// prompt, so captured routing can be validated before it is replayed.
//
// Build (from the llama.cpp tree):
//   g++ -O2 -std=c++17 -I include -I ggml/include -I common \
//     experiments/.../moe_probe.cpp common/common.cpp ... -o moe_probe
// See the repo README/EXPERIMENT_STATUS for the exact link line used.
//
// Requires the LLAMA_MOE_TRACE patch, which marks `probs` as a graph output
// named moe_probs.<layer> so the scheduler materializes it.
#include "llama.h"
#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static FILE * g_out = nullptr;
static int g_rows = 0;
static int g_seq  = 0;   // one id per materialized tensor, so repeated evals stay separable

// ggml asks first (ask=true) which nodes the callback wants, then calls it again
// (ask=false) once the node has been computed, which is when t->data is valid.
static bool cb_eval(ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (t == nullptr) return false;
    const char * name = ggml_get_name(t);
    if (name == nullptr || strncmp(name, "moe_probs.", 10) != 0) return false;
    if (ask) return true;
    if (t->data == nullptr) return true;

    const int layer = atoi(name + 10);
    const int seq = g_seq++;
    // probs: [n_expert, n_tokens], f32
    const int64_t n_expert = t->ne[0];
    const int64_t n_tokens = t->ne[1];
    const float * src = (const float *) t->data;

    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        for (int64_t e = 0; e < n_expert; ++e) {
            fprintf(g_out, "%d,%d,%lld,%lld,%.9g\n", seq, layer, (long long) tok, (long long) e,
                    (double) src[tok * n_expert + e]);
            ++g_rows;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL PROMPT_FILE OUT_CSV N_TOKENS\n", argv[0]);
        return 2;
    }
    const char * model_path  = argv[1];
    const char * prompt_path = argv[2];
    const char * out_path    = argv[3];
    const int    n_tokens    = atoi(argv[4]);

    std::string text;
    if (FILE * f = fopen(prompt_path, "rb")) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
        fclose(f);
    }
    if (text.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Tokenize: size the buffer to the text length, then truncate.
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(),
                           (int32_t) toks.size(), true, false);
    if (n < 0) { fprintf(stderr, "tokenize failed (needs %d)\n", -n); return 1; }
    toks.resize(n);
    if (n > n_tokens) toks.resize(n_tokens);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = (uint32_t) toks.size() + 8;
    cparams.n_batch    = (uint32_t) toks.size() + 8;
    cparams.n_ubatch   = (uint32_t) toks.size() + 8;  // one graph per prompt: no index reuse
    cparams.n_threads  = 6;
    cparams.no_perf    = true;
    cparams.cb_eval    = cb_eval;
    cparams.cb_eval_user_data = nullptr;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    g_out = fopen(out_path, "wb");
    if (!g_out) { fprintf(stderr, "cannot open %s\n", out_path); return 1; }

    llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }

    fclose(g_out);
    fprintf(stderr, "tokens=%zu rows=%d\n", toks.size(), g_rows);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
