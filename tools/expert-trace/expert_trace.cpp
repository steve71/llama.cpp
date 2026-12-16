// Routing trace: the experts every MoE layer selects for every token of the given token files.
// usage: TRACE_IN=a.ids,b.ids TRACE_OUT=trace.bin expert_trace <llama.cpp args: -m MODEL -c N -b N -ub N ...>
// .ids files: comma-separated token ids (one sequence each, the KV cache is cleared between files).
// trace.bin: int32 n_layer (logical layers, Inkling's loop passes included), int32 k (experts per token),
//            int32 n_files, then per file: int32 n_tokens, then int32 ids[n_tokens][n_layer][k] (-1: layer not seen).
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct trace_state {
    int n_layer = 0, k = 0;
    int pos0 = 0;                 // position of the first token of the current batch within the file
    std::vector<int32_t> ids;     // [n_tokens][n_layer][k] of the current file
};

static bool trace_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (trace_state *) user_data;
    const char * name = t->name;
    if (strncmp(name, "ffn_moe_topk-", 13) != 0) {
        return false;
    }
    if (ask) {
        return true;
    }
    const int il = atoi(name + 13);
    const int k  = (int) t->ne[0];
    const int nt = (int) t->ne[1];
    if (il < 0 || il >= st->n_layer || k != st->k || t->type != GGML_TYPE_I32) {
        return true;
    }
    std::vector<int32_t> buf((size_t) k * nt);
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(int32_t));
    for (int j = 0; j < nt; j++) {
        const size_t tok = (size_t) st->pos0 + j;
        if (tok * st->n_layer * k >= st->ids.size()) {
            break;
        }
        memcpy(&st->ids[(tok * st->n_layer + il) * k], &buf[(size_t) j * k], k * sizeof(int32_t));
    }
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_ctx = 4096;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    const char * in_env = getenv("TRACE_IN");
    const char * out_env = getenv("TRACE_OUT");
    if (!in_env || !out_env) {
        fprintf(stderr, "set TRACE_IN=a.ids,b.ids and TRACE_OUT=trace.bin\n");
        return 1;
    }
    std::vector<std::string> files;
    for (std::string s = in_env; !s.empty();) {
        size_t p = s.find(',');
        files.push_back(s.substr(0, p));
        s = p == std::string::npos ? "" : s.substr(p + 1);
    }

    trace_state st;
    params.cb_eval = trace_cb;
    params.cb_eval_user_data = &st;

    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "model / context failed\n");
        return 1;
    }
    st.n_layer = 64;   // upper bound on logical layers; trimmed to the highest layer seen
    st.k = 0;
    // n_expert_used from the model metadata
    {
        char buf[64];
        for (const char * key : { "inkling2_loop.expert_used_count", "inkling2.expert_used_count" }) {
            if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
                st.k = atoi(buf);
                break;
            }
        }
        if (st.k == 0) {
            fprintf(stderr, "could not read expert_used_count\n");
            return 1;
        }
    }
    const int n_batch = llama_n_batch(ctx);

    FILE * out = fopen(out_env, "wb");
    int32_t hdr[3] = { st.n_layer, st.k, (int32_t) files.size() };
    fwrite(hdr, 4, 3, out);
    int max_layer = -1;
    for (const auto & path : files) {
        std::ifstream f(path);
        std::stringstream ss; ss << f.rdbuf();
        std::vector<int32_t> toks;
        for (std::string tok; std::getline(ss, tok, ',');) {
            toks.push_back(atoi(tok.c_str()));
        }
        const int n = (int) toks.size();
        st.ids.assign((size_t) n * st.n_layer * st.k, -1);
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch(ctx);
        for (int i0 = 0; i0 < n; i0 += n_batch) {
            const int i1 = std::min(n, i0 + n_batch);
            batch.clear();
            for (int i = i0; i < i1; i++) {
                batch.add(toks[i], i, 0, i == i1 - 1);
            }
            st.pos0 = i0;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                fprintf(stderr, "decode failed\n");
                return 1;
            }
        }
        for (size_t x = 0; x < st.ids.size(); x++) {
            if (st.ids[x] >= 0) {
                max_layer = std::max(max_layer, (int) ((x / st.k) % st.n_layer));
            }
        }
        int32_t nn = n;
        fwrite(&nn, 4, 1, out);
        fwrite(st.ids.data(), 4, st.ids.size(), out);
        fprintf(stderr, "%s: %d tokens\n", path.c_str(), n);
    }
    fclose(out);
    fprintf(stderr, "layers seen: 0..%d (header says %d; the reader trims)\n", max_layer, st.n_layer);
    return 0;
}
