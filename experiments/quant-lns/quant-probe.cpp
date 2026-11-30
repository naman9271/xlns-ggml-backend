#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<std::string> read_prompts(const char * path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

static void log_softmax(const float * x, int n, std::vector<double> & out) {
    double mx = x[0];
    for (int i = 1; i < n; i++) mx = std::max(mx, (double) x[i]);
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) x[i] - mx);
    const double lse = mx + std::log(s);
    out.resize(n);
    for (int i = 0; i < n; i++) out[i] = (double) x[i] - lse;
}

static double kl(const std::vector<double> & lp, const std::vector<double> & lq) {
    double s = 0;
    for (size_t v = 0; v < lp.size(); v++) {
        const double p = std::exp(lp[v]);
        if (p > 0) s += p * (lp[v] - lq[v]);
    }
    return s;
}

static int argmax(const float * x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static bool read_row(FILE * f, std::vector<float> & row) {
    return std::fread(row.data(), sizeof(float), row.size(), f) == row.size();
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <prompts.txt> <out.json> [--save logits.bin] [--ref truth.bin] [--ref2 quant-f32.bin]\n", argv[0]);
        return 1;
    }
    const char * save_path = nullptr;
    const char * ref_path = nullptr;
    const char * ref2_path = nullptr;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--save")) save_path = argv[i + 1];
        else if (!std::strcmp(argv[i], "--ref")) ref_path = argv[i + 1];
        else if (!std::strcmp(argv[i], "--ref2")) ref2_path = argv[i + 1];
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if (ref2_path && !ref_path) { std::fprintf(stderr, "--ref2 needs --ref\n"); return 1; }
    const std::vector<std::string> prompts = read_prompts(argv[2]);
    if (prompts.empty()) { std::fprintf(stderr, "no prompts\n"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "ctx failed\n"); return 3; }

    FILE * fsave = save_path ? std::fopen(save_path, "wb") : nullptr;
    FILE * fref = ref_path ? std::fopen(ref_path, "rb") : nullptr;
    FILE * fref2 = ref2_path ? std::fopen(ref2_path, "rb") : nullptr;
    if ((save_path && !fsave) || (ref_path && !fref) || (ref2_path && !fref2)) {
        std::fprintf(stderr, "cannot open a logits file\n");
        return 1;
    }

    double rr = 0, tt = 0, qq = 0, ll = 0, ql = 0;
    double kl_t = 0, kl_q = 0, kl_l = 0, nll_x = 0, nll_r = 0, nll_q = 0;
    long long n_pos = 0, n_next = 0, top_t = 0, top_q = 0, top_l = 0;
    std::vector<float> r(n_vocab), q(n_vocab);
    std::vector<double> lx, lr, lq;

    for (const std::string & prompt : prompts) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> toks(1024);
        const int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), 1024, true, false);
        if (n <= 0) { std::fprintf(stderr, "tokenize failed\n"); return 4; }
        toks.resize(n);
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = n;
        if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode failed\n"); return 5; }
        for (int i = 0; i < n; i++) {
            const float * x = llama_get_logits_ith(ctx, i);
            if (fsave) std::fwrite(x, sizeof(float), n_vocab, fsave);
            if (!fref) continue;
            if (!read_row(fref, r) || (fref2 && !read_row(fref2, q))) {
                std::fprintf(stderr, "reference logits too short (different prompts or model?)\n");
                return 6;
            }
            log_softmax(x, n_vocab, lx);
            log_softmax(r.data(), n_vocab, lr);
            kl_t += kl(lr, lx);
            const int ax = argmax(x, n_vocab), ar = argmax(r.data(), n_vocab);
            top_t += ax == ar;
            for (int v = 0; v < n_vocab; v++) {
                const double dt = (double) x[v] - r[v];
                rr += (double) r[v] * r[v];
                tt += dt * dt;
            }
            if (fref2) {
                log_softmax(q.data(), n_vocab, lq);
                kl_q += kl(lr, lq);
                kl_l += kl(lq, lx);
                const int aq = argmax(q.data(), n_vocab);
                top_q += aq == ar;
                top_l += ax == aq;
                for (int v = 0; v < n_vocab; v++) {
                    const double dq = (double) q[v] - r[v];
                    const double dl = (double) x[v] - q[v];
                    qq += dq * dq;
                    ll += dl * dl;
                    ql += dq * dl;
                }
            }
            if (i + 1 < n) {
                nll_x -= lx[toks[i + 1]];
                nll_r -= lr[toks[i + 1]];
                if (fref2) nll_q -= lq[toks[i + 1]];
                n_next++;
            }
            n_pos++;
        }
        llama_batch_free(batch);
    }
    if (fsave) std::fclose(fsave);

    FILE * fo = std::fopen(argv[3], "w");
    if (!fref) {
        std::fprintf(fo, "{\"prompts\":%zu}\n", prompts.size());
    } else {
        std::fprintf(fo, "{\"positions\":%lld,\"kl_total\":%.6g,\"top1_total\":%.6g,\"rel_total\":%.6g,"
                         "\"ppl\":%.6g,\"ppl_truth\":%.6g", n_pos, kl_t / n_pos, (double) top_t / n_pos,
                     std::sqrt(tt / rr), std::exp(nll_x / n_next), std::exp(nll_r / n_next));
        if (fref2) {
            const double rq = std::sqrt(qq / rr), rl = std::sqrt(ll / rr);
            std::fprintf(fo, ",\"kl_quant\":%.6g,\"kl_lns\":%.6g,\"top1_quant\":%.6g,\"top1_lns\":%.6g,"
                             "\"rel_quant\":%.6g,\"rel_lns\":%.6g,\"cos_quant_lns\":%.6g,\"rel_quadrature\":%.6g,"
                             "\"rel_linear\":%.6g,\"ppl_quant\":%.6g",
                         kl_q / n_pos, kl_l / n_pos, (double) top_q / n_pos, (double) top_l / n_pos, rq, rl,
                         (qq > 0 && ll > 0) ? ql / std::sqrt(qq * ll) : 0.0, std::sqrt(rq * rq + rl * rl), rq + rl,
                         std::exp(nll_q / n_next));
        }
        std::fprintf(fo, "}\n");
    }
    std::fclose(fo);
    if (fref) std::fclose(fref);
    if (fref2) std::fclose(fref2);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
