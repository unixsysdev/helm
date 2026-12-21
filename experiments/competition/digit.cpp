#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
struct Item {
  int id;
  int end;
  vector<llama_token> ids;
};
static void check(bool ok, const char *why) {
  if (!ok)
    throw runtime_error(why);
}
static vector<llama_token> tokenize(const llama_vocab *v, const string &s) {
  vector<llama_token> t(s.size() + 32);
  int n =
      llama_tokenize(v, s.data(), s.size(), t.data(), t.size(), false, false);
  check(n > 0, "tokenization failed");
  t.resize(n);
  return t;
}
int main(int argc, char **argv) {
  if (argc != 6) {
    cerr << "extract MODEL PROMPTS OUTPUT BATCH LIMIT\n";
    return 1;
  }
  try {
    int B = stoi(argv[4]), limit = stoi(argv[5]);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    check(model, "load");
    auto v = llama_model_get_vocab(model);
    array<llama_token, 5> digits;
    for (int i = 0; i < 5; i++) {
      auto d = tokenize(v, to_string(i));
      check(d.size() == 1, "unexpected digit vocabulary");
      digits[i] = d.at(0);
    }
    vector<Item> cases;
    ifstream input(argv[2]);
    Item ex;
    int len;
    while (input >> ex.id >> len) {
      input.get();
      string prompt(len, ' ');
      input.read(prompt.data(), len);
      check(input.good(), "truncated prompt");
      ex.ids = tokenize(v, prompt);
      ex.end = int(ex.ids.size()) - 1;
      check(ex.end >= 0 && ex.end < 384, "unsupported prompt length");
      cases.push_back(ex);
      if (limit > 0 && int(cases.size()) >= limit)
        break;
    }
    check(!cases.empty(), "empty input");
    // Check the matched and displaced shortcut use exactly the same token multiset.
    if (!limit) {
      check(cases.size() % 14 == 0, "expected 14 prompts per block");
      for (size_t i=0; i<cases.size(); i+=14) {
        for (int j: {1,2}) {
          auto a=cases[i+j].ids, b=cases[i+j+2].ids;
          sort(a.begin(),a.end()); sort(b.begin(),b.end());
          check(a==b,"matched histograms differ");
        }
      }
    }
    stable_sort(cases.begin(), cases.end(),
                [](auto &a, auto &b) { return a.ids.size() < b.ids.size(); });
    auto p = llama_context_default_params();
    p.n_seq_max = B;
    p.n_ctx = B * 512;
    p.n_batch = B * 384;
    p.n_ubatch = B * 384;
    p.n_threads = 8;
    p.n_threads_batch = 10;
    p.n_outputs_max = B;
    p.n_outputs_max_per_seq = 1;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.kv_unified = false;
    p.pooling_type = LLAMA_POOLING_TYPE_NONE;
    auto ctx = llama_init_from_model(model, p);
    check(ctx, "context");
    cerr << "FEATURES " << cases.size() << " digits 0..4" << endl;
    llama_batch batch = llama_batch_init(384 * B, 0, 1);
    ofstream out(argv[3], ios::binary);
    check(out.good(), "output stream");
    int nt = 0;
    auto start = chrono::steady_clock::now();
    for (int b = 0; b < int(cases.size()); b += B) {
      int count = min(B, int(cases.size()) - b);
      int size = cases[b + count - 1].ids.size();
      llama_memory_clear(llama_get_memory(ctx), true);
      batch.n_tokens = 0;
      for (int j = 0; j < count; j++) {
        const auto &item = cases[b + j];
        nt += item.ids.size();
        for (int pos = 0; pos < size; pos++) {
          int t = batch.n_tokens++;
          batch.token[t] =
              pos < int(item.ids.size()) ? item.ids[pos] : digits[1];
          batch.pos[t] = pos;
          batch.n_seq_id[t] = 1;
          batch.seq_id[t][0] = j;
          batch.logits[t] = (pos == item.end);
        }
      }
      check(llama_decode(ctx, batch) == 0, "decode failed");
      for (int j = 0; j < count; j++) {
        const auto &item = cases[b + j];
        int idx = j * size + item.end;
        float *z = llama_get_logits_ith(ctx, idx);
        check(z, "missing logits");
        int tokens = item.ids.size();
        out.write((char *)&item.id, 4);
        out.write((char *)&tokens, 4);
        auto top = llama_token(max_element(z, z + llama_vocab_n_tokens(v)) - z);
        int free_digit = -1;
        for (int d=0;d<4;d++) if (digits[d]==top) free_digit=d;
        out.write((char *)&free_digit,4);
        for (auto digit : digits) {
          float score = z[digit];
          check(isfinite(score), "bad logit");
          out.write((char *)&score, 4);
        }
      }
      out.flush();
      check(bool(out), "write failed");
      double sec =
          chrono::duration<double>(chrono::steady_clock::now() - start).count();
      if (b % (5 * B) == 0 || b + count == int(cases.size()))
        cerr << "PROGRESS " << b + count << "/" << cases.size() << " prompts "
             << nt << " tokens " << sec << " s " << nt / sec << " tok/s\n";
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
  } catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
  }
}
