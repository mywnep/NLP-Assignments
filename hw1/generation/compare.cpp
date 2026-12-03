#include "lm/model.hh"
#include "lm/enumerate_vocab.hh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct Vocabulary : lm::EnumerateVocab {
    std::vector<std::string> words;
    void Add(lm::WordIndex id, const StringPiece &word) override {
        words.resize(id + 1);
        words[id] = word.as_string();
    }
};
struct Candidate { lm::WordIndex id; float log10p; };

int main(int argc, char **argv) {
    if (argc < 2 || argc > 5) {
        std::cerr << "Usage: compare model.arpa [temperature=1] [top_k=20] [seed=42]\n";
        return 1;
    }
    const std::string prompt = "在 阳光 明媚 的 五月 ， 我们 学校 胜利 召开 了";
    constexpr int limit = 40;
    const double temperature = argc > 2 ? std::stod(argv[2]) : 1.0;
    const int k = argc > 3 ? std::stoi(argv[3]) : 20;
    const unsigned seed = argc > 4 ? std::stoul(argv[4]) : 42;
    if (!(temperature > 0) || !std::isfinite(temperature) || k < 1) return 1;
    std::mt19937 rng(seed);
    Vocabulary vocab;
    lm::ngram::Config config;
    config.enumerate_vocab = &vocab;
    lm::ngram::Model model(argv[1], config);
    if (static_cast<size_t>(k) > vocab.words.size() - 2) return 1;
    auto state = model.BeginSentenceState();
    lm::ngram::State next;
    std::istringstream prefix(prompt);
    std::string word, result;
    while (prefix >> word) {
        auto id = model.GetVocabulary().Index(word);
        if (!id) { std::cerr << "Unknown prompt word: " << word << '\n'; return 2; }
        model.FullScore(state, id, next);
        state = next;
        result += word;
    }
    std::cout << argv[1] << "\ntop_k=" << k << " temperature=" << temperature << " seed=" << seed << " max_new_tokens=" << limit << "\n";
    for (int step = 0; step < limit; ++step) {
        std::vector<Candidate> candidates;
        for (lm::WordIndex id = 1; id < vocab.words.size(); ++id) {
            if (id == model.GetVocabulary().BeginSentence()) continue;
            candidates.push_back({id, model.FullScore(state, id, next).prob});
        }
        std::partial_sort(candidates.begin(), candidates.begin()+k, candidates.end(),
            [&](const Candidate &a, const Candidate &b) {
                if (a.log10p != b.log10p) return a.log10p > b.log10p;
                return vocab.words[a.id] < vocab.words[b.id];
            });
        std::vector<double> weights;
        for (int i = 0; i < k; ++i)
            weights.push_back(std::pow(10.0, (candidates[i].log10p-candidates[0].log10p)/temperature));
        std::discrete_distribution<int> draw(weights.begin(), weights.end());
        if (!step) {
            const auto probabilities = draw.probabilities();
            std::cout << "First candidates (model probability, sampling probability):\n";
            for (int i=0; i<std::min(5, k); ++i)
                std::cout << vocab.words[candidates[i].id] << ' ' << std::pow(10.0,candidates[i].log10p) << ' ' << probabilities[i] << '\n';
        }
        auto chosen = candidates[draw(rng)].id;
        if (chosen == model.GetVocabulary().EndSentence()) break;
        const auto &token = vocab.words[chosen];
        result += token;
        if (token == "。" || token == "！" || token == "？") break;
        model.FullScore(state, chosen, next);
        state = next;
    }
    std::cout << result << "\n";
}
