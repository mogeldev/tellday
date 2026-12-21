// wordspotter.h - personal-dictionary word spotting on the asr4all decode loop.
//
// CTC word spotting after https://arxiv.org/abs/2605.18222, ported from the
// reference implementation (asr4all-nim, src/asr4all/wordspotter.nim). The
// algorithm, the defaults and the order of every floating-point sum match it,
// so both produce identical output on the same log-probs.
//
// Per committed chunk the spotter receives the chunk's CTC log-probs and its
// argmax ids. It scans the log-probs against a trie of the dictionary's piece
// sequences and, where a dictionary word explains a stretch of frames nearly as
// well as the argmax path did, writes the word's pieces into those frames
// before the CTC collapse. Frames are held back only while some dictionary word
// could still rewrite them; `feed` returns the frames that are now final, and
// `flush` everything still held at the end of the utterance. Each released
// frame carries a `keep` strength (nonzero where the spotter wrote a piece).
// The PCEC refiner takes it as an input, so the second pass does not undo the
// splice. The PCEC hidden rows
// travel through the same hold so pooling still sees each piece over the
// frames it was emitted on.
//
// With an empty dictionary the spotter is inactive and the decode is exactly
// what it was. No model dependency: unit-testable on its own.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace transcribe::asr4all {

struct SpotterParams {
    // Tuned for dictionaries of 10 to 1000 words, on held-out STOP, earnings22,
    // AMI, VoxPopuli and LibriSpeech test.other.
    float pieceBonus      = 2.9f;
    float beam            = 11.7f;
    float blankCeiling    = std::log(0.59f);    // blank too confident to start a word
    float consumeFloor    = std::log(0.0007f);  // confidence lower bound
    float candidateFloor  = -0.3f;
    int   maxBlankRun     = 4;
    int   wordCloseBlanks = 1;
    int   maxEntryFrames  = 68;
    int   maxHoldFrames   = 150;
    int   maxHypotheses   = 1000;
    float deficitBase     = -7.8f;  // negative so one and two piece entries rarely splice
    float deficitPerPiece = 5.5f;
    float minOverlap      = 0.32f;
    bool  insertInBlank   = true;
    // The keep strength written on a splice's pieces. A splice that changes at
    // least one frame of the original argmax gets keepChanged; one that rewrites
    // a word to exactly the frames the decode already had gets keepSame. The
    // refiner accepts any value in [0, 1]; 1 / 1 matches the reference
    // implementation. (With the keep merge in pcec_stream.cpp, 1 / 1 measured
    // best; see docs/porting/families/asr4all-wordspotting-2026-10.md.)
    float keepChanged     = 1.0f;
    float keepSame        = 1.0f;
};

// The trunk's BPE-256 encoder, for dictionary entries only (decode does not
// need merges). Lowercases ASCII, maps U+2019 to an apostrophe, prepends the
// word-start piece " ", then applies merges lowest rank first.
class BpeEncoder {
  public:
    // vocab: the BPE pieces in id order (blank excluded). merges: (left id,
    // right id) in rank order. False when a merge's pieces or result are not
    // in the vocab.
    bool init(const std::vector<std::string> & vocab, const std::vector<std::pair<int, int>> & merges);

    // Empty when a character has no piece (digits, accents) or there is no " ".
    std::vector<int> encode(const std::string & word) const;

    bool is_word_start(int id) const {
        return id >= 0 && id < static_cast<int>(word_start_.size()) && word_start_[static_cast<size_t>(id)];
    }

    int longest() const { return longest_; }

  private:
    static uint64_t key(int a, int b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    }

    std::unordered_map<std::string, int> piece_id_;
    std::unordered_map<uint64_t, int>    rank_;
    std::unordered_map<uint64_t, int>    merged_;
    std::vector<bool>                    word_start_;
    int                                  longest_ = 0;
};

// Flattened prefix tree over piece ids. Node 0 is the root.
class SpotterTrie {
  public:
    // False when a piece is outside [0, vocab_size).
    bool build(const std::vector<std::vector<int>> & entries, int vocab_size);

    int node_count() const { return static_cast<int>(nodes_.size()); }

    int child_count(int node) const { return nodes_[static_cast<size_t>(node)].n_children; }

    // Child k of node: (piece, node).
    std::pair<int, int> child(int node, int k) const {
        const size_t s = static_cast<size_t>(nodes_[static_cast<size_t>(node)].first_child + k);
        return { child_piece_[s], child_node_[s] };
    }

    // Index of the dictionary entry ending at node, or -1.
    int word_at(int node) const { return nodes_[static_cast<size_t>(node)].word_idx; }

    // The piece on the edge into node (-1 for the root).
    int edge_piece(int node) const { return nodes_[static_cast<size_t>(node)].piece; }

  private:
    struct Node {
        int32_t piece       = -1;
        int32_t first_child = 0;
        int32_t n_children  = 0;
        int32_t word_idx    = -1;
    };

    std::vector<Node>    nodes_;
    std::vector<int32_t> child_piece_;
    std::vector<int32_t> child_node_;
};

class WordSpotter {
  public:
    static constexpr int kMaxPieces  = 32;
    // Bounds the trie (memory), not quality; the defaults are tuned for 10 to
    // 1000 words.
    static constexpr int kMaxEntries = 10000;

    struct Released {
        std::vector<int>   ids;
        std::vector<float> keep;    // keep strength on frames the spotter wrote, 0 elsewhere
        std::vector<float> hidden;  // [ids.size(), hidden_dim], when hidden was fed

        void clear() {
            ids.clear();
            keep.clear();
            hidden.clear();
        }
    };

    struct Candidate {
        int32_t word_idx           = 0;
        float   score              = 0.0f;
        int32_t start              = 0;
        int32_t finish             = 0;
        int32_t n_frames           = 0;
        int32_t frames[kMaxPieces] = {};
    };

    // vocab: the BPE pieces (blank excluded); vocab_size: CTC classes per
    // log-prob row (pieces + blank). False on a bad merge list or params.
    bool init(const std::vector<std::string> &         vocab,
              const std::vector<std::pair<int, int>> & merges,
              int                                      blank_id,
              int                                      vocab_size,
              const SpotterParams &                    params = SpotterParams{});

    bool ready() const { return ready_; }

    // Replace the dictionary and reset the stream state. Entries are trimmed;
    // blank ones are ignored. An entry the vocab cannot spell, longer than
    // kMaxPieces pieces, or a duplicate after normalization is skipped (and
    // listed in `skipped` when non-null). More than kMaxEntries entries is
    // refused (returns -1) and the dictionary in place is kept. Returns the
    // number of entries accepted.
    int set_dictionary(const std::vector<std::string> & entries, std::vector<std::string> * skipped = nullptr);

    // Drop hypotheses, candidates, held frames and counters; keep the dictionary.
    void reset();

    bool active() const { return !words_.empty(); }

    int word_count() const { return static_cast<int>(words_.size()); }

    // Feed one committed chunk: logp [n_frames, vocab_size] (log-softmax,
    // frame-major), its argmax ids, and optionally the PCEC hidden rows
    // [n_frames, hidden_dim] (hidden_dim 0 = none). `out` receives the frames
    // now final. Inactive: passes everything through with keep = 0.
    void feed(const float * logp, const int * ids, const float * hidden, int n_frames, int hidden_dim, Released & out);

    // End of the utterance: release everything held.
    void flush(Released & out);

    // Ids not released yet (unspliced), for a tentative preview.
    const std::vector<int> & held() const { return held_ids_; }

    // Exposed for tests: run the token-passing scan only.
    void scan(const float * logp, int n_frames);

    int num_candidates() const { return static_cast<int>(candidates_.size()); }

    const Candidate & candidate_at(int i) const { return candidates_[static_cast<size_t>(i)]; }

    const std::string & word(int idx) const { return words_[static_cast<size_t>(idx)]; }

    int num_hypotheses() const { return static_cast<int>(hypotheses_.size()); }

    int n_replaced() const { return n_replaced_; }

    int n_inserted() const { return n_inserted_; }

    int n_forced() const { return n_forced_; }

    // Splices that changed at least one frame of the argmax (the rest rewrote
    // a word to exactly what the decode already had).
    int n_changed() const { return n_changed_; }

    // Most frames held after any feed since reset (the latency it added).
    int max_held() const { return max_held_; }

  private:
    struct Hypothesis {
        int32_t node               = 0;
        float   score              = 0.0f;
        int32_t start              = 0;
        bool    last_blank         = false;
        int32_t blanks             = 0;
        int32_t n_frames           = 0;
        int32_t frames[kMaxPieces] = {};
    };

    struct Span {
        int a, b;
    };

    enum class SpliceKind { Skip, Replace, Insert };

    struct SpliceSpan {
        SpliceKind kind;
        int        lo, hi;
    };

    void try_blank(const Hypothesis & h, const float * row);
    void try_repeat(const Hypothesis & h, const float * row);
    void try_advance(const Hypothesis & h, const float * row, int32_t frame);
    void try_start(const float * row, int32_t frame);
    void prune();

    void       greedy_words(int lo, int hi, std::vector<Span> & out) const;
    int        frontier() const;
    float      deficit(const Candidate & c, int lo, int hi) const;
    bool       write_span(const Candidate & c, int lo, int hi);
    void       partition_candidates(int front, std::vector<Candidate> & ready);
    SpliceSpan span_for(const Candidate & c, const std::vector<Span> & words) const;
    void       splice(int front);
    void       release(int front, Released & out);

    BpeEncoder                    enc_;
    SpotterTrie                   trie_;
    SpotterParams                 params_;
    bool                          ready_      = false;
    int                           vocab_size_ = 0;
    int                           blank_id_   = 0;
    std::vector<std::string>      words_;
    std::vector<std::vector<int>> word_ids_;

    std::vector<Hypothesis> hypotheses_;
    std::vector<Hypothesis> scratch_;
    std::vector<int32_t>    slot_of_;  // (node, last_blank) -> index in hypotheses_, -1 if none
    std::vector<Candidate>  candidates_;
    int                     n_seen_     = 0;
    int                     n_forced_   = 0;
    int                     n_replaced_ = 0;
    int                     n_inserted_ = 0;
    int                     max_held_   = 0;
    int                     n_changed_  = 0;

    // Spotting crosses commit boundaries, so the held frames are state.
    int                base_ = 0;          // frame index of the first held id
    std::vector<int>   held_ids_;
    std::vector<int>   held_greedy_;       // the argmax as fed, never rewritten
    std::vector<float> held_keep_;
    std::vector<float> held_logit_;        // log-prob of the argmax class
    std::vector<float> held_blank_logit_;  // log-prob of blank
    std::vector<float> held_hidden_;
    int                hidden_dim_    = 0;
    int                last_released_ = -1;  // id of the last frame released, -1 before any
};

}  // namespace transcribe::asr4all
