// wordspotter.cpp - see wordspotter.h. Ported from the reference implementation
// (asr4all-nim, src/asr4all/{wordspotter,trie,tokenizer}.nim); keep the two in
// step, the unit test compares them on real log-probs.

#include "wordspotter.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace transcribe::asr4all {

// ── BPE encoder ─────────────────────────────────────────────────────────────

bool BpeEncoder::init(const std::vector<std::string> & vocab, const std::vector<std::pair<int, int>> & merges) {
    piece_id_.clear();
    rank_.clear();
    merged_.clear();
    longest_ = 0;
    for (size_t i = 0; i < vocab.size(); ++i) {
        piece_id_[vocab[i]] = static_cast<int>(i);
        longest_            = std::max(longest_, static_cast<int>(vocab[i].size()));
    }
    const int n = static_cast<int>(vocab.size());
    for (size_t r = 0; r < merges.size(); ++r) {
        const int a = merges[r].first;
        const int b = merges[r].second;
        if (a < 0 || a >= n || b < 0 || b >= n) {
            return false;
        }
        const auto it = piece_id_.find(vocab[static_cast<size_t>(a)] + vocab[static_cast<size_t>(b)]);
        if (it == piece_id_.end()) {
            return false;
        }
        rank_[key(a, b)]   = static_cast<int>(r);
        merged_[key(a, b)] = it->second;
    }
    word_start_.assign(vocab.size(), false);
    for (size_t i = 0; i < vocab.size(); ++i) {
        word_start_[i] = !vocab[i].empty() && vocab[i][0] == ' ';
    }
    return true;
}

std::vector<int> BpeEncoder::encode(const std::string & word) const {
    // lowercase ASCII, then the typographic apostrophe (U+2019) to '
    std::string w;
    w.reserve(word.size());
    for (size_t i = 0; i < word.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(word[i]);
        if (c == 0xE2 && i + 2 < word.size() && static_cast<unsigned char>(word[i + 1]) == 0x80 &&
            static_cast<unsigned char>(word[i + 2]) == 0x99) {
            w.push_back('\'');
            i += 2;
            continue;
        }
        w.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
    }
    const auto sp = piece_id_.find(" ");
    if (sp == piece_id_.end()) {
        return {};
    }
    // character-level ids, then merge
    std::vector<int> ids{ sp->second };
    ids.reserve(w.size() + 1);
    for (char c : w) {
        const auto it = piece_id_.find(std::string(1, c));
        if (it == piece_id_.end()) {
            return {};
        }
        ids.push_back(it->second);
    }
    // each merge shortens ids by one, so ids.size() - 1 merges at most
    const size_t rounds = ids.size() - 1;
    for (size_t r = 0; r < rounds; ++r) {
        int best   = -1;
        int lowest = std::numeric_limits<int>::max();
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto it = rank_.find(key(ids[i], ids[i + 1]));
            if (it != rank_.end() && it->second < lowest) {
                lowest = it->second;
                best   = static_cast<int>(i);
            }
        }
        if (best < 0) {
            break;
        }
        const size_t i = static_cast<size_t>(best);
        ids[i]         = merged_.at(key(ids[i], ids[i + 1]));
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(i) + 1);
    }
    return ids;
}

// ── Trie ────────────────────────────────────────────────────────────────────

bool SpotterTrie::build(const std::vector<std::vector<int>> & entries, int vocab_size) {
    nodes_.assign(1, Node{});
    child_piece_.clear();
    child_node_.clear();
    std::vector<std::map<int32_t, int32_t>> children(1);  // ordered: children are flattened sorted by piece
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].empty()) {
            continue;
        }
        int32_t cur = 0;
        for (int id : entries[i]) {
            if (id < 0 || id >= vocab_size) {
                nodes_.assign(1, Node{});
                return false;
            }
            const int32_t piece = static_cast<int32_t>(id);
            const auto    it    = children[static_cast<size_t>(cur)].find(piece);
            if (it != children[static_cast<size_t>(cur)].end()) {
                cur = it->second;
            } else {
                Node nd;
                nd.piece = piece;
                nodes_.push_back(nd);
                children.emplace_back();
                const int32_t next                        = static_cast<int32_t>(nodes_.size() - 1);
                children[static_cast<size_t>(cur)][piece] = next;
                cur                                       = next;
            }
        }
        if (nodes_[static_cast<size_t>(cur)].word_idx < 0) {
            nodes_[static_cast<size_t>(cur)].word_idx = static_cast<int32_t>(i);
        }
    }
    for (size_t i = 0; i < nodes_.size(); ++i) {
        nodes_[i].first_child = static_cast<int32_t>(child_piece_.size());
        nodes_[i].n_children  = static_cast<int32_t>(children[i].size());
        for (const auto & kv : children[i]) {
            child_piece_.push_back(kv.first);
            child_node_.push_back(kv.second);
        }
    }
    return true;
}

// ── Spotter: setup ──────────────────────────────────────────────────────────

bool WordSpotter::init(const std::vector<std::string> &         vocab,
                       const std::vector<std::pair<int, int>> & merges,
                       int                                      blank_id,
                       int                                      vocab_size,
                       const SpotterParams &                    params) {
    ready_ = false;
    words_.clear();
    word_ids_.clear();
    // blank must not be a piece id: a written dictionary piece is never blank
    if (params.maxHypotheses < 1 || params.maxHoldFrames < 0 || vocab_size <= 0 ||
        blank_id < static_cast<int>(vocab.size()) || blank_id >= vocab_size ||
        static_cast<int>(vocab.size()) > vocab_size) {
        return false;
    }
    if (!enc_.init(vocab, merges)) {
        return false;
    }
    params_     = params;
    blank_id_   = blank_id;
    vocab_size_ = vocab_size;
    trie_.build({}, vocab_size_);
    slot_of_.assign(static_cast<size_t>(2 * trie_.node_count()), -1);
    reset();
    ready_ = true;
    return true;
}

int WordSpotter::set_dictionary(const std::vector<std::string> & entries, std::vector<std::string> * skipped) {
    if (!ready_ || static_cast<int>(entries.size()) > kMaxEntries) {
        return -1;
    }
    std::vector<std::vector<int>> ids;
    std::vector<std::string>      words;
    std::set<std::vector<int>>    seen;
    static const char *           kWs = " \t\v\r\n\f";
    for (const std::string & word : entries) {
        const size_t b = word.find_first_not_of(kWs);
        if (b == std::string::npos) {
            continue;  // blank
        }
        const size_t      e = word.find_last_not_of(kWs);
        const std::string w = word.substr(b, e - b + 1);
        // longer than any kMaxPieces-piece spelling: skip before encoding
        if (w.size() > static_cast<size_t>(kMaxPieces) * static_cast<size_t>(enc_.longest())) {
            if (skipped != nullptr) {
                skipped->push_back(word);
            }
            continue;
        }
        std::vector<int> enc = enc_.encode(w);
        if (enc.empty() || static_cast<int>(enc.size()) > kMaxPieces || seen.count(enc) != 0) {
            if (skipped != nullptr) {
                skipped->push_back(word);
            }
            continue;
        }
        seen.insert(enc);
        words.push_back(w);
        ids.push_back(std::move(enc));
    }
    SpotterTrie trie;
    if (!trie.build(ids, vocab_size_)) {
        return -1;
    }
    words_    = std::move(words);
    word_ids_ = std::move(ids);
    trie_     = std::move(trie);
    slot_of_.assign(static_cast<size_t>(2 * trie_.node_count()), -1);
    reset();
    return static_cast<int>(words_.size());
}

void WordSpotter::reset() {
    base_ = 0;
    hypotheses_.clear();
    scratch_.clear();
    candidates_.clear();
    held_ids_.clear();
    held_greedy_.clear();
    held_keep_.clear();
    held_logit_.clear();
    held_blank_logit_.clear();
    held_hidden_.clear();
    hidden_dim_    = 0;
    last_released_ = -1;
    n_seen_        = 0;
    n_forced_      = 0;
    n_replaced_    = 0;
    n_inserted_    = 0;
    n_changed_     = 0;
    max_held_      = 0;
}

// ── Scan: token passing over the trie ───────────────────────────────────────

// Take a blank frame without consuming a piece.
void WordSpotter::try_blank(const Hypothesis & h, const float * row) {
    const float blank = row[blank_id_];
    if (trie_.child_count(h.node) > 0 && h.blanks < params_.maxBlankRun && blank > params_.consumeFloor) {
        Hypothesis n = h;
        n.score      = h.score + blank;
        n.last_blank = true;
        n.blanks     = h.blanks + 1;
        scratch_.push_back(n);
    }
}

// The same piece on two adjacent frames collapses to one: adds probability
// without consuming a piece.
void WordSpotter::try_repeat(const Hypothesis & h, const float * row) {
    if (h.last_blank) {
        return;
    }
    const int piece = trie_.edge_piece(h.node);
    if (piece < 0 || row[piece] < params_.consumeFloor) {
        return;
    }
    Hypothesis n = h;
    n.score      = h.score + row[piece];
    n.last_blank = false;
    n.blanks     = 0;
    scratch_.push_back(n);
}

// Take the next piece of a dictionary word.
void WordSpotter::try_advance(const Hypothesis & h, const float * row, int32_t frame) {
    if (h.n_frames >= kMaxPieces) {
        return;
    }
    const int cur = trie_.edge_piece(h.node);
    // each child is a different word at this junction
    for (int k = 0; k < trie_.child_count(h.node); ++k) {
        const auto c = trie_.child(h.node, k);
        // CTC: an identical adjacent piece needs a blank between
        if (c.first == cur && !h.last_blank) {
            continue;
        }
        if (row[c.first] < params_.consumeFloor) {
            continue;
        }
        Hypothesis n         = h;
        n.node               = static_cast<int32_t>(c.second);
        n.score              = h.score + row[c.first] + params_.pieceBonus;  // bonus steers the search only
        n.last_blank         = false;
        n.blanks             = 0;
        n.frames[h.n_frames] = frame;
        n.n_frames           = h.n_frames + 1;
        scratch_.push_back(n);

        // a word ends here, though decoding may continue past it
        const int w = trie_.word_at(c.second);
        if (w >= 0 && n.score > params_.candidateFloor) {
            Candidate cd;
            cd.word_idx = static_cast<int32_t>(w);
            cd.score    = n.score;
            cd.start    = h.start;
            cd.finish   = frame;
            cd.n_frames = n.n_frames;
            std::copy(n.frames, n.frames + kMaxPieces, cd.frames);
            candidates_.push_back(cd);
        }
    }
}

// Begin a new match at the root, unless the frame is confidently blank.
void WordSpotter::try_start(const float * row, int32_t frame) {
    if (row[blank_id_] > params_.blankCeiling) {
        return;
    }
    for (int k = 0; k < trie_.child_count(0); ++k) {
        const auto c = trie_.child(0, k);
        if (row[c.first] < params_.consumeFloor) {
            continue;
        }
        Hypothesis n;
        n.node       = static_cast<int32_t>(c.second);
        n.score      = row[c.first] + params_.pieceBonus;
        n.start      = frame;
        n.last_blank = false;
        n.blanks     = 0;
        n.n_frames   = 1;
        n.frames[0]  = frame;
        scratch_.push_back(n);

        // a one-piece entry completes on its first frame
        const int w = trie_.word_at(c.second);
        if (w >= 0 && n.score > params_.candidateFloor) {
            Candidate cd;
            cd.word_idx = static_cast<int32_t>(w);
            cd.score    = n.score;
            cd.start    = frame;
            cd.finish   = frame;
            cd.n_frames = 1;
            std::copy(n.frames, n.frames + kMaxPieces, cd.frames);
            candidates_.push_back(cd);
        }
    }
}

// Drop hypotheses too far behind; one survivor per (node, last_blank).
void WordSpotter::prune() {
    float best = -std::numeric_limits<float>::infinity();
    for (const auto & h : scratch_) {
        if (h.score > best) {
            best = h.score;
        }
    }
    hypotheses_.clear();
    for (const auto & h : scratch_) {
        if (h.score < best - params_.beam) {
            continue;
        }
        const size_t  key   = static_cast<size_t>(2 * h.node + (h.last_blank ? 1 : 0));
        const int32_t found = slot_of_[key];
        if (found < 0) {
            slot_of_[key] = static_cast<int32_t>(hypotheses_.size());
            hypotheses_.push_back(h);
        } else if (h.score > hypotheses_[static_cast<size_t>(found)].score) {
            hypotheses_[static_cast<size_t>(found)] = h;
        }
    }
    // clear only the slots this frame took, so the table stays all -1
    for (const auto & h : hypotheses_) {
        slot_of_[static_cast<size_t>(2 * h.node + (h.last_blank ? 1 : 0))] = -1;
    }
    // bound the work per frame (stable, as the reference's merge sort is)
    if (static_cast<int>(hypotheses_.size()) > params_.maxHypotheses) {
        std::stable_sort(hypotheses_.begin(), hypotheses_.end(),
                         [](const Hypothesis & a, const Hypothesis & b) { return a.score > b.score; });
        hypotheses_.resize(static_cast<size_t>(params_.maxHypotheses));
    }
}

void WordSpotter::scan(const float * logp, int n_frames) {
    for (int t = 0; t < n_frames; ++t) {
        const float * row   = logp + static_cast<size_t>(t) * static_cast<size_t>(vocab_size_);
        const int32_t frame = static_cast<int32_t>(n_seen_);
        scratch_.clear();
        // every live hypothesis tries each CTC move
        for (const auto & h : hypotheses_) {
            if (frame - h.start >= params_.maxEntryFrames) {
                continue;
            }
            try_blank(h, row);
            try_repeat(h, row);
            try_advance(h, row, frame);
        }
        try_start(row, frame);
        prune();
        ++n_seen_;
    }
}

// ── Frontier and splice ─────────────────────────────────────────────────────

// Greedy word spans over held ids in [lo, hi), absolute frames.
void WordSpotter::greedy_words(int lo, int hi, std::vector<Span> & out) const {
    out.clear();
    int prev           = -1;
    int last_non_blank = -1;
    for (int a = lo; a < hi; ++a) {
        const int id = held_ids_[static_cast<size_t>(a - base_)];
        if (id != blank_id_) {
            if (id != prev && (enc_.is_word_start(id) || out.empty())) {
                if (!out.empty()) {
                    out.back().b = last_non_blank + 1;  // closes the previous word
                }
                out.push_back({ a, a + 1 });
            }
            last_non_blank = a;
        }
        prev = id;
    }
    if (!out.empty()) {
        out.back().b = last_non_blank + 1;  // and the final one
    }
}

// The earliest frame that could still change; everything before is final.
int WordSpotter::frontier() const {
    const int finish = n_seen_;
    // nothing earlier than a live hypothesis's start can be rewritten
    int       result = finish;
    for (const auto & h : hypotheses_) {
        if (h.start < result) {
            result = h.start;
        }
    }
    if (result < base_) {
        result = base_;
    }
    std::vector<Span> words;
    greedy_words(base_, finish, words);
    for (int it = 0; it <= finish - base_; ++it) {
        const int before = result;
        // an unjudged candidate may still win: its whole span is rewritable
        for (const auto & c : candidates_) {
            if (c.finish >= result && c.start < result) {
                result = c.start;
            }
        }
        // a splice replaces whole words only
        for (const auto & w : words) {
            if (w.a < result && result < w.b) {
                result = w.a;
                break;
            }
        }
        // the last word may grow on the next chunk
        if (!words.empty()) {
            const Span & w = words.back();
            if (finish - w.b < params_.wordCloseBlanks && result > w.a) {
                result = w.a;
            }
        }
        if (result < base_) {
            result = base_;
        }
        if (result == before) {
            return result;
        }
    }
    return result;
}

// Log-prob of the argmax path over [lo, hi) minus the candidate's path (its
// pieces where the search consumed them, blank on the span's other frames),
// search bonuses removed. Never negative up to rounding.
float WordSpotter::deficit(const Candidate & c, int lo, int hi) const {
    const int off    = base_;
    float     greedy = 0.0f;
    for (int a = lo - off; a < hi - off; ++a) {
        greedy += held_logit_[static_cast<size_t>(a)];
    }
    // c.score accumulated every frame from c.start to c.finish, so only the part
    // beyond the candidate needs blank added
    const float bonus     = params_.pieceBonus * static_cast<float>(c.n_frames);
    float       candidate = c.score - bonus;
    for (int a = lo - off; a < c.start - off; ++a) {
        candidate += held_blank_logit_[static_cast<size_t>(a)];
    }
    for (int a = c.finish + 1 - off; a < hi - off; ++a) {
        candidate += held_blank_logit_[static_cast<size_t>(a)];
    }
    const float d = greedy - candidate;
    // NaN (NaN / -inf log-probs) must refuse the splice: `NaN > allowed` is false
    if (std::isnan(d)) {
        return std::numeric_limits<float>::infinity();
    }
    return std::max(d, 0.0f);
}

bool WordSpotter::write_span(const Candidate & c, int lo, int hi) {
    if (!(lo <= c.frames[0] && c.frames[c.n_frames - 1] < hi)) {
        return false;
    }
    // CTC merges a piece into an identical neighbour, which would delete the
    // word beside the splice. The span is blanked first, so only a piece on the
    // edge frame can touch it.
    const int                off    = base_;
    const std::vector<int> & pieces = word_ids_[static_cast<size_t>(c.word_idx)];
    const int                before = (lo > base_) ? held_ids_[static_cast<size_t>(lo - 1 - off)] : last_released_;
    if (c.frames[0] == lo && before == pieces.front()) {
        return false;
    }
    if (c.frames[c.n_frames - 1] == hi - 1 && hi - off < static_cast<int>(held_ids_.size()) &&
        held_ids_[static_cast<size_t>(hi - off)] == pieces.back()) {
        return false;
    }
    for (int a = lo - off; a < hi - off; ++a) {
        held_ids_[static_cast<size_t>(a)]  = blank_id_;
        held_keep_[static_cast<size_t>(a)] = 0.0f;
    }
    for (int k = 0; k < c.n_frames; ++k) {
        held_ids_[static_cast<size_t>(c.frames[k] - off)] = pieces[static_cast<size_t>(k)];
    }
    bool changed = false;
    for (int a = lo - off; a < hi - off && !changed; ++a) {
        changed = held_ids_[static_cast<size_t>(a)] != held_greedy_[static_cast<size_t>(a)];
    }
    n_changed_ += changed ? 1 : 0;
    const float strength = changed ? params_.keepChanged : params_.keepSame;
    for (int k = 0; k < c.n_frames; ++k) {
        held_keep_[static_cast<size_t>(c.frames[k] - off)] = strength;
    }
    return true;
}

// Split off the candidates that finished before `front` (ready to judge).
void WordSpotter::partition_candidates(int front, std::vector<Candidate> & ready) {
    ready.clear();
    std::vector<Candidate> keep;
    for (const auto & c : candidates_) {
        if (c.finish < front) {
            // a forced release may have committed its start already
            if (c.start >= base_) {
                ready.push_back(c);
            }
        } else if (c.start >= base_) {
            keep.push_back(c);
        }
    }
    candidates_.swap(keep);
}

WordSpotter::SpliceSpan WordSpotter::span_for(const Candidate & c, const std::vector<Span> & words) const {
    std::vector<Span> covered, touched;
    for (const auto & w : words) {
        const int inter = std::min(c.finish + 1, w.b) - std::max(c.start, w.a);
        if (inter > 0) {
            if (static_cast<float>(inter) / static_cast<float>(w.b - w.a) >= params_.minOverlap) {
                covered.push_back(w);
            } else {
                touched.push_back(w);
            }
        }
    }
    SpliceSpan r{ SpliceKind::Skip, 0, 0 };
    if (!covered.empty()) {
        r = { SpliceKind::Replace, std::min(covered.front().a, static_cast<int>(c.start)),
              std::max(covered.back().b, static_cast<int>(c.finish) + 1) };
    } else if (touched.empty() && params_.insertInBlank) {
        r = { SpliceKind::Insert, static_cast<int>(c.start), static_cast<int>(c.finish) + 1 };
    } else {
        return { SpliceKind::Skip, 0, 0 };
    }
    // never overwrite a word the candidate does not cover
    for (const auto & w : touched) {
        if (w.a < r.hi && w.b > r.lo) {
            return { SpliceKind::Skip, 0, 0 };
        }
    }
    return r;
}

// Judge each candidate that finished before `front`.
void WordSpotter::splice(int front) {
    std::vector<Candidate> ready;
    partition_candidates(front, ready);
    if (ready.empty()) {
        return;
    }
    // overlapping matches cannot both be used: best score first, skip collisions
    std::stable_sort(ready.begin(), ready.end(),
                     [](const Candidate & a, const Candidate & b) { return a.score > b.score; });
    std::vector<Candidate> chosen;
    for (const auto & c : ready) {
        bool collide = false;
        for (const auto & o : chosen) {
            if (!(c.finish < o.start || c.start > o.finish)) {
                collide = true;
                break;
            }
        }
        if (!collide) {
            chosen.push_back(c);
        }
    }
    std::vector<Span> words;
    greedy_words(base_, front, words);
    for (const auto & c : chosen) {
        const SpliceSpan sp = span_for(c, words);
        if (sp.kind == SpliceKind::Skip) {
            continue;
        }
        const float per     = params_.deficitPerPiece * static_cast<float>(c.n_frames);
        const float allowed = params_.deficitBase + per;
        if (deficit(c, sp.lo, sp.hi) > allowed) {
            continue;
        }
        if (write_span(c, sp.lo, sp.hi)) {
            if (sp.kind == SpliceKind::Insert) {
                ++n_inserted_;
            } else {
                ++n_replaced_;
            }
            greedy_words(base_, front, words);
        }
    }
}

// Release held frames before `front`.
void WordSpotter::release(int front, Released & out) {
    const int n = front - base_;
    if (n <= 0) {
        return;
    }
    splice(front);
    const auto nn  = static_cast<std::ptrdiff_t>(n);
    last_released_ = held_ids_[static_cast<size_t>(n - 1)];
    out.ids.insert(out.ids.end(), held_ids_.begin(), held_ids_.begin() + nn);
    out.keep.insert(out.keep.end(), held_keep_.begin(), held_keep_.begin() + nn);
    held_ids_.erase(held_ids_.begin(), held_ids_.begin() + nn);
    held_greedy_.erase(held_greedy_.begin(), held_greedy_.begin() + nn);
    held_keep_.erase(held_keep_.begin(), held_keep_.begin() + nn);
    held_logit_.erase(held_logit_.begin(), held_logit_.begin() + nn);
    held_blank_logit_.erase(held_blank_logit_.begin(), held_blank_logit_.begin() + nn);
    if (hidden_dim_ > 0) {
        const auto h = nn * static_cast<std::ptrdiff_t>(hidden_dim_);
        out.hidden.insert(out.hidden.end(), held_hidden_.begin(), held_hidden_.begin() + h);
        held_hidden_.erase(held_hidden_.begin(), held_hidden_.begin() + h);
    }
    base_ = front;
}

void WordSpotter::flush(Released & out) {
    out.clear();
    if (!active()) {
        return;
    }
    hypotheses_.clear();
    release(n_seen_, out);
}

void WordSpotter::feed(const float * logp,
                       const int *   ids,
                       const float * hidden,
                       int           n_frames,
                       int           hidden_dim,
                       Released &    out) {
    out.clear();
    if (n_frames <= 0) {
        return;
    }
    if (!active()) {
        out.ids.assign(ids, ids + n_frames);
        out.keep.assign(static_cast<size_t>(n_frames), 0.0f);
        if (hidden_dim > 0 && hidden != nullptr) {
            out.hidden.assign(hidden, hidden + static_cast<size_t>(n_frames) * static_cast<size_t>(hidden_dim));
        }
        return;
    }
    // hold the ids, their log-probs and the hidden rows. An id outside the class
    // range (the contract is the frame's argmax) is held as blank rather than
    // indexing past the row.
    for (int i = 0; i < n_frames; ++i) {
        const float * row = logp + static_cast<size_t>(i) * static_cast<size_t>(vocab_size_);
        const int     id  = (ids[i] >= 0 && ids[i] < vocab_size_) ? ids[i] : blank_id_;
        held_ids_.push_back(id);
        held_greedy_.push_back(id);
        held_keep_.push_back(0.0f);
        held_logit_.push_back(row[id]);
        held_blank_logit_.push_back(row[blank_id_]);
    }
    // Held hidden rows must stay one per held frame. The width is taken from the
    // first feed after nothing is held; a feed of another width while frames are
    // held (a caller switching mid-stream) is zero-padded or truncated to it,
    // rather than misaligning every later row (the release erases rows by count).
    const int in_dim = (hidden != nullptr && hidden_dim > 0) ? hidden_dim : 0;
    if (in_dim != hidden_dim_ && held_ids_.size() == static_cast<size_t>(n_frames)) {
        held_hidden_.clear();
        hidden_dim_ = in_dim;
    }
    if (hidden_dim_ > 0) {
        const size_t d = static_cast<size_t>(hidden_dim_);
        const size_t c = std::min(d, static_cast<size_t>(in_dim));
        for (int i = 0; i < n_frames; ++i) {
            const float * row = (c > 0) ? hidden + static_cast<size_t>(i) * static_cast<size_t>(in_dim) : nullptr;
            held_hidden_.insert(held_hidden_.end(), row, row + c);
            held_hidden_.resize(held_hidden_.size() + (d - c), 0.0f);
        }
    }
    scan(logp, n_frames);

    int front = frontier();
    if (n_seen_ - front > params_.maxHoldFrames) {
        front = n_seen_ - params_.maxHoldFrames;
        ++n_forced_;
    }
    release(front, out);
    max_held_ = std::max(max_held_, static_cast<int>(held_ids_.size()));
}

}  // namespace transcribe::asr4all
