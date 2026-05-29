def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts
def merge(ids, pair, idx):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(idx)
            i = i+ 2  
        else:
            new_ids.append(ids[i])
            i = i + 1
    return new_ids

def merge_and_update(ids, pair, idx, stats):
    a, b = pair
    new_ids = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i+ 1] ==b:
            _bump(stats, pair, -1)
            if new_ids:
                prev_new = new_ids[-1]
                if prev_new == idx:
                    _bump(stats, (idx, a), -1)
                else:
                    _bump(stats,(ids[i-1], a), -1)
                _bump(stats, (prev_new, idx), +1)
            if i + 2 < n:
                _bump(stats,(b, ids[i+2]), -1)
                _bump(stats, (idx, ids[i +2]), +1)
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def _bump(stats, key, delta):
    new_count = stats.get(key, 0) + delta
    if new_count == 0:
        stats.pop(key, None)
    else:
        stats[key] = new_count

class BasicTokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))
        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        stats = get_stats(ids)
        for i in range(num_merges):
            if not stats:
                break 
            pair = max(stats, key=stats.get)
            new_id = 256 + i
            count_before = stats[pair]
            ids = merge_and_update(ids, pair, new_id, stats)
            assert stats == get_stats(ids), f"stats out of sync at merge {i}"
            merges[pair] = new_id              
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {pair} -> {new_id} "
                      f"({vocab[new_id]!r}) had {count_before} occurrences")
        self.merges = merges
        self.vocab = vocab
    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids
    def decode(self, ids):
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        return text_bytes.decode("utf-8", errors="replace")
if __name__ == "__main__":
    tok = BasicTokenizer()
    text = "aaabdaaabac"
    tok.train(text, vocab_size=256 + 3, verbose=True)
    print("\nlearned merges:")
    for pair, idx in tok.merges.items():
        print(f"  {pair} -> {idx}  bytes={tok.vocab[idx]!r}")
    ids = tok.encode(text)
    print(f"\nencode({text!r}) -> {ids}")
    print(f"decode({ids}) -> {tok.decode(ids)!r}")
    assert tok.decode(tok.encode(text)) == text
    print("\nroundtrip identity holds.")