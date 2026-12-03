#!/usr/bin/env python3
"""Offline regression tests for language_probe.py (no network).

Builds a tiny byte-level BPE trained only on English, a matching local
model.safetensors whose embedding rows for unseen-language tokens are shrunk,
and checks fertility/parity, sub-character detection, the embedding probe,
range coalescing and Spearman correlation.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "language_probe.py")
sys.path.insert(0, os.path.dirname(SCRIPT))

import language_probe as lp  # noqa: E402

EN = [
    "the cat sat on the mat and the dog sat on the log",
    "we went to the market to buy bread and milk today",
    "the weather is cold and the trains are late again",
    "children play in the park after school every day",
] * 5
XX = [  # vocabulary never seen in training -> heavy fragmentation
    "kvzoqrt plimbaxu wrrthjk zzyqopl mnbvcxq",
    "qwprtzk xxvbnml jjkqwer ppoiuyt lkjhgfd",
    "zxqvwpt bnmqwrk tyuiopq asdfghk zxcvbnq",
    "mnqwzxv plkojih ugytfrd esxwqaz cdevfrb",
] * 5
ZH = ["今天早上天气很冷", "我奶奶在小花园里种土豆", "图书馆九点开门", "城市里的人骑自行车"] * 5


def write_safetensors(path, name, arr):
    import numpy as np
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    raw = (u32 >> 16).astype(np.uint16).tobytes()  # BF16
    header = json.dumps({name: {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [0, len(raw)]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(raw)


def build_model(root):
    import numpy as np
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(EN * 20, trainer=trainer)
    mdir = os.path.join(root, "toy-model")
    os.makedirs(mdir)
    tok.save(os.path.join(mdir, "tokenizer.json"))
    V = tok.get_vocab_size()
    hidden = 16
    with open(os.path.join(mdir, "config.json"), "w") as f:
        json.dump({"hidden_size": hidden, "vocab_size": V}, f)

    rng = np.random.default_rng(0)
    E = rng.standard_normal((V, hidden)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    en_ids = {i for line in EN for i in tok.encode(line).ids}
    xx_only = {i for line in XX for i in tok.encode(line).ids} - en_ids
    for i in xx_only:  # simulate undertrained rows: tiny norm
        E[i] *= 0.01
    write_safetensors(os.path.join(mdir, "model.safetensors"), "model.embed_tokens.weight", E)
    return mdir


def run(*args):
    r = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
    assert r.returncode == 0, f"CLI failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout


def test_probe_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        mdir = build_model(tmp)
        corpus = os.path.join(tmp, "corpus")
        os.makedirs(corpus)
        for lang, lines in (("en", EN), ("xx", XX), ("zh", ZH)):
            with open(os.path.join(corpus, f"{lang}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        out = os.path.join(tmp, "probe.json")
        run("probe", mdir, "--corpus", corpus, "--embeddings", "--out", out, "--cache-dir", os.path.join(tmp, "cache"))
        rec = json.load(open(out))["models"][mdir]
        assert rec["status"] == "ok", rec
        en, xx, zh = rec["langs"]["en"], rec["langs"]["xx"], rec["langs"]["zh"]
        assert json.load(open(out))["corpus"]["parallel"] is True
        assert en["parity_vs_en"] == 1.0
        assert xx["tokens_per_word"] > 2.0 * en["tokens_per_word"], (en, xx)
        assert xx["multi_token_word_rate"] > 0.9 and en["multi_token_word_rate"] < 0.2, (en, xx)
        assert zh["tokens_per_word"] is None and zh["tokens_per_char"] > 1.5, zh  # unseen CJK -> byte tokens
        assert zh["sub_char_token_rate"] > 0.9 and en["sub_char_token_rate"] == 0.0, (en, zh)

        emb = rec["embeddings"]
        assert emb.get("status") != "error", emb
        e_en, e_xx = emb["langs"]["en"], emb["langs"]["xx"]
        assert e_xx["low_norm_occurrence_rate"] > e_en["low_norm_occurrence_rate"], emb
        assert e_xx["weighted_norm_ratio"] < e_en["weighted_norm_ratio"], emb
        assert e_en["low_norm_occurrence_rate"] < 0.05, emb

        rep = run("report", out)
        assert "## `xx`" in rep and "parity vs en" in rep

        scores = os.path.join(tmp, "scores.csv")
        with open(scores, "w") as f:
            f.write("model,lang,score\n")
            f.write(f"{mdir},en,0.9\n{mdir},xx,0.1\n{mdir},zh,0.3\n")
        cor = run("correlate", out, "--scores", scores, "--permutations", "200")
        assert "parity_vs_en" in cor and "n < 10" in cor
        print(f"ok  probe: en tok/word={en['tokens_per_word']} xx={xx['tokens_per_word']} "
              f"zh sub-char={zh['sub_char_token_rate']} | low-norm occ en={e_en['low_norm_occurrence_rate']} xx={e_xx['low_norm_occurrence_rate']}")


def test_helpers():
    assert lp.coalesce([1, 2, 3, 10, 11, 30], max_gap=4) == [[1, 3], [10, 11], [30, 30]]
    assert lp.coalesce([1, 6], max_gap=4) == [[1, 6]]
    assert lp.coalesce([1, 7], max_gap=4) == [[1, 1], [7, 7]]
    rho, p = lp.spearman([1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12], permutations=500)
    assert abs(rho - 1.0) < 1e-9 and p < 0.05
    rho, _ = lp.spearman([1, 2, 3, 4], [4, 3, 2, 1], permutations=50)
    assert abs(rho + 1.0) < 1e-9
    assert lp.spearman([1, 2], [1, 2]) == (None, None)
    assert lp.is_space_delimited("sv") and not lp.is_space_delimited("zh") and not lp.is_space_delimited("ja_Jpan")
    assert lp.baseline_ids(100, blocks=16, block=128) == list(range(100))
    b = lp.baseline_ids(100000, blocks=4, block=128)
    assert len(b) <= 512 and all(0 <= i < 100000 for i in b)
    print("ok  helpers: coalesce, spearman, baseline sampling")


if __name__ == "__main__":
    test_helpers()
    test_probe_end_to_end()
    print("ALL LANGUAGE-PROBE TESTS PASSED")
