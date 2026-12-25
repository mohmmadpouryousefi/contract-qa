"""BM25 over the chunk table's English lexemes (agent v5's check_contracts retrieval, and eval_search --ranking bm25).

score(chunk) = sum over the query's distinct lexemes q of idf(q) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / avgdl))
idf(q) = ln(1 + (N - df + 0.5) / (df + 0.5))

tf is the lexeme's number of positions in the chunk's tsvector (to_tsvector('english'): stemmed, stop words dropped),
dl the chunk's total positions, avgdl the mean over the corpus, N the number of chunks and df the chunks containing the
lexeme, all from the corpus being searched (its database). Each query lexeme counts once. Ties are broken by chunk
order. No labels are used.
"""

import math

K1 = 1.2
B = 0.75


def idf(n: int, df: int) -> float:
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def score(tf: dict[str, int], dl: int, avgdl: float, df: dict[str, int], n: int) -> float:
    """BM25 of one chunk: tf maps each query lexeme found in the chunk to its count there."""
    norm = K1 * (1 - B + B * dl / avgdl)
    return sum(idf(n, df[lex]) * t * (K1 + 1) / (t + norm) for lex, t in tf.items() if t > 0)
