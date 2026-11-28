"""One FASTA reader / accession rule shared by every module."""
import pandas as pd
import pytest

from cafa6.data import accession, header_token, iter_fasta, load_train_protein_ids, read_fasta, read_fasta_dict
from cafa6.embeddings import read_fasta as embeddings_read_fasta
from cafa6.experiments.baseline import load_folds

CASES = [
    (">sp|P12345|NAME_HUMAN some description", "P12345"),
    (">sp|P12345|NAME_HUMAN", "P12345"),
    (">sp|P12345|NAME_HUMAN   \t", "P12345"),   # trailing whitespace
    (">TR001", "TR001"),                        # no `|`
    (">TR001 9606", "TR001"),
    (">TR001  ", "TR001"),
    (">sp|P12345", "sp|P12345"),                # only two parts: whole token
    (">tr|A0A|B|C", "A0A"),
    (">", ""),
]


@pytest.mark.parametrize("header,expected", CASES)
def test_accession_rule(header, expected):
    assert accession(header) == expected
    assert accession(header[1:]) == expected  # with or without the leading ">"


def test_all_readers_agree_on_edge_cases(tmp_path):
    fasta = tmp_path / "x.fasta"
    fasta.write_text("".join(f"{h}\nMKV\n\nLL  \n" for h, e in CASES if e))
    expected = [e for _, e in CASES if e]
    assert [a for a, _ in iter_fasta(fasta)] == expected
    assert [a for a, _ in embeddings_read_fasta(fasta)] == expected
    assert read_fasta(fasta) == embeddings_read_fasta(fasta)
    assert load_train_protein_ids(fasta) == expected
    assert list(read_fasta_dict(fasta)) == list(dict.fromkeys(expected))  # dict: duplicates collapse
    assert set(read_fasta_dict(fasta).values()) == {"MKVLL"}
    assert embeddings_read_fasta(fasta, limit=2) == [(e, "MKVLL") for e in expected[:2]]


def test_load_folds_uses_the_same_rule(tmp_path):
    folds = tmp_path / "folds.tsv"
    pd.DataFrame({"protein": ["sp|P12345|NAME_HUMAN", "TR001", "sp|P9"], "fold": [0, 1, 2]}).to_csv(
        folds, sep="\t", index=False)
    assert load_folds(folds) == {"P12345": 0, "TR001": 1, "sp|P9": 2}


def test_header_token_keeps_the_whole_first_token_for_cluster_split_ids(tmp_path):
    fasta = tmp_path / "x.fasta"
    fasta.write_text(">sp|P12345|NAME_HUMAN desc\nMKV\n>TR001 9606\nLL\n")
    assert header_token(">sp|P12345|NAME_HUMAN desc") == "sp|P12345|NAME_HUMAN"
    assert header_token("") == ""
    assert list(iter_fasta(fasta, key=header_token)) == [("sp|P12345|NAME_HUMAN", "MKV"), ("TR001", "LL")]
