import numpy as np
import pytest

from steam_ijepa.similarity import cosine_similarity_matrix, top_k_matches


class TestCosineSimilarityMatrix:
    def test_identical_vectors(self):
        features = np.array([[1.0, 0.0], [1.0, 0.0]])
        sim = cosine_similarity_matrix(features)
        assert sim.shape == (2, 2)
        assert sim[0, 1] == pytest.approx(1.0)
        assert sim[0, 0] == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        features = np.array([[1.0, 0.0], [0.0, 1.0]])
        sim = cosine_similarity_matrix(features)
        assert sim[0, 1] == pytest.approx(0.0, abs=1e-9)

    def test_opposite_vectors(self):
        features = np.array([[1.0, 0.0], [-1.0, 0.0]])
        sim = cosine_similarity_matrix(features)
        assert sim[0, 1] == pytest.approx(-1.0)

    def test_zero_vector_no_nan(self):
        features = np.array([[0.0, 0.0], [1.0, 0.0]])
        sim = cosine_similarity_matrix(features)
        assert not np.isnan(sim).any()

    def test_rejects_non_2d(self):
        with pytest.raises(ValueError):
            cosine_similarity_matrix(np.array([1.0, 2.0]))


class TestTopKMatches:
    def test_excludes_self(self):
        sim = np.array([
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.2],
            [0.1, 0.2, 1.0],
        ])
        matches = top_k_matches(sim, query_index=0, k=2, exclude_self=True)
        indices = [i for i, _ in matches]
        assert 0 not in indices
        assert indices == [1, 2]
        assert matches[0][1] > matches[1][1]

    def test_includes_self_when_requested(self):
        sim = np.eye(3)
        matches = top_k_matches(sim, query_index=1, k=1, exclude_self=False)
        assert matches[0][0] == 1

    def test_k_capped_at_available(self):
        sim = np.eye(3)
        matches = top_k_matches(sim, query_index=0, k=10)
        assert len(matches) == 2

    def test_invalid_query_index(self):
        sim = np.eye(3)
        with pytest.raises(ValueError):
            top_k_matches(sim, query_index=5, k=1)

    def test_rejects_non_square(self):
        with pytest.raises(ValueError):
            top_k_matches(np.ones((2, 3)), query_index=0, k=1)
