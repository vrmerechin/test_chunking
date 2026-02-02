import pandas as pd
import pytest
from chunk_df import chunk_dataframe_by_column

class TestChunkDataframeByColumn:

    @pytest.fixture
    def sample_df(self):
        dates = pd.date_range(
            "2023-01-01",
            "2024-01-01",
            freq="d"
        )
        df = pd.DataFrame({"dt": dates.repeat(3)})
        return df

    def test_large_group_single_chunk(self, sample_df):
        """Большая группа >= min_chunk_size → чанк сразу"""
        chunks = list(chunk_dataframe_by_column(sample_df, "dt", 10000))
        assert len(chunks[0]) == 1098

    def test_empty_df_raises_warning(self):
        """Пустой df → UserWarning"""
        df = pd.DataFrame({"dt": pd.Series(dtype="datetime64[s]")})
        with pytest.raises(UserWarning, match="df can't must be empty"):
            list(chunk_dataframe_by_column(df, "dt", 10))

    def test_invalid_chunk_size_raises_value_error(self, sample_df):
        """min_chunk_size <=0 → ValueError"""
        with pytest.raises(ValueError, match="min_chunk_size must be positive"):
            list(chunk_dataframe_by_column(sample_df, "dt", 0))
        with pytest.raises(ValueError, match="min_chunk_size must be positive"):
            list(chunk_dataframe_by_column(sample_df, "dt", -5))

    def test_column_not_exists(self, sample_df):
        """Несуществующая колонка → KeyError"""
        with pytest.raises(KeyError):
            list(chunk_dataframe_by_column(sample_df, "nonexistent", 10))