"""Tests for the ChunkedArray abstraction and the public rawData/normed API.

These verify that ChunkedArray reproduces NumPy semantics for the operations
CyteArc relies on, and that the documented datastore access patterns from the
vignettes keep working.
"""

import numpy as np
import pytest
import zarr

from cytearc.matrix import ChunkedArray


@pytest.fixture
def backed_pair(tmp_path):
    rng = np.random.default_rng(0)
    n, m = 230, 70
    dense = rng.integers(0, 6, size=(n, m)).astype(np.uint32)
    root = zarr.open_group(str(tmp_path / "ca.zarr"), mode="w")
    z = root.create_array("counts", shape=(n, m), chunks=(64, 32), dtype="uint32")
    z[:, :] = dense
    return ChunkedArray(root["counts"], nthreads=4), dense


class TestChunkedArrayParity:
    def test_shape_and_blocks(self, backed_pair):
        ca, dense = backed_pair
        from cytearc.storage.layout import array_shard_rows

        assert ca.shape == dense.shape
        stream_rows = array_shard_rows(ca._backing)
        assert ca.numblocks[0] == int(np.ceil(dense.shape[0] / stream_rows))
        blocks = list(ca.stream_blocks(nthreads=1))
        assert len(blocks) == ca.numblocks[0]
        np.testing.assert_array_equal(np.vstack(blocks), dense)

    def test_compute(self, backed_pair):
        ca, dense = backed_pair
        computed = ca.compute()
        assert computed.dtype == dense.dtype
        np.testing.assert_array_equal(computed, dense)

    @pytest.mark.parametrize("axis", [0, 1])
    def test_reductions(self, backed_pair, axis):
        ca, dense = backed_pair
        # Sums and means of the small integer counts are exact in any order.
        sums = ca.sum(axis=axis).compute()
        assert sums.dtype == dense.sum(axis).dtype
        np.testing.assert_array_equal(sums, dense.sum(axis))
        np.testing.assert_array_equal(ca.mean(axis=axis).compute(), dense.mean(axis))
        # Column variances merge the moments of the row blocks, so they round
        # differently from NumPy's two passes over the whole matrix.
        np.testing.assert_allclose(
            ca.var(axis=axis).compute(), dense.var(axis), rtol=1e-13
        )
        np.testing.assert_array_equal(ca.sum(axis=axis - 2).compute(), dense.sum(axis))

    def test_count_nonzero_and_argmax(self, backed_pair):
        ca, dense = backed_pair
        np.testing.assert_array_equal(
            np.asarray(ca.count_nonzero(axis=1)), np.count_nonzero(dense, axis=1)
        )
        np.testing.assert_array_equal(np.asarray(ca.argmax(axis=1)), dense.argmax(1))
        with pytest.raises(NotImplementedError, match="argmax\\(axis=0\\)"):
            ca.argmax(axis=0).compute()

    def test_mean_and_std_matches_numpy_and_rejects_other_axes(self, backed_pair):
        ca, dense = backed_pair
        mean, std = ca.mean_and_std(axis=0)
        np.testing.assert_array_equal(mean, dense.mean(axis=0))
        # The deviations merge across row blocks, unlike NumPy's two passes.
        np.testing.assert_allclose(std, dense.std(axis=0), rtol=1e-13)
        with pytest.raises(
            NotImplementedError, match="mean_and_std only supports axis=0"
        ):
            ca.mean_and_std(axis=1)

    def test_boolean_comparison_reduction(self, backed_pair):
        ca, dense = backed_pair
        assert (ca > 0).dtype == np.dtype(bool)
        np.testing.assert_array_equal(
            (ca > 0).sum(axis=0).compute(), (dense > 0).sum(0)
        )

    def test_scalar_reductions_weight_the_short_final_block(self, backed_pair):
        ca, dense = backed_pair
        np.testing.assert_array_equal(ca.mean().compute(), dense.mean())
        # The variance pools the moments of the blocks, which NumPy sums in
        # another order.
        np.testing.assert_allclose(ca.var().compute(), dense.var(), rtol=1e-12)
        assert ca.count_nonzero().compute() == np.count_nonzero(dense)

    def test_fancy_subset(self, backed_pair):
        ca, dense = backed_pair
        rng = np.random.default_rng(1)
        fidx = np.sort(rng.choice(dense.shape[1], 25, replace=False))
        cidx = np.sort(rng.choice(dense.shape[0], 90, replace=False))
        sub = ca[:, fidx][cidx, :]
        ref = dense[:, fidx][cidx, :]
        assert sub.shape == ref.shape
        np.testing.assert_array_equal(sub.compute(), ref)
        np.testing.assert_array_equal(sub.sum(axis=1).compute(), ref.sum(1))

    def test_lib_size_normalization(self, backed_pair):
        ca, dense = backed_pair
        sub = ca[:, np.arange(dense.shape[1])]
        scalar = dense.sum(1).astype(float)
        scalar[scalar == 0] = 1
        normed = 1e4 * sub / scalar.reshape(-1, 1)
        ref = 1e4 * dense / scalar.reshape(-1, 1)
        np.testing.assert_array_equal(normed.compute(), ref)
        np.testing.assert_array_equal(np.log1p(normed).compute(), np.log1p(ref))

    def test_clr_with_axis0_inside_expression(self, backed_pair):
        ca, dense = backed_pair
        rng = np.random.default_rng(2)
        fidx = np.sort(rng.choice(dense.shape[1], 20, replace=False))
        cidx = np.sort(rng.choice(dense.shape[0], 80, replace=False))
        sub = ca[:, fidx][cidx, :]
        ref = dense[:, fidx][cidx, :]
        f = np.exp(np.log1p(sub).sum(axis=0) / len(sub))
        clr = np.log1p(sub / f)
        ref_f = np.exp(np.log1p(ref).sum(0) / ref.shape[0])
        # The column sums add the row blocks' sums, which NumPy adds row by row.
        np.testing.assert_allclose(clr.compute(), np.log1p(ref / ref_f), rtol=1e-13)

    def test_column_subset_after_ops(self, backed_pair):
        ca, dense = backed_pair
        scalar = dense.sum(1).astype(float)
        scalar[scalar == 0] = 1
        normed = np.log1p(1e4 * ca / scalar.reshape(-1, 1))
        ref = np.log1p(1e4 * dense / scalar.reshape(-1, 1))
        cols = np.array([3, 10, 25, 40])
        np.testing.assert_array_equal(normed[:, cols].compute(), ref[:, cols])

    def test_column_subset_after_two_dimensional_row_broadcast(self, backed_pair):
        ca, dense = backed_pair
        row_values = np.linspace(1.0, 2.0, dense.shape[1]).reshape(1, -1)
        transformed = ca * row_values
        cols = np.array([3, 10, 25, 40])

        np.testing.assert_array_equal(
            transformed[:, cols].compute(),
            (dense * row_values)[:, cols],
        )

    def test_from_numpy(self, backed_pair):
        _, dense = backed_pair
        ca = ChunkedArray.from_numpy(dense.astype(float), block_size=50, nthreads=2)
        np.testing.assert_array_equal(ca.compute(), dense.astype(float))
        np.testing.assert_array_equal(ca.sum(axis=0).compute(), dense.sum(0))


class TestNumpySemantics:
    def test_one_dimensional_operands_align_with_columns_on_square_matrices(self):
        values = np.arange(1, 10, dtype=np.float64).reshape(3, 3)
        ca = ChunkedArray.from_numpy(values, block_size=2)
        column_means = values.mean(axis=0)

        np.testing.assert_allclose((ca - column_means).compute(), values - column_means)
        np.testing.assert_allclose(
            (ca / ca.sum(axis=0)).compute(), values / values.sum(axis=0)
        )
        f = np.exp(np.log1p(ca).sum(axis=0) / len(ca))
        np.testing.assert_allclose(
            np.log1p(ca / f).compute(),
            np.log1p(values / np.exp(np.log1p(values).mean(axis=0))),
        )
        row_totals = values.sum(axis=1).reshape(-1, 1)
        np.testing.assert_allclose(
            (ca[np.array([2, 0]), :] / row_totals[[2, 0]]).compute(),
            values[[2, 0]] / row_totals[[2, 0]],
        )

    def test_full_shape_operands_and_boolean_keys_follow_numpy(self):
        values = np.arange(1, 13, dtype=np.float64).reshape(4, 3)
        offsets = np.arange(12, dtype=np.float64).reshape(4, 3) * 10
        ca = ChunkedArray.from_numpy(values, block_size=2)
        rows = np.array([True, False, True, True])
        cols = np.array([False, True, True])

        shifted = ca + offsets
        np.testing.assert_array_equal(
            shifted[:, np.array([2, 0])].compute(), (values + offsets)[:, [2, 0]]
        )
        np.testing.assert_array_equal(
            shifted[rows][:, cols].compute(), (values + offsets)[rows][:, cols]
        )
        reflected = offsets - ca
        np.testing.assert_array_equal(
            reflected[:, cols].compute(), (offsets - values)[:, cols]
        )
        np.testing.assert_array_equal(
            ca[rows, cols].compute(), values[np.ix_(rows, cols)]
        )
        with pytest.raises(
            IndexError,
            match="size of axis is 4 but size of corresponding boolean axis is 2",
        ):
            ca[np.array([True, False])]

    def test_operands_that_numpy_cannot_broadcast_are_rejected(self):
        ca = ChunkedArray.from_numpy(np.ones((2, 3)))
        with pytest.raises(ValueError, match=r"scale rows with a \(2, 1\) array"):
            ca * np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="does not broadcast"):
            ca + np.ones((3, 3))
        np.testing.assert_allclose(
            (ca * np.array([2.0])).compute(), np.full((2, 3), 2.0)
        )

    def test_reductions_of_zero_rows_match_numpy(self):
        values = np.arange(12, dtype=np.float64).reshape(4, 3)
        empty = ChunkedArray.from_numpy(values, block_size=2)[
            np.array([], dtype=np.int64), :
        ]
        reference = values[:0]
        with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
            expected_mean = reference.mean(axis=0)
        for axis in (0, 1):
            np.testing.assert_array_equal(
                empty.sum(axis=axis).compute(), reference.sum(axis=axis)
            )
            np.testing.assert_array_equal(
                empty.count_nonzero(axis=axis).compute(),
                np.count_nonzero(reference, axis=axis),
            )
        np.testing.assert_array_equal(empty.mean(axis=0).compute(), expected_mean)
        assert empty.mean(axis=1).compute().shape == (0,)
        assert empty.var(axis=1).compute().shape == (0,)
        assert empty.argmax(axis=1).compute().shape == (0,)
        assert empty.sum().compute() == 0
        mean, std = empty.mean_and_std()
        assert mean.shape == std.shape == (3,)
        assert np.isnan(mean).all() and np.isnan(std).all()

    def test_zero_row_means_and_variances_take_the_float64_accumulator(self):
        values = np.arange(12, dtype=np.float32).reshape(4, 3)
        empty = ChunkedArray.from_numpy(values, block_size=2)[
            np.array([], dtype=np.int64), :
        ]
        for op in ("mean", "var"):
            columns = getattr(empty, op)(axis=0).compute()
            assert columns.dtype == np.float64 and np.isnan(columns).all()
            assert getattr(empty, op)(axis=1).compute().dtype == np.float64
            assert np.isnan(getattr(empty, op)().compute())

    def test_sum_accumulates_in_a_requested_dtype(self):
        # Above 2**24 float32 holds only even integers, so its own sums round
        # the odd totals that a float64 accumulator keeps.
        values = np.array([[2.0**24, 1.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float32)
        ca = ChunkedArray.from_numpy(values, block_size=1)
        for axis in (None, 0, 1):
            actual = ca.sum(axis=axis, dtype=np.float64).compute()
            assert actual.dtype == np.float64
            np.testing.assert_array_equal(
                actual, values.sum(axis=axis, dtype=np.float64)
            )
        assert ca.sum(axis=0).compute().dtype == np.float32
        empty = ca[np.array([], dtype=np.int64), :]
        for axis in (0, 1):
            expected = values[:0].sum(axis=axis, dtype=np.int64)
            actual = empty.sum(axis=axis, dtype=np.int64).compute()
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)

    def test_reduction_axes_are_validated(self):
        values = np.arange(6, dtype=np.float64).reshape(2, 3)
        ca = ChunkedArray.from_numpy(values)
        np.testing.assert_allclose(ca.sum(axis=-1).compute(), values.sum(axis=-1))
        np.testing.assert_allclose(ca.mean(axis=-2).compute(), values.mean(axis=-2))
        with pytest.raises(np.exceptions.AxisError):
            ca.sum(axis=2)
        with pytest.raises(TypeError, match="axis"):
            ca.sum(axis=True)
        with pytest.raises(ValueError, match="axis=None"):
            ca.argmax().compute()

    def test_scalar_and_non_integer_keys_are_rejected(self):
        values = np.arange(6, dtype=np.float64).reshape(2, 3)
        ca = ChunkedArray.from_numpy(values)
        scalar = "ChunkedArray keys must be slices or one-dimensional index arrays"
        for key, message in (
            (1, scalar),
            ((slice(None), 1), scalar),
            (np.int64(0), scalar),
            ([[0]], scalar),
            (
                np.array([0.5]),
                "ChunkedArray index arrays must hold integers or booleans",
            ),
        ):
            with pytest.raises(IndexError, match=message):
                ca[key]
        np.testing.assert_array_equal(ca[[1]].compute(), values[[1]])
        np.testing.assert_array_equal(ca[1:2, [2, 0]].compute(), values[1:2, [2, 0]])
        np.testing.assert_array_equal(ca[[]].compute(), values[[]])

    def test_unsupported_ufunc_keywords_are_rejected(self):
        ca = ChunkedArray.from_numpy(np.ones((2, 2)))
        # NumPy raises once the matrix declines the ufunc call.
        with pytest.raises(
            TypeError, match=r"NotImplemented from __array_ufunc__\(<ufunc 'log1p'>"
        ):
            np.log1p(ca, where=np.zeros((2, 2), dtype=bool))
        with pytest.raises(
            TypeError, match=r"NotImplemented from __array_ufunc__\(<ufunc 'add'>"
        ):
            np.add(ca, 1, casting="unsafe")
        assert np.log1p(ca, dtype=np.float32).compute().dtype == np.float32

    def test_mixed_reduction_operands_stay_lazy(self, monkeypatch):
        values = np.arange(1, 7, dtype=np.float64).reshape(2, 3)
        ca = ChunkedArray.from_numpy(values)
        column_sums = ca.sum(axis=0)
        column_sums.compute()
        computed = []
        original = ChunkedArray.compute

        def compute(self, *args, **kwargs):
            computed.append(self)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(ChunkedArray, "compute", compute)
        scaled = column_sums * ca
        assert isinstance(scaled, ChunkedArray)
        assert computed == []
        np.testing.assert_allclose(scaled.compute(), values.sum(axis=0) * values)
        assert isinstance(column_sums > ca, ChunkedArray)
        with pytest.raises(TypeError, match="two ChunkedArrays"):
            ca + ca

    def test_array_conversion_honors_copy(self):
        values = np.arange(6, dtype=np.float64).reshape(2, 3)
        ca = ChunkedArray.from_numpy(values)
        np.testing.assert_array_equal(np.asarray(ca, copy=True), values)
        assert np.asarray(ca, dtype=np.float32).dtype == np.float32
        with pytest.raises(ValueError, match="new array"):
            np.asarray(ca, copy=False)
        reduction = ca.sum(axis=0)
        copied = np.asarray(reduction, copy=True)
        copied[0] = -1
        assert reduction.compute()[0] == values[:, 0].sum()
        converted = np.asarray(reduction, dtype=np.float32)
        assert converted.dtype == np.float32
        np.testing.assert_array_equal(converted, values.sum(axis=0))
        with pytest.raises(ValueError, match="avoid copy"):
            np.asarray(reduction, dtype=np.float32, copy=False)
        assert np.shares_memory(np.asarray(reduction), reduction.compute())


class TestRowAndColumnValues:
    """A function of each block's row and column values keeps them aligned.

    Every expected value is computed one at a time from the value's own row and
    column, so it holds whichever rows and columns a selection keeps.
    """

    @staticmethod
    def _function(values, rows, columns):
        # Swapped or misaligned arrays change the result.
        return (values - rows * columns) / (rows + 2 * columns)

    def _pair(self, array, dense):
        rows = np.linspace(1.0, 2.0, dense.shape[0])
        columns = np.geomspace(3.0, 50.0, dense.shape[1])
        expected = np.empty(dense.shape)
        for row, column in np.ndindex(dense.shape):
            expected[row, column] = self._function(
                float(dense[row, column]), float(rows[row]), float(columns[column])
            )
        deferred = array._with_row_and_column_values(self._function, rows, columns)
        return deferred, expected

    @pytest.mark.parametrize(
        "columns",
        [
            slice(None),
            slice(None, None, -1),
            slice(20, 45),
            np.array([41, 3, 69, 3]),
            np.arange(70) % 3 == 0,
            np.array([12]),
            np.array([], dtype=np.int64),
        ],
        ids=["every", "reversed", "run", "unordered", "mask", "one", "none"],
    )
    @pytest.mark.parametrize(
        "rows",
        [
            slice(None),
            slice(100, 190),
            np.array([5, 64, 65, 229]),
            np.arange(230) % 7 == 0,
            np.array([130]),
            np.array([], dtype=np.int64),
        ],
        ids=["every", "run", "listed", "mask", "one", "none"],
    )
    def test_selections_keep_the_values_of_their_rows_and_columns(
        self, backed_pair, rows, columns
    ):
        counts, dense = backed_pair
        for array in (counts, ChunkedArray.from_numpy(dense, block_size=50)):
            deferred, expected = self._pair(array, dense)
            selected = expected[rows][:, columns]
            for picked in (deferred[rows, columns], deferred[:, columns][rows]):
                assert picked.dtype == np.float64
                np.testing.assert_array_equal(picked.compute(), selected)
                np.testing.assert_allclose(
                    picked.sum(axis=1).compute(), selected.sum(axis=1), rtol=1e-12
                )

    def test_later_selections_and_operations_follow_earlier_ones(self, backed_pair):
        counts, dense = backed_pair
        deferred, expected = self._pair(counts, dense)
        offsets = np.arange(70.0)
        first, second = np.array([60, 2, 31, 8]), np.array([3, 1])

        shifted = (deferred - offsets)[:, first][10:200][:, second]

        np.testing.assert_array_equal(
            shifted.compute(), (expected - offsets)[10:200][:, first[second]]
        )
        blocks = list(deferred[:, first].stream_blocks(nthreads=1))
        assert len(blocks) > 1
        np.testing.assert_array_equal(np.vstack(blocks), expected[:, first])

    @pytest.mark.parametrize("shape", [(1, 1), (1, 4), (4, 1), (4, 4)])
    def test_matrices_of_one_row_or_column_do_not_confuse_the_axes(self, shape):
        dense = np.arange(1.0, 1 + np.prod(shape)).reshape(shape)
        deferred, expected = self._pair(
            ChunkedArray.from_numpy(dense, block_size=1), dense
        )
        np.testing.assert_array_equal(deferred.compute(), expected)
        for kept in ([], [0], [shape[0] - 1]):
            np.testing.assert_array_equal(deferred[kept].compute(), expected[kept])
        for kept in ([], [0], [shape[1] - 1]):
            np.testing.assert_array_equal(
                deferred[:, kept].compute(), expected[:, kept]
            )

    def test_memory_plans_count_both_arrays(self, backed_pair):
        counts, _ = backed_pair
        rows, columns = np.ones(230), np.ones(70)
        deferred = counts._with_row_and_column_values(self._function, rows, columns)
        held = deferred._resident_bytes() - counts._resident_bytes()
        assert held == rows.nbytes + columns.nbytes

    def test_arrays_of_other_lengths_are_refused(self, backed_pair):
        counts, _ = backed_pair
        for rows, columns in ((np.ones(70), np.ones(230)), (np.ones(230), np.ones(1))):
            with pytest.raises(ValueError, match="cannot reshape array"):
                counts._with_row_and_column_values(self._function, rows, columns)


class TestStreamedMoments:
    """Means and variances neither overflow nor cancel, whatever the blocks."""

    @pytest.mark.parametrize("block_size", [1, 3])
    def test_integer_means_do_not_overflow(self, block_size):
        for values in (
            np.array([[2**63], [2**63]], dtype=np.uint64),
            np.full((3, 1), 2**62, dtype=np.int64),
        ):
            ca = ChunkedArray.from_numpy(values, block_size=block_size)
            for axis in (0, None):
                actual = ca.mean(axis=axis).compute()
                assert actual.dtype == np.float64
                np.testing.assert_array_equal(actual, values.mean(axis=axis))

    @pytest.mark.parametrize("block_size", [1, 3])
    def test_variances_of_large_offsets_do_not_cancel(self, block_size):
        for column in ([1e9, 1e9 + 1], [1e8, 1e8 + 1, 1e8 + 2, 1e8 + 3]):
            values = np.asarray(column).reshape(-1, 1)
            ca = ChunkedArray.from_numpy(values, block_size=block_size)
            assert ca.var(axis=0).compute()[0] == values.var()
            assert ca.var().compute() == values.var()
            mean, std = ca.mean_and_std()
            assert mean[0] == values.mean()
            assert std[0] == values.std()

    @pytest.mark.parametrize("block_size", [3_000, 10_007])
    def test_constant_float32_columns_have_zero_variance(self, block_size):
        row = np.random.default_rng(0).random(50, dtype=np.float32) * 100
        values = np.repeat(row[None, :], 10_007, axis=0)
        ca = ChunkedArray.from_numpy(values, block_size=block_size)

        np.testing.assert_array_equal(ca.var(axis=0).compute(), np.zeros(50))
        np.testing.assert_array_equal(ca.mean(axis=0).compute(), row.astype(float))
        mean, std = ca.mean_and_std()
        np.testing.assert_array_equal(mean, row.astype(float))
        np.testing.assert_array_equal(std, np.zeros(50))
        np.testing.assert_allclose(
            ca.var().compute(), values.astype(float).var(), rtol=1e-12
        )

    @pytest.mark.parametrize("dtype", [bool, np.float32])
    def test_means_and_variances_are_float64_on_every_axis(self, dtype):
        values = (np.arange(35).reshape(7, 5) % 6 / 7).astype(dtype)
        ca = ChunkedArray.from_numpy(values, block_size=3)
        widened = values.astype(np.float64)
        for axis in (0, 1, None):
            mean = ca.mean(axis=axis).compute()
            var = ca.var(axis=axis).compute()
            assert mean.dtype == var.dtype == np.float64
            np.testing.assert_allclose(mean, widened.mean(axis=axis), rtol=1e-15)
            np.testing.assert_allclose(var, widened.var(axis=axis), rtol=1e-13)


class TestPublicApiCompat:
    """Mirror the rawData/normed usage documented in the vignettes."""

    def test_rawdata_is_chunked(self, datastore):
        assay = datastore.RNA
        raw = assay.rawData
        counts = assay.matrixGroup["counts"]
        assert isinstance(raw, ChunkedArray)
        assert raw.shape == counts.shape == (assay.cells.N, assay.feats.N)
        assert raw.dtype == counts.dtype
        np.testing.assert_array_equal(raw[:5, :40].compute(), counts[:5, :40])

    def test_rawdata_mean_axis0_compute_reshape(self, datastore):
        # Pattern from the MNIST vignette.
        fidx = np.arange(20)
        cidx = datastore.RNA.cells.active_index("I")[:50]
        out = (
            datastore.RNA.rawData[:, fidx][cidx, :]
            .mean(axis=0)
            .compute()
            .reshape(1, -1)
        )
        counts = datastore.RNA.matrixGroup["counts"]
        expected = counts.get_orthogonal_selection((cidx, fidx)).mean(axis=0)
        np.testing.assert_array_equal(out, expected.reshape(1, -1))

    def test_normed_mean_axis1_compute(self, datastore):
        # Pattern from the pseudotime dynamics vignette.
        assay = datastore.RNA
        vals = assay.normed().mean(axis=1).compute()
        # Library-size normalization scales each cell's values to sum to the
        # size factor over all features, so every row mean is sf / features.
        assert vals.shape == assay.cells.active_index("I").shape
        np.testing.assert_allclose(vals, assay.sf / assay.feats.N, rtol=1e-10)

    def test_custom_normmethod_numpy_semantics(self, datastore):
        # User-overridable normMethod must accept NumPy-like array semantics.
        def custom(_, counts):
            lib = counts.sum(axis=1).reshape(-1, 1)
            return np.log2(counts / lib * 1000 + 1)

        assay = datastore.RNA
        cells = assay.cells.active_index("I")
        # The first 1,000 features share one stored chunk, and every cell
        # has counts among them.
        features = np.arange(1_000)
        original = assay.normMethod
        try:
            assay.normMethod = custom
            out = assay.normed(feat_idx=features).compute()
        finally:
            assay.normMethod = original
        counts = assay.matrixGroup["counts"].get_orthogonal_selection((cells, features))
        expected = np.log2(counts / counts.sum(axis=1, keepdims=True) * 1000 + 1)
        np.testing.assert_array_equal(out, expected)


def test_a_scalar_variance_pools_the_blocks_of_one_row_of_a_million_columns():
    ca = ChunkedArray.from_numpy(np.ones((1, 1_000_000), dtype=np.uint8), block_size=1)
    assert ca.var().compute() == 0.0


class TestTransposedReads:
    """Row blocks read from a stored transpose match those read from rows."""

    # Writing the hundreds of small chunks of the pair takes seconds, and the
    # tests only read it, so they share one.
    @pytest.fixture(scope="class")
    @classmethod
    def counts_pair(cls):
        from zarr.storage import MemoryStore

        from cytearc.storage.count_matrix import CountMatrixPolicy
        from cytearc.storage.schema import create_zarr_count_assay
        from cytearc.writers.counts_t import finalize_writer_counts_t
        from tests.storage_helpers import finalize_test_counts

        dense = np.random.default_rng(7).integers(0, 30, (173, 401), dtype=np.uint16)
        root = zarr.open_group(store=MemoryStore(), mode="w")
        features = np.array([f"g{index}" for index in range(dense.shape[1])])
        counts = create_zarr_count_assay(
            root,
            "RNA",
            None,
            dense.shape[0],
            features,
            features,
            dense.dtype,
            policy=CountMatrixPolicy(unitBytes=2_000, chunkBytes=200),
        )
        counts[:] = dense
        finalize_test_counts(counts)
        finalize_writer_counts_t(root, "RNA", None)
        return root["RNA/counts"], root["RNA/countsT"], dense

    @staticmethod
    def stream(values, **options):
        from cytearc.storage.execution import execution_report_scope

        with execution_report_scope() as reports:
            blocks = list(
                values._stream_blocks(nthreads=2, msg=None, prefetch=None, **options)
            )
        return blocks, {report.unitKind for report in reports}

    @pytest.mark.parametrize("rows", [None, np.arange(3, 170, 2)])
    def test_operations_see_the_same_blocks(self, counts_pair, rows):
        from cytearc.storage.budget import ResourceBudget

        counts, counts_t, dense = counts_pair
        matrix = ChunkedArray(
            counts, nthreads=2, resources=ResourceBudget(2**30, 2)
        ).with_transposed(counts_t)
        selected = matrix[:, [21, 1, 7]]
        if rows is not None:
            selected = selected[rows, :]
        totals = np.arange(1, len(selected) + 1, dtype=np.float64)
        values = np.log1p(selected * 2.5 / totals.reshape(-1, 1), dtype=np.float64)
        expected, row_kinds = self.stream(values, row_mask=None)
        actual, kinds = self.stream(values, row_mask=None, allow_transposed=True)
        assert row_kinds == {"countsRowBlock"}
        assert kinds == {"countsTCellBand"}
        assert [len(block) for block in actual] == [len(block) for block in expected]
        for block, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(block, reference)
        reference_rows = dense if rows is None else dense[rows]
        np.testing.assert_array_equal(
            np.concatenate(actual),
            np.log1p(reference_rows[:, [21, 1, 7]] * 2.5 / totals.reshape(-1, 1)),
        )

    def test_rows_are_read_where_the_transpose_cannot_serve(self, counts_pair):
        from cytearc.storage.budget import ResourceBudget

        counts, counts_t, dense = counts_pair
        matrix = ChunkedArray(
            counts, nthreads=2, resources=ResourceBudget(2**30, 2)
        ).with_transposed(counts_t)
        reordered = matrix[:, [21, 1, 7]][[12, 2, 40], :]
        blocks, kinds = self.stream(reordered, row_mask=None, allow_transposed=True)
        assert kinds == {"countsRowBlock"}
        np.testing.assert_array_equal(
            np.concatenate(blocks), dense[[12, 2, 40]][:, [21, 1, 7]]
        )
        selected = matrix[:, [21, 1, 7]]
        mask = np.zeros(len(selected), dtype=bool)
        mask[::3] = True
        blocks, kinds = self.stream(selected, row_mask=mask, allow_transposed=True)
        assert kinds == {"countsRowBlock"}
        np.testing.assert_array_equal(
            np.concatenate(blocks), dense[mask][:, [21, 1, 7]]
        )
        # Streams that do not allow the transpose read rows.
        assert self.stream(selected, row_mask=None)[1] == {"countsRowBlock"}
        np.testing.assert_array_equal(selected.compute(), dense[:, [21, 1, 7]])

    def test_a_stream_stopped_by_an_error_that_is_kept_leaves_no_limit(
        self, counts_pair
    ):
        import gc
        import time
        import weakref

        from cytearc.storage import async_execution
        from cytearc.storage.budget import ResourceBudget
        from cytearc.utils import compute

        counts, counts_t, _ = counts_pair
        # The budget plans two reads at a time, below Zarr's default of 10,
        # each beside the allowance of a read of one chunk.
        matrix = ChunkedArray(
            counts, nthreads=2, resources=ResourceBudget(10_000 + 2 * 135_168, 2)
        ).with_transposed(counts_t)
        selected = matrix[:, [21, 1, 7]]
        before = zarr.config.get("async.concurrency")

        def refuse_the_first_block() -> tuple[weakref.ref, list[BaseException]]:
            blocks = selected._stream_blocks(
                nthreads=2,
                msg=None,
                prefetch=None,
                row_mask=None,
                allow_transposed=True,
            )
            kept: list[BaseException] = []
            try:
                for block in blocks:
                    raise ValueError(f"refused a block of {len(block)} rows")
            except ValueError as error:
                # As a notebook keeps the last error, whose traceback holds the
                # frame that holds the stream.
                kept.append(error)
            return weakref.ref(blocks), kept

        enabled = gc.isenabled()
        gc.disable()
        try:
            stream, kept = refuse_the_first_block()
            assert stream() is not None
            # The reads that were in flight end, and then nothing holds a limit.
            deadline = time.monotonic() + 10
            while async_execution._ACTIVE_IO_LIMITS and time.monotonic() < deadline:
                time.sleep(0.01)
            assert async_execution._ACTIVE_IO_LIMITS == {}
            assert zarr.config.get("async.concurrency") == before
            assert compute._active_thread_limits == {}
        finally:
            if enabled:
                gc.enable()
            del kept
            gc.collect()
        # Dropping the error closes the stream, and with it its threads.
        assert stream() is None

    def test_derived_matrices_keep_the_transpose(self, counts_pair):
        counts, counts_t, _ = counts_pair
        matrix = ChunkedArray(counts).with_transposed(counts_t)
        derived = (matrix[:, [1, 2]] * 2)[[0, 4], :]._with_block_size(1)
        assert derived._transposed is counts_t

    def test_a_copy_with_other_resources_plans_within_them(self, counts_pair):
        from cytearc.storage.budget import ResourceBudget
        from cytearc.storage.io_policy import StorageIoPolicy
        from cytearc.utils.memory_budget import MemoryBudgetError

        counts, counts_t, dense = counts_pair
        matrix = ChunkedArray(
            counts, resources=ResourceBudget(1_000, 1)
        ).with_transposed(counts_t)
        matrix._io = StorageIoPolicy(readWorkers=1)
        with pytest.raises(MemoryBudgetError):
            next(matrix.stream_blocks())
        larger = ResourceBudget(2**30, 2)
        copy = matrix._with_resources(larger)
        np.testing.assert_array_equal(np.concatenate(list(copy.stream_blocks())), dense)
        # The copy keeps the storage context and blocks of the matrix.
        assert copy._resources == larger and copy._nthreads == 2
        assert copy._io is matrix._io and copy._transposed is counts_t
        assert copy.chunksize == matrix.chunksize

    def test_chunk_columns_give_the_columns_of_one_stored_chunk(self, counts_pair):
        counts, _counts_t, dense = counts_pair
        matrix = ChunkedArray(counts)
        assert matrix.chunk_columns() == 50
        # A run of whole chunk columns decodes one chunk of each band, so its
        # stream holds less than a stream of every column, and reads them.
        run = matrix[:, 50:100]
        assert run.stream_bytes() < matrix.stream_bytes()
        np.testing.assert_array_equal(run.compute(), dense[:, 50:100])
        # A selection of columns, a matrix in memory and one narrower than a
        # chunk give all of their columns.
        assert run.chunk_columns() == 50
        assert matrix[:, 20:140].chunk_columns() == 120
        assert matrix[:, [3, 1, 7]].chunk_columns() == 3
        assert ChunkedArray.from_numpy(dense).chunk_columns() == 401
        narrow = zarr.array(dense[:, :3], chunks=(4, 10))
        assert ChunkedArray(narrow).chunk_columns() == 3

    @pytest.mark.parametrize("missing", ["counts", "counts_t"])
    def test_unavailable_geometry_keeps_row_reads(
        self, counts_pair, monkeypatch, missing
    ):
        from cytearc.storage import feature_major_rows
        from cytearc.storage.budget import ResourceBudget

        counts, counts_t, dense = counts_pair
        matrix = ChunkedArray(
            counts, resources=ResourceBudget(2**30, 2)
        ).with_transposed(counts_t)
        selected = matrix[:, [21, 1, 7]] * 2.5
        unavailable = counts if missing == "counts" else counts_t
        geometry = feature_major_rows.array_geometry

        def read_geometry(array):
            return None if array is unavailable else geometry(array)

        monkeypatch.setattr(feature_major_rows, "array_geometry", read_geometry)
        blocks, kinds = self.stream(selected, row_mask=None, allow_transposed=True)
        assert kinds == {"countsRowBlock"}
        np.testing.assert_array_equal(
            np.concatenate(blocks), dense[:, [21, 1, 7]] * 2.5
        )

    def test_the_transpose_must_match_the_backing(self, counts_pair):
        counts, counts_t, dense = counts_pair
        with pytest.raises(ValueError, match="swap the shape"):
            ChunkedArray(counts).with_transposed(counts)
        root = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w")
        wider = root.create_array("t", shape=counts_t.shape, dtype=np.uint32)
        with pytest.raises(ValueError, match="share its dtype"):
            ChunkedArray(counts).with_transposed(wider)
        with pytest.raises(ValueError, match="Zarr backing"):
            ChunkedArray.from_numpy(dense).with_transposed(counts_t)
