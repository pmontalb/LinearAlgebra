#pragma once

#include <algorithm>
#include <cassert>
#include <numeric>
#include <utility>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT>
	void SparseTensor<T, ProviderT>::AllocateHandleIfSupported() noexcept
	{
		if (_nnz > 0 && _thirdPartyHandle == 0x0)
			la::routines::AllocateCsrHandle<ProviderT>(_thirdPartyHandle, _values, _innerIndices, _outerPointers, _nRows, _nCols, _nnz / _nCubes);
	}

	template<typename T, Provider ProviderT>
	void SparseTensor<T, ProviderT>::FreeHandleIfAllocated() noexcept
	{
		if (_thirdPartyHandle != 0x0)
			la::routines::FreeCsrHandle<ProviderT, T>(_thirdPartyHandle);
	}

	template<typename T, Provider ProviderT>
	void SparseTensor<T, ProviderT>::Release() noexcept
	{
		FreeHandleIfAllocated();

		if (_values != nullptr)
			la::routines::Free<ProviderT>(_values);
		if (_innerIndices != nullptr)
			la::routines::Free<ProviderT>(_innerIndices);
		if (_outerPointers != nullptr)
			la::routines::Free<ProviderT>(_outerPointers);
		_nnz = 0;
		_nRows = 0;
		_nCols = 0;
		_nCubes = 0;
	}

	template<typename T, Provider ProviderT>
	void SparseTensor<T, ProviderT>::AllocateAndCopyFrom(const SparseTensorView<const T, ProviderT>& rhs) noexcept
	{
		_nRows = rhs.Rows();
		_nCols = rhs.Cols();
		_nCubes = rhs.Matrices();
		_nnz = rhs.NonZeroes();

		if (_nCubes == 0 || _nRows == 0)
			return;

		la::routines::Alloc<ProviderT>(_outerPointers, (_nRows + 1) * _nCubes);
		la::routines::Copy<ProviderT>(_outerPointers, rhs.OuterPointersData(), (_nRows + 1) * _nCubes);

		if (_nnz > 0)
		{
			la::routines::Alloc<ProviderT>(_innerIndices, _nnz);
			la::routines::Copy<ProviderT>(_innerIndices, rhs.InnerIndicesData(), _nnz);

			la::routines::Alloc<ProviderT>(_values, _nnz);
			la::routines::Copy<ProviderT>(_values, rhs.ValuesData(), _nnz);

			AllocateHandleIfSupported();
		}
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>::SparseTensor(const std::vector<std::vector<SparseKeyValueTriple>>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept
	{
		LA_ASSUME(nRows > 0);
		LA_ASSUME(nCols > 0);
		LA_ASSUME(!keyValueTriples.empty());

		_nRows = nRows;
		_nCols = nCols;
		_nCubes = keyValueTriples.size();

		const auto nNonZeros = std::accumulate(keyValueTriples.begin(), keyValueTriples.end(), std::size_t { 0 }, [](const auto x, const auto& kvt) { return x + kvt.size(); });
		_nnz = nNonZeros;

		std::vector<T> values;
		values.reserve(nNonZeros);

		std::vector<int> nonZeroColumnIndices;
		nonZeroColumnIndices.reserve(nNonZeros);

		std::vector<int> nNonZeroRows((nRows + 1) * keyValueTriples.size(), 0);

		for (std::size_t k = 0; k < keyValueTriples.size(); ++k)
		{
			std::vector<SparseKeyValueTriple> sorted = keyValueTriples[k];
			std::sort(sorted.begin(), sorted.end());

			const std::size_t rowOffset = k * (nRows + 1);
			for (const auto& entry : sorted)
			{
				LA_ASSUME(entry.rowIndex < nRows);
				LA_ASSUME(entry.colIndex < nCols);
				values.push_back(entry.value);
				nonZeroColumnIndices.push_back(static_cast<int>(entry.colIndex));
				++nNonZeroRows[rowOffset + entry.rowIndex + 1];
			}
			for (std::size_t r = 0; r < nRows; ++r)
				nNonZeroRows[rowOffset + r + 1] += nNonZeroRows[rowOffset + r];

			LA_ASSUME(static_cast<std::size_t>(nNonZeroRows[rowOffset + nRows]) == sorted.size());
			// Batched CSR currently requires equal nnz per slice
			LA_ASSUME(sorted.size() == keyValueTriples[0].size());
		}

		la::routines::Alloc<ProviderT>(_outerPointers, (nRows + 1) * _nCubes);
		la::routines::Copy<ProviderT>(_outerPointers, nNonZeroRows.data(), (nRows + 1) * _nCubes);

		if (_nnz > 0)
		{
			la::routines::Alloc<ProviderT>(_innerIndices, _nnz);
			la::routines::Copy<ProviderT>(_innerIndices, nonZeroColumnIndices.data(), _nnz);

			la::routines::Alloc<ProviderT>(_values, _nnz);
			la::routines::Copy<ProviderT>(_values, values.data(), _nnz);

			AllocateHandleIfSupported();
		}
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>::SparseTensor(const SparseTensorView<const T, ProviderT>& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs);
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>::SparseTensor(const SparseTensor& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs.View());
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>::SparseTensor(SparseTensor&& rhs) noexcept
		: _nRows(rhs._nRows),
		  _nCols(rhs._nCols),
		  _nCubes(rhs._nCubes),
		  _nnz(rhs._nnz),
		  _values(rhs._values),
		  _innerIndices(rhs._innerIndices),
		  _outerPointers(rhs._outerPointers),
		  _thirdPartyHandle(rhs._thirdPartyHandle)
	{
		rhs._nRows = 0;
		rhs._nCols = 0;
		rhs._nCubes = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._innerIndices = nullptr;
		rhs._outerPointers = nullptr;
		rhs._thirdPartyHandle = 0x0;
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>& SparseTensor<T, ProviderT>::operator=(SparseTensor&& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Release();
		_nRows = rhs._nRows;
		_nCols = rhs._nCols;
		_nCubes = rhs._nCubes;
		_nnz = rhs._nnz;
		_values = rhs._values;
		_innerIndices = rhs._innerIndices;
		_outerPointers = rhs._outerPointers;
		_thirdPartyHandle = rhs._thirdPartyHandle;
		rhs._nRows = 0;
		rhs._nCols = 0;
		rhs._nCubes = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._innerIndices = nullptr;
		rhs._outerPointers = nullptr;
		rhs._thirdPartyHandle = 0x0;
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>& SparseTensor<T, ProviderT>::operator=(const SparseTensor& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Release();
		AllocateAndCopyFrom(rhs.View());
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseTensor<T, ProviderT>::~SparseTensor() noexcept
	{
		Release();
	}

	template<typename T, Provider ProviderT>
	void SparseTensor<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file) noexcept
	{
		const auto shape = npypp::LoadCompressedFull<std::size_t>(file.string(), "shape").data;
		LA_ASSUME(shape.size() == 3);
		const auto indptr = npypp::LoadCompressedFull<int>(file.string(), "indptr").data;
		const auto indices = npypp::LoadCompressedFull<int>(file.string(), "indices").data;
		const auto values = npypp::LoadCompressedFull<T>(file.string(), "data").data;
		LA_ASSUME(indices.size() == values.size());

		Release();
		_nRows = shape[0];
		_nCols = shape[1];
		_nCubes = shape[2];
		_nnz = values.size();

		if (_nRows == 0 || _nCubes == 0)
			return;

		LA_ASSUME(indptr.size() == (_nRows + 1) * _nCubes);
		la::routines::Alloc<ProviderT>(_outerPointers, indptr.size());
		la::routines::Copy<ProviderT>(_outerPointers, indptr.data(), indptr.size());

		if (_nnz > 0)
		{
			la::routines::Alloc<ProviderT>(_innerIndices, _nnz);
			la::routines::Copy<ProviderT>(_innerIndices, indices.data(), _nnz);

			la::routines::Alloc<ProviderT>(_values, _nnz);
			la::routines::Copy<ProviderT>(_values, values.data(), _nnz);

			AllocateHandleIfSupported();
		}
	}

	template<typename OStream, SparseTensorExpression TensorT>
	OStream& operator<<(OStream& os, const TensorT& c)
	{
		for (std::size_t k = 0; k < c.Matrices(); ++k)
			os << c.GetMatrix(k) << "\n";
		return os;
	}
}	 // namespace la
