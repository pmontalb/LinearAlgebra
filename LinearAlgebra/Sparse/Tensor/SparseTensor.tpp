#pragma once

#include <algorithm>
#include <cassert>
#include <numeric>
#include <utility>
#include <vector>

namespace la
{
	template<typename T, MemoryDomain DomainT>
	void SparseTensor<T, DomainT>::AllocateHandleIfSupported() noexcept
	{
		if (_nnz > 0 && _thirdPartyHandle == 0x0)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::mkl::AllocateCsrHandle(_thirdPartyHandle, _values, _innerIndices, _outerPointers, _nRows, _nCols);
			else
				LA_CUDA_CHECK(la::routines::cuda::AllocateCsrHandle(_thirdPartyHandle, _values, _innerIndices, _outerPointers, _nRows, _nCols, _nnz / _nCubes));
		}
	}

	template<typename T, MemoryDomain DomainT>
	void SparseTensor<T, DomainT>::FreeHandleIfAllocated() noexcept
	{
		if (_thirdPartyHandle != 0x0)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::mkl::FreeCsrHandle(_thirdPartyHandle);
			else
				LA_CUDA_CHECK(la::routines::cuda::FreeCsrHandle<T>(_thirdPartyHandle));
		}
	}

	template<typename T, MemoryDomain DomainT>
	void SparseTensor<T, DomainT>::Release() noexcept
	{
		FreeHandleIfAllocated();

		if (_values != nullptr)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::Free(_values);
			else
				la::routines::cuda::Free(_values);
		}
		if (_innerIndices != nullptr)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::Free(_innerIndices);
			else
				la::routines::cuda::Free(_innerIndices);
		}
		if (_outerPointers != nullptr)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::Free(_outerPointers);
			else
				la::routines::cuda::Free(_outerPointers);
		}
		_nnz = 0;
		_nRows = 0;
		_nCols = 0;
		_nCubes = 0;
	}

	template<typename T, MemoryDomain DomainT>
	void SparseTensor<T, DomainT>::AllocateAndCopyFrom(const SparseTensorView<const T, DomainT>& rhs) noexcept
	{
		_nRows = rhs.Rows();
		_nCols = rhs.Cols();
		_nCubes = rhs.Matrices();
		_nnz = rhs.NonZeroes();

		if (_nCubes == 0 || _nRows == 0)
			return;

		if constexpr (OnHost<DomainT>())
		{
			la::routines::host::Alloc(_outerPointers, (_nRows + 1) * _nCubes);
			la::host::kernel::Copy(_outerPointers, rhs.OuterPointersData(), (_nRows + 1) * _nCubes);
		}
		else
		{
			la::routines::cuda::Alloc(_outerPointers, (_nRows + 1) * _nCubes);
			LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, rhs.OuterPointersData(), (_nRows + 1) * _nCubes));
		}

		if (_nnz > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_innerIndices, _nnz);
				la::host::kernel::Copy(_innerIndices, rhs.InnerIndicesData(), _nnz);
				la::routines::host::Alloc(_values, _nnz);
				la::host::kernel::Copy(_values, rhs.ValuesData(), _nnz);
			}
			else
			{
				la::routines::cuda::Alloc(_innerIndices, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_innerIndices, rhs.InnerIndicesData(), _nnz));
				la::routines::cuda::Alloc(_values, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, rhs.ValuesData(), _nnz));
			}

			AllocateHandleIfSupported();
		}
	}

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>::SparseTensor(const std::vector<std::vector<SparseKeyValueTriple>>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept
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

		if constexpr (OnHost<DomainT>())
		{
			la::routines::host::Alloc(_outerPointers, (nRows + 1) * _nCubes);
			la::host::kernel::Copy(_outerPointers, nNonZeroRows.data(), (nRows + 1) * _nCubes);
		}
		else
		{
			la::routines::cuda::Alloc(_outerPointers, (nRows + 1) * _nCubes);
			LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, nNonZeroRows.data(), (nRows + 1) * _nCubes));
		}

		if (_nnz > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_innerIndices, _nnz);
				la::host::kernel::Copy(_innerIndices, nonZeroColumnIndices.data(), _nnz);
				la::routines::host::Alloc(_values, _nnz);
				la::host::kernel::Copy(_values, values.data(), _nnz);
			}
			else
			{
				la::routines::cuda::Alloc(_innerIndices, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_innerIndices, nonZeroColumnIndices.data(), _nnz));
				la::routines::cuda::Alloc(_values, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, values.data(), _nnz));
			}

			AllocateHandleIfSupported();
		}
	}

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>::SparseTensor(const SparseTensorView<const T, DomainT>& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs);
	}

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>::SparseTensor(const SparseTensor& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs.View());
	}

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>::SparseTensor(SparseTensor&& rhs) noexcept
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

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>& SparseTensor<T, DomainT>::operator=(SparseTensor&& rhs) noexcept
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

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>& SparseTensor<T, DomainT>::operator=(const SparseTensor& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Release();
		AllocateAndCopyFrom(rhs.View());
		return *this;
	}

	template<typename T, MemoryDomain DomainT>
	SparseTensor<T, DomainT>::~SparseTensor() noexcept
	{
		Release();
	}

	template<typename T, MemoryDomain DomainT>
	void SparseTensor<T, DomainT>::FromBinaryFile(const std::filesystem::path& file) noexcept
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
		if constexpr (OnHost<DomainT>())
		{
			la::routines::host::Alloc(_outerPointers, indptr.size());
			la::host::kernel::Copy(_outerPointers, indptr.data(), indptr.size());
		}
		else
		{
			la::routines::cuda::Alloc(_outerPointers, indptr.size());
			LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, indptr.data(), indptr.size()));
		}

		if (_nnz > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_innerIndices, _nnz);
				la::host::kernel::Copy(_innerIndices, indices.data(), _nnz);
				la::routines::host::Alloc(_values, _nnz);
				la::host::kernel::Copy(_values, values.data(), _nnz);
			}
			else
			{
				la::routines::cuda::Alloc(_innerIndices, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_innerIndices, indices.data(), _nnz));
				la::routines::cuda::Alloc(_values, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, values.data(), _nnz));
			}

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
