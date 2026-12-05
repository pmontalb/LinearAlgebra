#pragma once

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

namespace la
{
	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	void SparseMatrix<T, DomainT, FormatT>::AllocateHandleIfSupported() noexcept
	{
		if constexpr (FormatT == SparseFormat::CSR)
		{
			if (_nnz > 0 && _thirdPartyHandle == 0x0)
			{
				if constexpr (OnHost<DomainT>())
					la::routines::host::mkl::AllocateCsrHandle(_thirdPartyHandle, _values, _innerIndices, _outerPointers, _nRows, _nCols);
				else
					LA_CUDA_CHECK(la::routines::cuda::AllocateCsrHandle(_thirdPartyHandle, _values, _innerIndices, _outerPointers, _nRows, _nCols, _nnz));
			}
		}
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	void SparseMatrix<T, DomainT, FormatT>::FreeHandleIfAllocated() noexcept
	{
		if constexpr (FormatT == SparseFormat::CSR)
		{
			if (_thirdPartyHandle != 0x0)
			{
				if constexpr (OnHost<DomainT>())
					la::routines::host::mkl::FreeCsrHandle(_thirdPartyHandle);
				else
					LA_CUDA_CHECK(la::routines::cuda::FreeCsrHandle<T>(_thirdPartyHandle));
			}
		}
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	void SparseMatrix<T, DomainT, FormatT>::Release() noexcept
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
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	void SparseMatrix<T, DomainT, FormatT>::AllocateAndCopyFrom(const SparseMatrixView<const T, DomainT, FormatT>& rhs) noexcept
	{
		_nRows = rhs.Rows();
		_nCols = rhs.Cols();
		_nnz = rhs.NonZeroes();

		const std::size_t outerSize = FormatT == SparseFormat::CSR ? _nRows : _nCols;
		if (outerSize > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_outerPointers, outerSize + 1);
				la::host::kernel::Copy(_outerPointers, rhs.OuterPointersData(), outerSize + 1);
			}
			else
			{
				la::routines::cuda::Alloc(_outerPointers, outerSize + 1);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, rhs.OuterPointersData(), outerSize + 1));
			}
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

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>::SparseMatrix(const std::vector<SparseKeyValueTriple>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept
	{
		_nRows = nRows;
		_nCols = nCols;

		const std::size_t outerSize = FormatT == SparseFormat::CSR ? nRows : nCols;
		if (outerSize == 0)
			return;

		std::vector<SparseKeyValueTriple> sorted = keyValueTriples;
		if constexpr (FormatT == SparseFormat::CSR)
		{
			std::sort(sorted.begin(), sorted.end(),
					  [](const SparseKeyValueTriple& a, const SparseKeyValueTriple& b) noexcept
					  {
						  if (a.rowIndex != b.rowIndex)
							  return a.rowIndex < b.rowIndex;
						  return a.colIndex < b.colIndex;
					  });
		}
		else
		{
			std::sort(sorted.begin(), sorted.end(),
					  [](const SparseKeyValueTriple& a, const SparseKeyValueTriple& b) noexcept
					  {
						  if (a.colIndex != b.colIndex)
							  return a.colIndex < b.colIndex;
						  return a.rowIndex < b.rowIndex;
					  });
		}

		std::vector<T> values;
		std::vector<int> innerIndices;
		std::vector<int> outerPointers(outerSize + 1, 0);
		values.reserve(sorted.size());
		innerIndices.reserve(sorted.size());

		for (const auto& t : sorted)
		{
			LA_ASSUME(t.rowIndex < nRows);
			LA_ASSUME(t.colIndex < nCols);
			const std::size_t outer = FormatT == SparseFormat::CSR ? t.rowIndex : t.colIndex;
			const std::size_t inner = FormatT == SparseFormat::CSR ? t.colIndex : t.rowIndex;

			if (!innerIndices.empty() && static_cast<std::size_t>(outerPointers[outer + 1]) > 0 && static_cast<std::size_t>(innerIndices.back()) == inner)
			{
				values.back() += t.value;
			}
			else
			{
				values.push_back(t.value);
				innerIndices.push_back(static_cast<int>(inner));
				++outerPointers[outer + 1];
			}
		}

		for (std::size_t i = 0; i < outerSize; ++i)
			outerPointers[i + 1] += outerPointers[i];
		LA_ASSUME(static_cast<std::size_t>(outerPointers.back()) == values.size());

		_nnz = values.size();

		if constexpr (OnHost<DomainT>())
		{
			la::routines::host::Alloc(_outerPointers, outerSize + 1);
			la::host::kernel::Copy(_outerPointers, outerPointers.data(), outerSize + 1);
		}
		else
		{
			la::routines::cuda::Alloc(_outerPointers, outerSize + 1);
			LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, outerPointers.data(), outerSize + 1));
		}

		if (_nnz > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_innerIndices, _nnz);
				la::host::kernel::Copy(_innerIndices, innerIndices.data(), _nnz);
				la::routines::host::Alloc(_values, _nnz);
				la::host::kernel::Copy(_values, values.data(), _nnz);
			}
			else
			{
				la::routines::cuda::Alloc(_innerIndices, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_innerIndices, innerIndices.data(), _nnz));
				la::routines::cuda::Alloc(_values, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, values.data(), _nnz));
			}

			AllocateHandleIfSupported();
		}
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>::SparseMatrix(const std::vector<T>& values, const std::vector<int>& innerIndices, const std::vector<int>& outerPointers, const std::size_t nRows,
													  const std::size_t nCols) noexcept
	{
		LA_ASSUME(values.size() == innerIndices.size());
		const std::size_t outerSize = FormatT == SparseFormat::CSR ? nRows : nCols;
		LA_ASSUME(outerSize == 0 ? outerPointers.empty() || outerPointers.size() == 1 : outerPointers.size() == outerSize + 1);

		_nRows = nRows;
		_nCols = nCols;
		_nnz = values.size();

		if (outerSize > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_outerPointers, outerSize + 1);
				la::host::kernel::Copy(_outerPointers, outerPointers.data(), outerSize + 1);
			}
			else
			{
				la::routines::cuda::Alloc(_outerPointers, outerSize + 1);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, outerPointers.data(), outerSize + 1));
			}
		}

		if (_nnz > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::routines::host::Alloc(_innerIndices, _nnz);
				la::host::kernel::Copy(_innerIndices, innerIndices.data(), _nnz);
				la::routines::host::Alloc(_values, _nnz);
				la::host::kernel::Copy(_values, values.data(), _nnz);
			}
			else
			{
				la::routines::cuda::Alloc(_innerIndices, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_innerIndices, innerIndices.data(), _nnz));
				la::routines::cuda::Alloc(_values, _nnz);
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, values.data(), _nnz));
			}

			AllocateHandleIfSupported();
		}
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>::SparseMatrix(const SparseMatrixView<const T, DomainT, FormatT>& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs);
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>::SparseMatrix(const SparseMatrix& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs.View());
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>::SparseMatrix(SparseMatrix&& rhs) noexcept
		: _nRows(rhs._nRows),
		  _nCols(rhs._nCols),
		  _nnz(rhs._nnz),
		  _values(rhs._values),
		  _innerIndices(rhs._innerIndices),
		  _outerPointers(rhs._outerPointers),
		  _thirdPartyHandle(rhs._thirdPartyHandle)
	{
		rhs._nRows = 0;
		rhs._nCols = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._innerIndices = nullptr;
		rhs._outerPointers = nullptr;
		rhs._thirdPartyHandle = 0x0;
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>& SparseMatrix<T, DomainT, FormatT>::operator=(const SparseMatrix& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		const std::size_t outerSize = FormatT == SparseFormat::CSR ? _nRows : _nCols;
		const std::size_t rhsOuterSize = FormatT == SparseFormat::CSR ? rhs.Rows() : rhs.Cols();
		if (_values == nullptr || _nnz != rhs.NonZeroes() || outerSize != rhsOuterSize)
		{
			Release();
			AllocateAndCopyFrom(rhs.View());
			return *this;
		}

		_nRows = rhs.Rows();
		_nCols = rhs.Cols();

		if (_nnz > 0)
		{
			if constexpr (OnHost<DomainT>())
			{
				la::host::kernel::Copy(_values, rhs._values, _nnz);
				la::host::kernel::Copy(_innerIndices, rhs._innerIndices, _nnz);
			}
			else
			{
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, rhs._values, _nnz));
				LA_CUDA_CHECK(la::routines::cuda::Copy(_innerIndices, rhs._innerIndices, _nnz));
			}
		}
		if (outerSize > 0)
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Copy(_outerPointers, rhs._outerPointers, outerSize + 1);
			else
				LA_CUDA_CHECK(la::routines::cuda::Copy(_outerPointers, rhs._outerPointers, outerSize + 1));
		}

		return *this;
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>& SparseMatrix<T, DomainT, FormatT>::operator=(SparseMatrix&& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Release();
		_nRows = rhs._nRows;
		_nCols = rhs._nCols;
		_nnz = rhs._nnz;
		_values = rhs._values;
		_innerIndices = rhs._innerIndices;
		_outerPointers = rhs._outerPointers;
		_thirdPartyHandle = rhs._thirdPartyHandle;
		rhs._nRows = 0;
		rhs._nCols = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._innerIndices = nullptr;
		rhs._outerPointers = nullptr;
		rhs._thirdPartyHandle = 0x0;
		return *this;
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>::~SparseMatrix() noexcept
	{
		Release();
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	void SparseMatrix<T, DomainT, FormatT>::FromBinaryFile(const std::filesystem::path& file) noexcept
	{
		const auto shape = npypp::LoadCompressedFull<std::size_t>(file.string(), "shape").data;
		LA_ASSUME(shape.size() == 2);
		const auto indptr = npypp::LoadCompressedFull<int>(file.string(), "indptr").data;
		const auto indices = npypp::LoadCompressedFull<int>(file.string(), "indices").data;
		const auto values = npypp::LoadCompressedFull<T>(file.string(), "data").data;
		*this = SparseMatrix<T, DomainT, FormatT>(values, indices, indptr, shape[0], shape[1]);
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT>& SparseMatrix<T, DomainT, FormatT>::MakeIdentity() noexcept
	{
		LA_ASSUME(this->Rows() == this->Cols());

		std::vector<SparseKeyValueTriple> triples(this->Rows());
		for (std::size_t i = 0; i < triples.size(); ++i)
		{
			triples[i].rowIndex = i;
			triples[i].colIndex = i;
			triples[i].value = T(1);
		}
		*this = SparseMatrix<T, DomainT, FormatT>(triples, this->Rows(), this->Cols());
		return *this;
	}

	template<typename OStream, SparseMatrixExpression MatT>
	OStream& operator<<(OStream& os, const MatT& m)
	{
		const auto dense = m.Get();
		for (std::size_t i = 0; i < m.Rows(); ++i)
		{
			for (std::size_t j = 0; j < m.Cols(); ++j)
				os << dense[j * m.Rows() + i] << ",";
			os << '\n';
		}
		return os;
	}

	template<typename T, MemoryDomain DomainT, SparseFormat FormatT>
	SparseMatrix<T, DomainT, FormatT> SparseEye(const std::size_t nRows) noexcept
	{
		std::vector<typename SparseMatrix<T, DomainT, FormatT>::SparseKeyValueTriple> triples(nRows);
		for (std::size_t i = 0; i < nRows; ++i)
		{
			triples[i].rowIndex = i;
			triples[i].colIndex = i;
			triples[i].value = T(1);
		}
		return SparseMatrix<T, DomainT, FormatT>(triples, nRows, nRows);
	}

	template<SparseMatrixExpression MatT>
	Vector<typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::DomainValue> operator*(
		const MatT& lhs,
		const std::type_identity_t<VectorView<const typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::DomainValue>>& rhs) noexcept
	{
		return lhs.Dot(rhs);
	}

	template<SparseMatrixExpression MatT>
	Matrix<typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::DomainValue> operator*(
		const MatT& lhs,
		const std::type_identity_t<MatrixView<const typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<MatT>::DomainValue>>& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}

	template<SparseMatrixExpression LhsMatT, SparseMatrixExpression RhsMatT>
		requires (std::same_as<typename std::remove_cvref_t<LhsMatT>::ScalarType, typename std::remove_cvref_t<RhsMatT>::ScalarType> &&
				  std::remove_cvref_t<LhsMatT>::DomainValue == std::remove_cvref_t<RhsMatT>::DomainValue && OnHost<std::remove_cvref_t<LhsMatT>::DomainValue>())
	SparseMatrix<typename std::remove_cvref_t<LhsMatT>::ScalarType, std::remove_cvref_t<LhsMatT>::DomainValue, SparseFormat::CSR> operator*(const LhsMatT& lhs,
																																			  const RhsMatT& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}

	template<SparseMatrixExpression LhsMatT, SparseMatrixExpression RhsMatT>
	SparseMatrix<typename std::remove_cvref_t<LhsMatT>::ScalarType, std::remove_cvref_t<LhsMatT>::DomainValue, std::remove_cvref_t<LhsMatT>::Format> operator+(
		const LhsMatT& lhs, const RhsMatT& rhs) noexcept
	{
		return lhs.Add(rhs);
	}
}	 // namespace la
