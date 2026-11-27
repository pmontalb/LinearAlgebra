#pragma once

#include "SparseMatrixBase.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace la
{
	// Non-owning view over CSR or CSC sparse matrix buffers. Never owns a 3rd-party handle.
	// Use T = const U for read-only views.
	template<typename T, Provider ProviderT, SparseFormat FormatT>
	class SparseMatrixView: public SparseMatrixBase<SparseMatrixView<T, ProviderT, FormatT>, T, ProviderT, FormatT>
	{
	public:
		using SparseMatrixBaseType = SparseMatrixBase<SparseMatrixView<T, ProviderT, FormatT>, T, ProviderT, FormatT>;
		using ScalarType = typename SparseMatrixBaseType::ScalarType;
		static constexpr MathDomain Domain = SparseMatrixBaseType::Domain;
		static constexpr SparseFormat Format = FormatT;
		static constexpr bool IsView = true;
		static constexpr bool IsMutable = SparseMatrixBaseType::IsMutable;

		constexpr SparseMatrixView() noexcept = default;

		constexpr SparseMatrixView(T* const valuesPtr, const int* const innerIndicesPtr, const int* const outerPointersPtr, const std::size_t nRows, const std::size_t nCols,
								   const std::size_t nnz) noexcept
			: _nRows(nRows), _nCols(nCols), _nnz(nnz), _values(valuesPtr), _innerIndices(innerIndicesPtr), _outerPointers(outerPointersPtr)
		{
		}

		constexpr SparseMatrixView(SparseMatrix<ScalarType, ProviderT, FormatT>& mat) noexcept
			: _nRows(mat.Rows()), _nCols(mat.Cols()), _nnz(mat.NonZeroes()), _values(mat.ValuesData()), _innerIndices(mat.InnerIndicesData()),
			  _outerPointers(mat.OuterPointersData())
		{
		}

		constexpr SparseMatrixView(const SparseMatrix<ScalarType, ProviderT, FormatT>& mat) noexcept
			requires (!IsMutable)
			: _nRows(mat.Rows()), _nCols(mat.Cols()), _nnz(mat.NonZeroes()), _values(mat.ValuesData()), _innerIndices(mat.InnerIndicesData()),
			  _outerPointers(mat.OuterPointersData())
		{
		}

		template<typename OtherT>
			requires (!IsMutable && std::is_same_v<OtherT, ScalarType>)
		constexpr SparseMatrixView(const SparseMatrixView<OtherT, ProviderT, FormatT>& other) noexcept
			: _nRows(other.Rows()), _nCols(other.Cols()), _nnz(other.NonZeroes()), _values(other.ValuesData()), _innerIndices(other.InnerIndicesData()),
			  _outerPointers(other.OuterPointersData())
		{
		}

		SparseMatrixView(const SparseMatrixView&) noexcept = default;
		SparseMatrixView(SparseMatrixView&&) noexcept = default;
		SparseMatrixView& operator=(const SparseMatrixView&) noexcept = default;
		SparseMatrixView& operator=(SparseMatrixView&&) noexcept = default;
		~SparseMatrixView() noexcept = default;

	private:
		friend SparseMatrixBaseType;

		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows; }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols; }
		[[nodiscard]] constexpr std::size_t NonZeroesImpl() const noexcept { return _nnz; }
		[[nodiscard]] constexpr const ScalarType* ValuesDataImpl() const noexcept { return _values; }
		[[nodiscard]] constexpr ScalarType* ValuesDataImpl() noexcept
			requires IsMutable
		{
			return _values;
		}
		[[nodiscard]] constexpr const int* InnerIndicesDataImpl() const noexcept { return _innerIndices; }
		[[nodiscard]] constexpr const int* OuterPointersDataImpl() const noexcept { return _outerPointers; }
		[[nodiscard]] constexpr std::uintptr_t ThirdPartyHandleImpl() const noexcept { return 0x0; }

		std::size_t _nRows = 0;
		std::size_t _nCols = 0;
		std::size_t _nnz = 0;
		T* _values = nullptr;
		const int* _innerIndices = nullptr;
		const int* _outerPointers = nullptr;
	};
}	 // namespace la
