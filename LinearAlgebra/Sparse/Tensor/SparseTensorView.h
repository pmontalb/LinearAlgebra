#pragma once

#include "SparseTensorBase.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseTensorView: public SparseTensorBase<SparseTensorView<T, ProviderT>, T, ProviderT>
	{
	public:
		using SparseTensorBaseType = SparseTensorBase<SparseTensorView<T, ProviderT>, T, ProviderT>;
		using ScalarType = typename SparseTensorBaseType::ScalarType;
		static constexpr MathDomain Domain = SparseTensorBaseType::Domain;
		static constexpr bool IsMutable = SparseTensorBaseType::IsMutable;
		static constexpr bool IsView = true;

		constexpr SparseTensorView() noexcept = default;
		constexpr SparseTensorView(const SparseTensorView&) noexcept = default;
		constexpr SparseTensorView(SparseTensorView&&) noexcept = default;
		constexpr SparseTensorView& operator=(const SparseTensorView&) noexcept = default;
		constexpr SparseTensorView& operator=(SparseTensorView&&) noexcept = default;
		constexpr ~SparseTensorView() noexcept = default;

		constexpr SparseTensorView(T* const valuesPtr, const int* const innerIndicesPtr, const int* const outerPointersPtr, const std::size_t nRows, const std::size_t nCols,
								   const std::size_t nCubes, const std::size_t nnz) noexcept
			: _nRows(nRows), _nCols(nCols), _nCubes(nCubes), _nnz(nnz), _values(valuesPtr), _innerIndices(innerIndicesPtr), _outerPointers(outerPointersPtr)
		{
		}

		// Implicit conversion from mutable view to const view
		template<typename OtherT>
			requires (std::is_const_v<T> && !std::is_const_v<OtherT> && std::is_same_v<std::remove_const_t<T>, OtherT>)
		constexpr SparseTensorView(const SparseTensorView<OtherT, ProviderT>& other) noexcept
			: _nRows(other.Rows()),
			  _nCols(other.Cols()),
			  _nCubes(other.Slices()),
			  _nnz(other.NonZeroes()),
			  _values(other.ValuesData()),
			  _innerIndices(other.InnerIndicesData()),
			  _outerPointers(other.OuterPointersData())
		{
		}

		// Implicit conversion from owning SparseTensor
		constexpr SparseTensorView(SparseTensor<ScalarType, ProviderT>& tensor) noexcept
			requires IsMutable
			: _nRows(tensor.Rows()),
			  _nCols(tensor.Cols()),
			  _nCubes(tensor.Slices()),
			  _nnz(tensor.NonZeroes()),
			  _values(tensor.ValuesData()),
			  _innerIndices(tensor.InnerIndicesData()),
			  _outerPointers(tensor.OuterPointersData())
		{
		}
		constexpr SparseTensorView(const SparseTensor<ScalarType, ProviderT>& tensor) noexcept
			requires (!IsMutable)
			: _nRows(tensor.Rows()),
			  _nCols(tensor.Cols()),
			  _nCubes(tensor.Slices()),
			  _nnz(tensor.NonZeroes()),
			  _values(tensor.ValuesData()),
			  _innerIndices(tensor.InnerIndicesData()),
			  _outerPointers(tensor.OuterPointersData())
		{
		}

	private:
		friend SparseTensorBaseType;

		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows; }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols; }
		[[nodiscard]] constexpr std::size_t SlicesImpl() const noexcept { return _nCubes; }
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
		std::size_t _nCubes = 0;
		std::size_t _nnz = 0;
		T* _values = nullptr;
		const int* _innerIndices = nullptr;
		const int* _outerPointers = nullptr;
	};
}	 // namespace la
