#pragma once

#include "SparseVectorBase.h"

#include <cstddef>
#include <type_traits>

namespace la
{
	// Non-owning view over sparse vector data (values + indices). Use T = const U for read-only views.
	template<typename T, Provider ProviderT>
	class SparseVectorView: public SparseVectorBase<SparseVectorView<T, ProviderT>, T, ProviderT>
	{
	public:
		using SparseVectorBaseType = SparseVectorBase<SparseVectorView<T, ProviderT>, T, ProviderT>;
		using ScalarType = typename SparseVectorBaseType::ScalarType;
		static constexpr MathDomain Domain = SparseVectorBaseType::Domain;
		static constexpr bool IsView = true;
		static constexpr bool IsMutable = SparseVectorBaseType::IsMutable;

		constexpr SparseVectorView() noexcept = default;

		constexpr SparseVectorView(T* const valuesPtr, const int* const indicesPtr, const std::size_t nnz, const std::size_t denseSize) noexcept
			: _denseSize(denseSize), _nnz(nnz), _values(valuesPtr), _indices(indicesPtr)
		{
		}

		constexpr SparseVectorView(SparseVector<ScalarType, ProviderT>& vec) noexcept
			: _denseSize(vec.Size()), _nnz(vec.NonZeroes()), _values(vec.ValuesData()), _indices(vec.IndicesData())
		{
		}

		constexpr SparseVectorView(const SparseVector<ScalarType, ProviderT>& vec) noexcept
			requires (!IsMutable)
			: _denseSize(vec.Size()), _nnz(vec.NonZeroes()), _values(vec.ValuesData()), _indices(vec.IndicesData())
		{
		}

		template<typename OtherT>
			requires (!IsMutable && std::is_same_v<OtherT, ScalarType>)
		constexpr SparseVectorView(const SparseVectorView<OtherT, ProviderT>& other) noexcept
			: _denseSize(other.Size()), _nnz(other.NonZeroes()), _values(other.ValuesData()), _indices(other.IndicesData())
		{
		}

		SparseVectorView(const SparseVectorView&) noexcept = default;
		SparseVectorView(SparseVectorView&&) noexcept = default;
		SparseVectorView& operator=(const SparseVectorView&) noexcept = default;
		SparseVectorView& operator=(SparseVectorView&&) noexcept = default;
		~SparseVectorView() noexcept = default;

	private:
		friend SparseVectorBaseType;

		[[nodiscard]] constexpr std::size_t SizeImpl() const noexcept { return _denseSize; }
		[[nodiscard]] constexpr std::size_t NonZeroesImpl() const noexcept { return _nnz; }
		[[nodiscard]] constexpr const ScalarType* ValuesDataImpl() const noexcept { return _values; }
		[[nodiscard]] constexpr ScalarType* ValuesDataImpl() noexcept
			requires IsMutable
		{
			return _values;
		}
		[[nodiscard]] constexpr const int* IndicesDataImpl() const noexcept { return _indices; }

		std::size_t _denseSize = 0;
		std::size_t _nnz = 0;
		T* _values = nullptr;
		const int* _indices = nullptr;
	};
}	 // namespace la
