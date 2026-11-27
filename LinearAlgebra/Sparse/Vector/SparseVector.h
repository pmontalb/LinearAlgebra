#pragma once

#include "SparseVectorView.h"

#include <cstddef>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseVector: public SparseVectorBase<SparseVector<T, ProviderT>, T, ProviderT>
	{
		static_assert(!std::is_const_v<T>, "Owning la::SparseVector<T, ...> must use a non-const T; use la::SparseVectorView<const T, ...> for read-only views");

	public:
		using SparseVectorBaseType = SparseVectorBase<SparseVector<T, ProviderT>, T, ProviderT>;
		using ScalarType = typename SparseVectorBaseType::ScalarType;
		static constexpr MathDomain Domain = SparseVectorBaseType::Domain;
		static constexpr bool IsView = false;

		struct SparseKeyValuePair
		{
			std::size_t denseIndex;
			T value;
			constexpr SparseKeyValuePair(const std::size_t denseIndex_, const T value_) noexcept : denseIndex(denseIndex_), value(value_) {}
		};

		// constructors
		constexpr SparseVector() noexcept = default;

		// Sorts and merges duplicate indices automatically if needed
		explicit SparseVector(const std::vector<SparseKeyValuePair>& keyValuePairs, const std::size_t denseSize) noexcept;
		explicit SparseVector(const SparseVectorView<const T, ProviderT>& rhs) noexcept;
		SparseVector(const SparseVector& rhs) noexcept;
		SparseVector(SparseVector&& rhs) noexcept;
		SparseVector& operator=(const SparseVector& rhs) noexcept;
		SparseVector& operator=(SparseVector&& rhs) noexcept;
		~SparseVector() noexcept;

		void FromBinaryFile(const std::filesystem::path& file) noexcept;

	private:
		friend SparseVectorBaseType;

		void Release() noexcept;
		void AllocateAndCopyFrom(const SparseVectorView<const T, ProviderT>& rhs) noexcept;

		[[nodiscard]] constexpr std::size_t SizeImpl() const noexcept { return _denseSize; }
		[[nodiscard]] constexpr std::size_t NonZeroesImpl() const noexcept { return _nnz; }
		[[nodiscard]] constexpr const T* ValuesDataImpl() const noexcept { return _values; }
		[[nodiscard]] constexpr T* ValuesDataImpl() noexcept { return _values; }
		[[nodiscard]] constexpr const int* IndicesDataImpl() const noexcept { return _indices; }

		std::size_t _denseSize = 0;
		std::size_t _nnz = 0;
		T* _values = nullptr;
		int* _indices = nullptr;
	};

	// static API
	template<SparseVectorExpression SparseVecT, VectorExpression DenseVecT>
	[[nodiscard]] Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator+(
		const SparseVecT& lhs, const DenseVecT& rhs) noexcept;

	template<VectorExpression DenseVecT, SparseVectorExpression SparseVecT>
	[[nodiscard]] Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator+(
		const DenseVecT& lhs, const SparseVecT& rhs) noexcept;

	template<SparseVectorExpression SparseVecT, VectorExpression DenseVecT>
	[[nodiscard]] Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator-(
		const SparseVecT& lhs, const DenseVecT& rhs) noexcept;

	template<VectorExpression DenseVecT, SparseVectorExpression SparseVecT>
	[[nodiscard]] Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator-(
		const DenseVecT& lhs, const SparseVecT& rhs) noexcept;

	template<SparseVectorExpression LhsVecT, SparseVectorExpression RhsVecT>
	[[nodiscard]] SparseVector<typename std::remove_cvref_t<LhsVecT>::ScalarType, std::remove_cvref_t<LhsVecT>::ProviderValue> operator+(
		const LhsVecT& lhs, const RhsVecT& rhs) noexcept;
}	 // namespace la

#include "SparseVectorBase.tpp"
#include "Sparse/Vector/SparseVector.tpp"
