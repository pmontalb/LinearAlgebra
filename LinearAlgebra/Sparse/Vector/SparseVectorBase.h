#pragma once

#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "Utilities/Concepts.h"

#include <cassert>
#include <cstddef>
#include <filesystem>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseVector;

	template<typename T, Provider ProviderT>
	class SparseVectorView;

	template<typename DerivedT, typename T, Provider ProviderT>
	class SparseVectorBase: public detail::SparseVectorBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr Provider ProviderValue = ProviderT;
		static constexpr bool IsMutable = !std::is_const_v<T>;

	protected:
		constexpr SparseVectorBase() noexcept = default;

		[[nodiscard]] constexpr DerivedT& Self() noexcept { return static_cast<DerivedT&>(*this); }
		[[nodiscard]] constexpr const DerivedT& Self() const noexcept { return static_cast<const DerivedT&>(*this); }

	public:
		// Utilities
		[[nodiscard]] constexpr std::size_t Size() const noexcept { return Self().SizeImpl(); }
		[[nodiscard]] constexpr bool Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr std::size_t NonZeroes() const noexcept { return Self().NonZeroesImpl(); }

		[[nodiscard]] constexpr const ScalarType* ValuesData() const noexcept { return Self().ValuesDataImpl(); }
		[[nodiscard]] constexpr ScalarType* ValuesData() noexcept
			requires IsMutable
		{
			return Self().ValuesDataImpl();
		}
		[[nodiscard]] constexpr const int* IndicesData() const noexcept { return Self().IndicesDataImpl(); }

		// Dense views over the underlying non-zero values and indices
		[[nodiscard]] constexpr VectorView<T, ProviderT> Values() noexcept
			requires IsMutable
		{
			return VectorView<T, ProviderT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const ScalarType, ProviderT> Values() const noexcept
		{
			return VectorView<const ScalarType, ProviderT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const int, ProviderT> Indices() const noexcept
		{
			return VectorView<const int, ProviderT>(IndicesData(), NonZeroes(), 1);
		}

		[[nodiscard]] constexpr SparseVectorView<T, ProviderT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseVectorView<const ScalarType, ProviderT> View() const noexcept;

		// Dense conversion
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;
		[[nodiscard]] Vector<ScalarType, ProviderT> AsDense() const noexcept;

		// Serialization (.npz archive with "shape", "indices", "data")
		void ToBinaryFile(const std::filesystem::path& file) const noexcept;

		// BLAS
		[[nodiscard]] Vector<ScalarType, ProviderT> Add(const VectorView<const ScalarType, ProviderT>& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;

		// WARNING: the functions below require the same sparsity pattern
		template<SparseVectorExpression OtherVecT>
		[[nodiscard]] SparseVector<ScalarType, ProviderT> Add(const OtherVecT& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;

		template<SparseVectorExpression OtherVecT>
		DerivedT& AddEqual(const OtherVecT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;

		DerivedT& Scale(const ScalarType alpha) noexcept
			requires IsMutable;

		[[nodiscard]] ScalarType EuclideanNorm() const noexcept;
		[[nodiscard]] ScalarType AbsoluteMaximum() const noexcept;

		template<typename OStream>
		friend OStream& operator<<(OStream& os, const SparseVectorBase& v)
		{
			const auto vec = v.Get();
			for (const auto& x : vec)
				os << x << ",";
			return os;
		}
	};
}	 // namespace la
