#pragma once

#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "Routines/Device/Backend/Sparse/Blas/Level1.h"
#include "Routines/Host/Kernels/Sparse/Blas/Level1.h"
#include "Utilities/Concepts.h"

#include <cassert>
#include <cstddef>
#include <filesystem>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename T, MemoryDomain DomainT>
	class SparseVector;

	template<typename T, MemoryDomain DomainT>
	class SparseVectorView;

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	class SparseVectorBase: public detail::SparseVectorBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr MemoryDomain DomainValue = DomainT;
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
		[[nodiscard]] constexpr VectorView<T, DomainT> Values() noexcept
			requires IsMutable
		{
			return VectorView<T, DomainT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const ScalarType, DomainT> Values() const noexcept
		{
			return VectorView<const ScalarType, DomainT>(ValuesData(), NonZeroes(), 1);
		}
		[[nodiscard]] constexpr VectorView<const int, DomainT> Indices() const noexcept
		{
			return VectorView<const int, DomainT>(IndicesData(), NonZeroes(), 1);
		}

		[[nodiscard]] constexpr SparseVectorView<T, DomainT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseVectorView<const ScalarType, DomainT> View() const noexcept;

		// Dense conversion
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;
		[[nodiscard]] Vector<ScalarType, DomainT> AsDense() const noexcept;

		// Serialization (.npz archive with "shape", "indices", "data")
		void ToBinaryFile(const std::filesystem::path& file) const noexcept;

		// BLAS
		[[nodiscard]] Vector<ScalarType, DomainT> Add(const VectorView<const ScalarType, DomainT>& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;

		// WARNING: the functions below require the same sparsity pattern
		template<SparseVectorExpression OtherVecT>
		[[nodiscard]] SparseVector<ScalarType, DomainT> Add(const OtherVecT& rhs, const ScalarType alpha = ScalarType(1)) const noexcept;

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
