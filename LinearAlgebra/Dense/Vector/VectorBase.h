#pragma once

#include "Dense/Blas/Level1.h"
#include "Dense/Enums/MatrixLayout.h"
#include "Enums/MathDomain.h"
#include "Enums/MemoryDomain.h"
#include "Routines/Host/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Host/Kernels/Dense/Blas/Level1.h"
#include "Routines/Host/Kernels/Dense/Blas/Level2.h"
#include "Routines/Host/Kernels/Dense/Blas/Level3.h"
#include "Routines/Host/Kernels/Transpose.h"
#include "Npy++.h"
#include "Routines/Device/Backend/Dense/Blas/BlasExtensions.h"
#include "Routines/Device/Backend/Dense/Blas/Level1.h"
#include "Routines/Device/Backend/Dense/Blas/Level2.h"
#include "Routines/Device/Backend/Dense/Blas/Level3.h"
#include "Routines/Device/Cuda/CubWrappers.h"
#include "Routines/Device/Cuda/MemoryManager.h"
#include "Routines/Device/Kernels/Dense/Blas/BlasExtensions.h"
#include "Routines/Device/Kernels/Initializer.h"
#include "Routines/Device/Kernels/Random.h"
#include "Routines/Host/MemoryManager.h"
#include "Routines/Host/Random.h"
#include "Utilities/Concepts.h"
#include "Utilities/Dimensions.h"
#include "Utilities/ForwardDeclarations.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT = Dynamic, std::size_t StrideT = 1>
	class VectorBase: public detail::VectorBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		using Derived = DerivedT;
		static constexpr MemoryDomain DomainValue = DomainT;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr bool IsMutable = !std::is_const_v<T>;
		static constexpr std::size_t StaticSize = SizeT;
		static constexpr std::size_t StaticStride = StrideT;

	protected:
		constexpr VectorBase() noexcept = default;

		[[nodiscard]] constexpr Derived& Self() noexcept { return static_cast<Derived&>(*this); }
		[[nodiscard]] constexpr const Derived& Self() const noexcept { return static_cast<const Derived&>(*this); }

	public:
		// raw & shape queries
		[[nodiscard]] constexpr const ScalarType* Data() const noexcept { return Self().DataImpl(); }
		[[nodiscard]] constexpr ScalarType* Data() noexcept
			requires IsMutable
		{
			return Self().DataImpl();
		}

		[[nodiscard]] constexpr std::size_t Size() const noexcept { return Self().SizeImpl(); }
		[[nodiscard]] constexpr std::size_t PaddedSize() const noexcept { return Self().PaddedSizeImpl(); }
		[[nodiscard]] constexpr std::size_t PaddingSize() const noexcept { return PaddedSize() - Size(); }
		[[nodiscard]] constexpr std::size_t Stride() const noexcept { return Self().StrideImpl(); }
		[[nodiscard]] constexpr bool Empty() const noexcept { return Size() == 0 || Data() == nullptr; }
		[[nodiscard]] constexpr bool IsContiguous() const noexcept { return Stride() == 1; }
		[[nodiscard]] constexpr bool IsPadded() const noexcept { return PaddedSize() > Size(); }

		// zero-copy views & matrix projections
		[[nodiscard]] constexpr VectorView<ValueType, DomainT, SizeT, StrideT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, DomainT, SizeT, StrideT> View() const noexcept;
		[[nodiscard]] constexpr VectorView<const ScalarType, DomainT, SizeT, StrideT> ConstView() const noexcept;

		[[nodiscard]] constexpr VectorView<ValueType, DomainT, Dynamic, StrideT> SubVector(const std::size_t offset, const std::size_t count) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr VectorView<const ScalarType, DomainT, Dynamic, StrideT> SubVector(const std::size_t offset, const std::size_t count) const noexcept;

		template<std::size_t SubSizeT>
		[[nodiscard]] constexpr VectorView<ValueType, DomainT, SubSizeT, StrideT> SubVector(const std::size_t offset) noexcept
			requires IsMutable;
		template<std::size_t SubSizeT>
		[[nodiscard]] constexpr VectorView<const ScalarType, DomainT, SubSizeT, StrideT> SubVector(const std::size_t offset) const noexcept;

		[[nodiscard]] constexpr DenseMatrixView<ValueType, DomainT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic> AsMatrix() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, DomainT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic> AsMatrix() const noexcept;
		[[nodiscard]] constexpr DenseMatrixView<ValueType, DomainT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic> AsColumnMatrix() noexcept
			requires IsMutable
		{
			return AsMatrix();
		}
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, DomainT, MatrixLayout::ColumnMajor, SizeT, 1, StrideT, Dynamic> AsColumnMatrix() const noexcept { return AsMatrix(); }
		[[nodiscard]] constexpr DenseMatrixView<ValueType, DomainT, MatrixLayout::RowMajor, 1, SizeT, Dynamic, StrideT> AsRowMatrix() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr DenseMatrixView<const ScalarType, DomainT, MatrixLayout::RowMajor, 1, SizeT, Dynamic, StrideT> AsRowMatrix() const noexcept;

		// host download & compile-time gated host element access (disallowed on device buffers)
		[[nodiscard]] std::vector<ScalarType> Get() const noexcept;

		[[nodiscard]] constexpr ScalarType operator[](const std::size_t i) const noexcept
			requires (OnHost<DomainT>())
		{
			LA_ASSUME(i < Size());
			return Data()[i * Stride()];
		}
		[[nodiscard]] constexpr ScalarType& operator[](const std::size_t i) noexcept
			requires (IsMutable && OnHost<DomainT>())
		{
			LA_ASSUME(i < Size());
			return Data()[i * Stride()];
		}

		// initializers
		template<VectorExpression OtherVecT>
		constexpr Derived& CopyFrom(const OtherVecT& rhs) noexcept
			requires IsMutable;
		constexpr Derived& CopyFrom(const std::vector<ScalarType>& rhs) noexcept
			requires IsMutable;
		constexpr Derived& Fill(const ScalarType value) noexcept
			requires IsMutable;
		constexpr Derived& ZeroPadding() noexcept
			requires IsMutable;
		constexpr Derived& Reciprocal() noexcept
			requires IsMutable;
		constexpr Derived& LinSpace(const ScalarType x0, const ScalarType x1) noexcept
			requires IsMutable;

		// random
		Derived& RandomUniform(const unsigned seed = 1234) noexcept
			requires IsMutable;
		Derived& RandomGaussian(const unsigned seed = 1234) noexcept
			requires IsMutable;
		Derived& RandomShuffle(const unsigned seed = 1234) noexcept
			requires IsMutable;
		template<VectorExpression OtherVecT>
		Derived& RandomShufflePair(OtherVecT& other, const unsigned seed = 1234) noexcept
			requires (IsMutable && std::remove_cvref_t<OtherVecT>::IsMutable);

		// BLAS
		template<VectorExpression OtherVecT>
		[[nodiscard]] Vector<ScalarType, DomainT, detail::CommonStaticExtent(SizeT, std::remove_cvref_t<OtherVecT>::StaticSize)> Add(const OtherVecT& rhs,
																																		 const ScalarType alpha = ScalarType(1)) const noexcept;
		template<VectorExpression OtherVecT>
		Derived& AddEqual(const OtherVecT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;
		Derived& Scale(const ScalarType alpha) noexcept
			requires IsMutable;
		template<VectorExpression OtherVecT>
		Derived& ElementWiseProduct(const OtherVecT& rhs, const ScalarType alpha = ScalarType(1)) noexcept
			requires IsMutable;
		template<VectorExpression OtherVecT>
		[[nodiscard]] ScalarType Dot(const OtherVecT& rhs) const noexcept;
		[[nodiscard]] ScalarType EuclideanNorm() const noexcept;

		// reductions
		[[nodiscard]] int AbsoluteMinimumIndex() const noexcept;
		[[nodiscard]] int AbsoluteMaximumIndex() const noexcept;
		[[nodiscard]] ScalarType AbsoluteMinimum() const noexcept;
		[[nodiscard]] ScalarType AbsoluteMaximum() const noexcept;
		[[nodiscard]] ScalarType Minimum() const noexcept;
		[[nodiscard]] ScalarType Maximum() const noexcept;
		[[nodiscard]] ScalarType Sum() const noexcept;

		// operators
		template<VectorExpression OtherVecT>
		[[nodiscard]] auto operator+(const OtherVecT& rhs) const noexcept;
		template<VectorExpression OtherVecT>
		Derived& operator+=(const OtherVecT& rhs) noexcept
			requires IsMutable
		{
			return AddEqual(rhs, ScalarType(1));
		}

		template<VectorExpression OtherVecT>
		[[nodiscard]] auto operator-(const OtherVecT& rhs) const noexcept;
		template<VectorExpression OtherVecT>
		Derived& operator-=(const OtherVecT& rhs) noexcept
			requires IsMutable
		{
			return AddEqual(rhs, ScalarType(-1));
		}

		template<VectorExpression OtherVecT>
		[[nodiscard]] Vector<ScalarType, DomainT, detail::CommonStaticExtent(SizeT, std::remove_cvref_t<OtherVecT>::StaticSize)> operator%(const OtherVecT& rhs) const noexcept;
		template<VectorExpression OtherVecT>
		Derived& operator%=(const OtherVecT& rhs) noexcept
			requires IsMutable
		{
			return ElementWiseProduct(rhs, ScalarType(1));
		}

		[[nodiscard]] Vector<ScalarType, DomainT, SizeT> operator*(const ScalarType rhs) const noexcept;
		Derived& operator*=(const ScalarType rhs) noexcept
			requires IsMutable
		{
			return Scale(rhs);
		}

		// binary I/O
		void ToBinaryFile(const std::filesystem::path& file, const bool compressed = false, const std::string& mode = "w") const noexcept;
		void FromBinaryFile(const std::filesystem::path& file, const bool compressed = false, const bool useMemoryMapping = false) noexcept
			requires IsMutable;
	};
}	 // namespace la
