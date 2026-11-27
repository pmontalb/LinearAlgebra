#pragma once

#include "Dense/Matrix/Matrix.h"
#include "Dense/Tensor/Tensor.h"
#include "Dense/Vector/Vector.h"
#include "Npy++.h"
#include "Sparse/Matrix/SparseMatrix.h"
#include "Utilities/Concepts.h"
#include "Utilities/Dimensions.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <type_traits>

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseTensorView;

	template<typename T, Provider ProviderT>
	class SparseTensor;

	template<typename DerivedT, typename T, Provider ProviderT>
	class SparseTensorBase: public detail::SparseTensorBaseTag
	{
	public:
		using ValueType = T;
		using ScalarType = std::remove_const_t<T>;
		static constexpr Provider ProviderValue = ProviderT;
		static constexpr MathDomain Domain = DomainTypeTraits<ScalarType>::Domain;
		static constexpr bool IsMutable = !std::is_const_v<T>;

	protected:
		constexpr SparseTensorBase() noexcept = default;

		[[nodiscard]] constexpr DerivedT& Self() noexcept { return static_cast<DerivedT&>(*this); }
		[[nodiscard]] constexpr const DerivedT& Self() const noexcept { return static_cast<const DerivedT&>(*this); }

	public:
		// Dimensions & queries
		[[nodiscard]] constexpr std::size_t Rows() const noexcept { return Self().RowsImpl(); }
		[[nodiscard]] constexpr std::size_t Cols() const noexcept { return Self().ColsImpl(); }
		[[nodiscard]] constexpr std::size_t Matrices() const noexcept { return Self().SlicesImpl(); }
		[[nodiscard]] constexpr std::size_t Slices() const noexcept { return Self().SlicesImpl(); }
		[[nodiscard]] constexpr std::size_t Size() const noexcept { return Self().NonZeroesImpl(); }
		[[nodiscard]] constexpr std::size_t NonZeroes() const noexcept { return Self().NonZeroesImpl(); }
		[[nodiscard]] constexpr bool Empty() const noexcept { return NonZeroes() == 0; }

		[[nodiscard]] constexpr const ScalarType* ValuesData() const noexcept { return Self().ValuesDataImpl(); }
		[[nodiscard]] constexpr ScalarType* ValuesData() noexcept
			requires IsMutable
		{
			return Self().ValuesDataImpl();
		}
		[[nodiscard]] constexpr const int* InnerIndicesData() const noexcept { return Self().InnerIndicesDataImpl(); }
		[[nodiscard]] constexpr const int* OuterPointersData() const noexcept { return Self().OuterPointersDataImpl(); }
		[[nodiscard]] constexpr std::uintptr_t ThirdPartyHandle() const noexcept { return Self().ThirdPartyHandleImpl(); }

		// Zero-copy views & slices
		[[nodiscard]] constexpr SparseTensorView<T, ProviderT> View() noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseTensorView<const ScalarType, ProviderT> View() const noexcept;

		[[nodiscard]] constexpr SparseMatrixView<T, ProviderT, SparseFormat::CSR> Slice(const std::size_t slice) noexcept
			requires IsMutable;
		[[nodiscard]] constexpr SparseMatrixView<const ScalarType, ProviderT, SparseFormat::CSR> Slice(const std::size_t slice) const noexcept;

		[[nodiscard]] constexpr SparseMatrixView<T, ProviderT, SparseFormat::CSR> GetMatrix(const std::size_t matrix) noexcept
			requires IsMutable
		{
			return Slice(matrix);
		}
		[[nodiscard]] constexpr SparseMatrixView<const ScalarType, ProviderT, SparseFormat::CSR> GetMatrix(const std::size_t matrix) const noexcept { return Slice(matrix); }

		// Batched BLAS
		[[nodiscard]] Matrix<ScalarType, ProviderT> BatchedDot(const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept;
		void BatchedDot(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Matrix<ScalarType, ProviderT> BatchedDot(const VectorView<const ScalarType, ProviderT>& rhs) const noexcept;
		void BatchedDot(Matrix<ScalarType, ProviderT>& out, const VectorView<const ScalarType, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> BatchedMultiply(const CubeView<const ScalarType, ProviderT>& rhs) const noexcept;
		void BatchedMultiply(Cube<ScalarType, ProviderT>& out, const CubeView<const ScalarType, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> BatchedMultiply(const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept;
		void BatchedMultiply(Cube<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> BatchedMultiply(const CubeView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer) const noexcept;
		void BatchedMultiply(Cube<ScalarType, ProviderT>& out, const CubeView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> BatchedMultiply(const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer) const noexcept;
		void BatchedMultiply(Cube<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> BatchedMultiply(const CubeView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
																  const bool preprocess) const noexcept;
		void BatchedMultiply(Cube<ScalarType, ProviderT>& out, const CubeView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
							 const bool preprocess) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> BatchedMultiply(const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
																  const bool preprocess) const noexcept;
		void BatchedMultiply(Cube<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer,
							 const bool preprocess) const noexcept;

		[[nodiscard]] Cube<ScalarType, ProviderT> operator*(const CubeView<const ScalarType, ProviderT>& rhs) const noexcept;
		[[nodiscard]] Matrix<ScalarType, ProviderT> operator*(const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept;

		// Serialization (.npz archive with "shape", "indptr", "indices", "data")
		void ToBinaryFile(const std::filesystem::path& file) const noexcept;
	};
}	 // namespace la
