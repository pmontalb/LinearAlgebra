
#pragma once

#include "Matrix.h"
#include "TridiagonalMatrix.h"

#include "Buffers/TridiagonalMemoryTile.h"

namespace la
{
	namespace detail
	{
		template<typename T, Provider ProviderT>
		class TridiagonalMatrixCollection
		{
			static constexpr auto Domain = DomainTypeTraits<T>::Domain;

		public:
			// constructors
			TridiagonalMatrixCollection() = default;

			// you need to populate each matrix individually after creation
			TridiagonalMatrixCollection(const std::size_t nRows, const std::size_t nMatrices) noexcept;
			TridiagonalMatrixCollection(const TridiagonalMatrixCollection& rhs) noexcept;
			TridiagonalMatrixCollection(TridiagonalMatrixCollection&& rhs) noexcept;
			TridiagonalMatrixCollection& operator=(const TridiagonalMatrixCollection& rhs) noexcept;
			TridiagonalMatrixCollection& operator=(TridiagonalMatrixCollection&& rhs) noexcept;

			const TridiagonalMatrix<T, ProviderT>& GetMatrix(const std::size_t k) const noexcept { return _matrices[k]; }
			void SetMatrix(const TridiagonalMatrix<T, ProviderT>& m, const std::size_t k) noexcept;

			// Utilities
			[[nodiscard]] constexpr auto Rows() const noexcept { return _diagonals.Rows(); }
			[[nodiscard]] constexpr auto Cols() const noexcept { return _diagonals.Cols(); }
			[[nodiscard]] constexpr auto Matrices() const noexcept { return _matrices.size(); }
			[[nodiscard]] constexpr auto Size() const noexcept { return Rows() * Cols() * Matrices(); }
			[[nodiscard]] constexpr auto NonZeroes() const noexcept { return 3 * _diagonals.Rows() * Matrices(); }
			[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
			[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

			[[nodiscard]] const Matrix<T, ProviderT>& GetLowerDiagonals() const noexcept;
			[[nodiscard]] const Matrix<T, ProviderT>& GetDiagonals() const noexcept;
			[[nodiscard]] const Matrix<T, ProviderT>& GetUpperDiagonals() const noexcept;

		protected:
			void SetUp(const std::size_t nMatrices) noexcept;
			void SynchronizePointers() noexcept;

		protected:
			Matrix<T, ProviderT> _lowerDiagonals {};
			Matrix<T, ProviderT> _diagonals {};
			Matrix<T, ProviderT> _upperDiagonals {};

		private:
			buffer::TridiagonalMemoryTile<ProviderT, Domain> _buffer {};

			std::vector<TridiagonalMatrix<T, ProviderT>> _matrices {};
		};
	}	 // namespace detail

	template<typename T, Provider ProviderT>
	using StridedTridiagonalMatrices = detail::TridiagonalMatrixCollection<T, ProviderT>;

	template<typename T, Provider ProviderT>
	class InterleavedTridiagonalMatrices: public detail::TridiagonalMatrixCollection<T, ProviderT>
	{
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		// constructors
		InterleavedTridiagonalMatrices() = default;

		InterleavedTridiagonalMatrices(const InterleavedTridiagonalMatrices& rhs) noexcept = default;
		InterleavedTridiagonalMatrices(InterleavedTridiagonalMatrices&& rhs) noexcept = default;
		InterleavedTridiagonalMatrices& operator=(const InterleavedTridiagonalMatrices& rhs) noexcept = default;
		InterleavedTridiagonalMatrices& operator=(InterleavedTridiagonalMatrices&& rhs) noexcept = default;

		InterleavedTridiagonalMatrices(const StridedTridiagonalMatrices<T, ProviderT>& rhs) noexcept;
		InterleavedTridiagonalMatrices(StridedTridiagonalMatrices<T, ProviderT>&& rhs) noexcept;
		InterleavedTridiagonalMatrices& operator=(const StridedTridiagonalMatrices<T, ProviderT>& rhs) noexcept;
		InterleavedTridiagonalMatrices& operator=(StridedTridiagonalMatrices<T, ProviderT>&& rhs) noexcept;

	private:
		void Transpose() noexcept;
	};

}	 // namespace la

#include "Impl/TridiagonalMatrixCollection.tpp"
